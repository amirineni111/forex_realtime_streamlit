from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from .config import AppSettings
from .models import ForexQuote, ForexSnapshot, ScanRequest, ScanSummary
from .oanda import OandaAuthError, OandaClient
from .storage import Storage
from .indicators import (
    compute_all,
    compute_trend_direction,
    detect_sr_levels,
    session_high_low,
)
from .signals import score_pair
from .features import build_features, FEATURE_VERSION
from .market_sessions import current_session, current_session_start_utc
from .strength import calculate_strength, get_strength_for_pair, strength_bonus
from . import quality as quality_gate
from .alerts import AlertSink, build_alert, dispatch, notify_all
from .rates import refresh_financing
from .timeutil import hour_utc, parse_ts


# Bars making up a ~4h session-context fallback, per signal timeframe.
_SESSION_FALLBACK_BARS = {"M5": 48, "M15": 16, "H1": 4}

_BAR_MINUTES = {"M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240}

# A price older than this is not one you could trade on. The pairs scanned here tick
# every few seconds, so ten silent minutes means a closed market or a stuck feed.
MAX_QUOTE_AGE = timedelta(minutes=10)

# Failed scans in a row before "feed down" is pushed: one can be a network blip.
FEED_DOWN_AFTER = 2


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _age(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    return f"{minutes} min" if minutes < 120 else f"{minutes // 60} h"


def stale_reason(quote: Optional[ForexQuote], last_bar_ts: Optional[str],
                 timeframe: str, now: datetime) -> Optional[str]:
    """
    Why this pair's price must not be traded on, or None when it is live.

    Judged on the data itself rather than a calendar, so weekends, holidays and a feed
    that answers with old prices are all caught the same way.
    """
    if quote is None:
        return "no live quote"
    if not quote.tradeable:
        return "market closed"
    quoted = parse_ts(quote.as_of)
    if quoted is None or now - quoted > MAX_QUOTE_AGE:
        return "last quote " + (f"{_age(now - quoted)} old" if quoted else "undated")
    # A bar is stamped with its open, so the newest complete one is already up to two
    # bars old; the rest allows for quiet spells, when OANDA omits bars with no ticks.
    limit = timedelta(minutes=3 * _BAR_MINUTES.get(timeframe, 15) + 15)
    bar = parse_ts(last_bar_ts)
    if bar is None or now - bar > limit:
        return "last candle " + (f"{_age(now - bar)} old" if bar else "undated")
    return None


def _bars_covering_open(client, storage: Storage, pair: str, bars: List[dict],
                        timeframe: str) -> List[dict]:
    """
    ``bars``, extended back to this pair's oldest open signal or alert if needed.

    A scan fetches 200 bars (about two days of M15). After a longer outage an exit can
    sit in the gap before them, and judging the trade on what is left would book the
    wrong one.
    """
    oldest = storage.oldest_open_time(pair)
    first = parse_ts(bars[0]["timestamp"])
    if oldest is None or first is None or oldest >= first:
        return bars
    # Start before the entry, by more than a long weekend, so at least one bar precedes
    # it: that is how the evaluator knows nothing is missing.
    start = (oldest - timedelta(days=4)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    earlier = client.get_candles_range(pair, start, bars[0]["timestamp"], timeframe)
    return [b.model_dump() for b in earlier
            if b.timestamp < bars[0]["timestamp"]] + bars


def _report_feed(storage: Storage, error: Optional[str],
                 sinks: Optional[List[AlertSink]]) -> None:
    """Record the feed's state and push one message when it goes down or recovers."""
    state = storage.note_feed_result(error)
    if not sinks:
        return
    if error and state["consecutive_failures"] >= FEED_DOWN_AFTER:
        down, title = True, "Forex scanner: price feed down"
        last = parse_ts(storage.load_last_quote_time())
        message = f"{error}\nNo signals or alerts until this is fixed."
        if last:
            message += f" Last good price: {last:%Y-%m-%d %H:%M} UTC."
    elif not error and state["down_notified"]:
        down, title = False, "Forex scanner: price feed is back"
        message = "Scanning again. Signals left open during the outage are being resolved."
    else:
        return
    if storage.claim_feed_notice(down) and not notify_all(title, message, sinks):
        storage.claim_feed_notice(not down)      # not delivered: let the next scan retry


def _apply_scoring(s: ForexSnapshot, scoring: dict) -> None:
    """Copy a score_pair result onto a snapshot (used for the final scoring pass)."""
    for field in (
        "momentum_score", "reversion_score", "session_score", "regime",
        "total_score", "trade_signal", "signal_reason", "risk_notes",
        "suggested_entry", "suggested_stop", "suggested_target",
        "stop_pips", "target_pips", "rr_ratio",
        "mtf_score", "mtf_confluence", "sr_score", "at_key_level",
        "nearest_support", "nearest_resistance", "sr_levels_json",
        "blocked_ahead", "cost_ratio", "model_prob", "required_prob",
    ):
        if field in scoring:
            setattr(s, field, scoring[field])


def _load_model(storage: Storage, shadow: bool = False):
    """
    The active (gating) model, or with ``shadow=True`` the shadow (logging-only) one.

    Returns None when the loop has not been trained yet, or when the stored model
    was trained against a different feature contract.
    """
    try:
        payload = (
            storage.load_shadow_model_json() if shadow
            else storage.load_active_model_json()
        )
        if not payload:
            return None
        from .model import ForexModel
        model = ForexModel.from_json(payload)
        # A model trained on a different feature contract would be silently
        # misaligned — refuse it rather than serve garbage probabilities.
        if model.feature_version != FEATURE_VERSION:
            return None
        return model
    except Exception:
        return None


def run_scan(
    settings: AppSettings,
    storage: Storage,
    request: ScanRequest,
    alert_sinks: Optional[List[AlertSink]] = None,
) -> ScanSummary:
    client = OandaClient(settings)
    summary = ScanSummary()
    scan_id = storage.start_scan()
    now = _utcnow()

    # 1. Fetch live pricing for all pairs in one call
    quotes_by_pair: dict = {}
    try:
        quotes = client.get_pricing(request.pairs)
        quotes_by_pair = {q.pair: q for q in quotes}
    except OandaAuthError as exc:
        # Every other call would be refused the same way, so stop here.
        summary.errors, summary.feed_error = 1, str(exc)
        storage.log_pair(scan_id, "ALL", None, str(exc))
        storage.finish_scan(scan_id, summary)
        _report_feed(storage, summary.feed_error, alert_sinks)
        return summary
    except Exception as exc:
        summary.feed_error = f"Pricing fetch failed: {exc}"
        storage.log_pair(scan_id, "ALL", None, summary.feed_error)

    # 2. Fetch candles per pair in parallel
    def _process_pair(pair: str):
        try:
            bars = client.get_candles(
                pair, granularity=request.signal_timeframe, count=200,
            )
            if not bars:
                return pair, None, "No candle data", [], None

            bar_dicts = [b.model_dump() for b in bars]
            indicators = compute_all(bar_dicts)

            session = current_session()

            # Session context: high/low since the active session opened. Falls back to
            # a rolling ~4h window during Off_Hours or when no session bars exist —
            # expressed in bars, so it stays 4 hours whatever the signal timeframe is.
            session_high, session_low = session_high_low(
                bar_dicts, current_session_start_utc()
            )
            if session_high is None or session_low is None:
                fallback_bars = _SESSION_FALLBACK_BARS.get(request.signal_timeframe, 16)
                recent = (bar_dicts[-fallback_bars:] if len(bar_dicts) >= fallback_bars
                          else bar_dicts)
                session_high = max(b["high"] for b in recent)
                session_low = min(b["low"] for b in recent)
            indicators["session_high"] = session_high
            indicators["session_low"] = session_low

            # Fetch H1/H4 bars for MTF and S/R analysis (optional — fail gracefully)
            h1_bar_dicts: List[dict] = []
            h4_bar_dicts: List[dict] = []
            try:
                h1_bars = client.get_candles(pair, granularity="H1", count=100)
                h1_bar_dicts = [b.model_dump() for b in h1_bars]
            except Exception:
                pass
            try:
                h4_bars = client.get_candles(pair, granularity="H4", count=60)
                h4_bar_dicts = [b.model_dump() for b in h4_bars]
            except Exception:
                pass

            h1_direction = compute_trend_direction(h1_bar_dicts) if h1_bar_dicts else None
            h4_direction = compute_trend_direction(h4_bar_dicts) if h4_bar_dicts else None

            # Replace the noisy 5-min "day change" with a real ~24h change off H1 closes.
            # This is what drives the currency-strength matrix, so the anchor matters.
            if len(h1_bar_dicts) >= 25 and indicators.get("close"):
                ref = h1_bar_dicts[-25]["close"]  # ~24 completed hours back
                if ref:
                    indicators["day_change_pct"] = round(
                        (indicators["close"] - ref) / ref * 100, 3
                    )

            # S/R levels from H4 (longer-term structure) + H1 (shorter-term)
            sr_levels: List[dict] = []
            if h4_bar_dicts:
                sr_levels += detect_sr_levels(h4_bar_dicts, lookback=50)
            if h1_bar_dicts:
                sr_levels += detect_sr_levels(h1_bar_dicts, lookback=30)
            sr_levels.sort(key=lambda x: x["strength"], reverse=True)

            quote = quotes_by_pair.get(pair)
            bid = quote.bid if quote else None
            ask = quote.ask if quote else None
            mid = round((bid + ask) / 2, 6) if bid and ask else indicators.get("close")
            spread_pips = quote.spread_pips if quote else None
            as_of = quote.as_of if quote else datetime.now(timezone.utc).isoformat()

            # Rules-only first pass. The model probability and the currency-strength
            # bonus both need information that is only available once every pair has
            # been fetched, so the final score is recomputed in the sequential phase
            # below with those inputs supplied.
            scoring = score_pair(
                pair=pair,
                bid=bid,
                ask=ask,
                spread_pips=spread_pips,
                indicators=indicators,
                session=session,
                max_spread_pips=request.max_spread_pips,
                h1_direction=h1_direction,
                h4_direction=h4_direction,
                sr_levels=sr_levels,
                timeframe=request.signal_timeframe,
            )
            ctx = {
                "bid": bid, "ask": ask, "spread_pips": spread_pips,
                "indicators": indicators, "session": session,
                "h1_direction": h1_direction, "h4_direction": h4_direction,
                "sr_levels": sr_levels, "as_of": as_of,
            }

            snapshot = ForexSnapshot(
                pair=pair,
                bid=bid,
                ask=ask,
                mid=mid,
                spread_pips=spread_pips,
                open=indicators.get("open"),
                high=indicators.get("high"),
                low=indicators.get("low"),
                close=indicators.get("close"),
                day_change_pct=indicators.get("day_change_pct"),
                rsi14=indicators.get("rsi14"),
                ema9=indicators.get("ema9"),
                ema20=indicators.get("ema20"),
                ema50=indicators.get("ema50"),
                macd=indicators.get("macd"),
                macd_signal=indicators.get("macd_signal"),
                macd_histogram=indicators.get("macd_histogram"),
                atr14=indicators.get("atr14"),
                adx14=indicators.get("adx14"),
                bb_upper=indicators.get("bb_upper"),
                bb_middle=indicators.get("bb_middle"),
                bb_lower=indicators.get("bb_lower"),
                bb_width_pct=indicators.get("bb_width_pct"),
                current_session=scoring.get("current_session"),
                session_high=session_high,
                session_low=session_low,
                momentum_score=scoring.get("momentum_score", 0.0),
                reversion_score=scoring.get("reversion_score", 0.0),
                session_score=scoring.get("session_score", 0.0),
                regime=scoring.get("regime"),
                total_score=scoring.get("total_score", 0.0),
                trade_signal=scoring.get("trade_signal", "AVOID"),
                signal_reason=scoring.get("signal_reason", ""),
                risk_notes=scoring.get("risk_notes", ""),
                as_of=as_of,
                suggested_entry=scoring.get("suggested_entry"),
                suggested_stop=scoring.get("suggested_stop"),
                suggested_target=scoring.get("suggested_target"),
                stop_pips=scoring.get("stop_pips"),
                target_pips=scoring.get("target_pips"),
                rr_ratio=scoring.get("rr_ratio"),
                # MTF confluence
                h1_direction=h1_direction,
                h4_direction=h4_direction,
                mtf_score=scoring.get("mtf_score", 0.0),
                mtf_confluence=scoring.get("mtf_confluence"),
                # Support/Resistance
                nearest_support=scoring.get("nearest_support"),
                nearest_resistance=scoring.get("nearest_resistance"),
                sr_score=scoring.get("sr_score", 0.0),
                at_key_level=scoring.get("at_key_level", False),
                sr_levels_json=scoring.get("sr_levels_json"),
                blocked_ahead=scoring.get("blocked_ahead", False),
                cost_ratio=scoring.get("cost_ratio"),
            )
            return pair, snapshot, None, bar_dicts, ctx

        except Exception as exc:
            return pair, None, str(exc), [], None

    snapshots: List[ForexSnapshot] = []
    bars_by_pair: dict = {}
    ctx_by_pair: dict = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_process_pair, pair): pair for pair in request.pairs}
        for future in as_completed(futures):
            pair, snapshot, error, m5_bars, ctx = future.result()
            if error:
                summary.errors += 1
                summary.feed_error = summary.feed_error or error
                storage.log_pair(scan_id, pair, None, error)
            else:
                snapshots.append(snapshot)
                bars_by_pair[pair] = m5_bars
                ctx_by_pair[pair] = ctx
                summary.pairs_scanned += 1
    if snapshots and quotes_by_pair:
        summary.feed_error = None      # some pairs failing is not the feed being down

    # ── Sequential phase ────────────────────────────────────────────────────
    # Currency strength needs every pair's day change, and the model needs currency
    # strength, so both run here rather than inside the parallel fetch. All DB writes
    # are single-threaded in this block.
    try:
        refresh_financing(storage, client, request.pairs, now)
    except Exception as exc:
        storage.log_pair(scan_id, "ALL", None, f"Financing refresh failed: {exc}")
    financing = storage.load_financing()

    model = _load_model(storage)
    # Only consulted when nothing is gating, so a shadow run is never mistaken for a
    # live one and the two can never both touch the same probability.
    shadow_model = _load_model(storage, shadow=True) if model is None else None

    strength_scores = calculate_strength([s.model_dump() for s in snapshots]) if snapshots else {}
    for s in snapshots:
        base_str, quote_str, assessment = get_strength_for_pair(s.pair, strength_scores)
        s.base_strength = base_str
        s.quote_strength = quote_str
        s.strength_assessment = assessment

    # Final scoring pass: strength bonus folded into total_score, then the model
    # probability applied as a veto on anything the rules proposed.
    features_by_pair: dict = {}
    verdicts_by_pair: dict = {}
    pre_gate_signal_by_pair: dict = {}
    scoring_by_pair: dict = {}
    for s in snapshots:
        ctx = ctx_by_pair.get(s.pair)
        if not ctx:
            continue

        def _rescore(prob, bonus, verdict=None):
            return score_pair(
                pair=s.pair, bid=ctx["bid"], ask=ctx["ask"],
                spread_pips=ctx["spread_pips"], indicators=ctx["indicators"],
                session=ctx["session"], max_spread_pips=request.max_spread_pips,
                h1_direction=ctx["h1_direction"], h4_direction=ctx["h4_direction"],
                sr_levels=ctx["sr_levels"], model_prob=prob, strength_bonus=bonus,
                quality=verdict, timeframe=request.signal_timeframe,
            )

        # Strength alignment is judged against the raw directional read, not against
        # the first-pass label — a countertrend setup downgraded to WATCH_ONLY still
        # has a direction, and keying off the label would silently zero the bonus.
        base = _rescore(None, 0.0)
        dom = base.get("dominant")
        bonus = strength_bonus(
            s.strength_assessment or "NEUTRAL",
            "STRONG_BUY" if dom == "LONG" else ("STRONG_SHORT" if dom == "SHORT" else "WATCH_ONLY"),
        )
        scoring = _rescore(None, bonus) if bonus else base

        # Features are built for every directional setup whether or not a model
        # exists yet. Building them only when a model was loaded would deadlock the
        # loop: no model means no logged features, which means no training data,
        # which means a model can never be trained.
        if scoring.get("dominant") in ("LONG", "SHORT"):
            direction = 1 if scoring["dominant"] == "LONG" else -1
            feat_snap = {
                **ctx["indicators"], **scoring,
                "spread_pips": ctx["spread_pips"],
                "stop_pips": scoring.get("prov_stop_pips"),
                "h1_direction": ctx["h1_direction"],
                "h4_direction": ctx["h4_direction"],
                "current_session": ctx["session"],
                "as_of": ctx["as_of"],
                "base_strength": s.base_strength,
                "quote_strength": s.quote_strength,
            }
            feats = build_features(feat_snap, direction)
            features_by_pair[s.pair] = feats

            # Entry-quality gate. It needs the direction-relative feature vector, so
            # it can only run here — after the first scoring pass has established a
            # direction. On recorded history this is the single strongest filter in
            # the pipeline (39.2% → 48.2% win rate), which is why it is applied
            # unconditionally rather than, like the model, only when one is trained.
            verdict = quality_gate.evaluate(
                feats,
                pair=s.pair,
                hour_utc=hour_utc(ctx["as_of"]),
                cost_ratio=scoring.get("cost_ratio"),
            )
            verdicts_by_pair[s.pair] = verdict

            # The signal as it stands *without* the quality gate. This is what the
            # forward-tracking ledger arms on — see the note at the arming block. It
            # still carries every other veto, including the model's: an active model
            # declining a setup is a decision not to take it, whereas the quality gate
            # is a filter whose own thresholds have to stay falsifiable.
            pre_gate_signal_by_pair[s.pair] = scoring.get("trade_signal")
            scoring = _rescore(None, bonus, verdict)

            scorer = model or shadow_model
            if scorer is not None:
                try:
                    model_prob = round(scorer.predict_proba(feats), 4)
                except Exception as exc:
                    storage.log_pair(scan_id, s.pair, None, f"Model scoring failed: {exc}")
                    model_prob = None
                if model_prob is not None:
                    if model is not None:
                        scoring = _rescore(model_prob, bonus, verdict)
                        pre_gate_signal_by_pair[s.pair] = (
                            _rescore(model_prob, bonus, None).get("trade_signal")
                        )
                    else:
                        # Shadow: record the probability and the bar it would have had
                        # to clear, but leave trade_signal exactly as the rules set it.
                        # Rescoring here would re-introduce the veto by the back door.
                        scoring = {**scoring, "model_prob": model_prob}

        scoring_by_pair[s.pair] = scoring
        _apply_scoring(s, scoring)

        # Applied last, so nothing above can put an actionable label back on.
        stale = stale_reason(
            quotes_by_pair.get(s.pair), bars_by_pair[s.pair][-1]["timestamp"],
            request.signal_timeframe, now,
        )
        if stale:
            summary.stale_pairs += 1
            pre_gate_signal_by_pair.pop(s.pair, None)
            if s.trade_signal != "AVOID":
                s.trade_signal = "WATCH_ONLY"
            s.risk_notes = f"STALE PRICE ({stale})" + (
                f"; {s.risk_notes}" if s.risk_notes else "")

    # Forward-evaluate previously-tracked signals against this scan's fresh bars,
    # then arm any new actionable signals.
    _ACTIONABLE = ("STRONG_BUY", "BUY_CANDIDATE", "STRONG_SHORT", "SHORT_CANDIDATE")
    for s in snapshots:
        pair_bars = bars_by_pair.get(s.pair) or []
        eval_bars = pair_bars
        if pair_bars:
            try:
                eval_bars = _bars_covering_open(
                    client, storage, s.pair, pair_bars, request.signal_timeframe)
            except Exception as exc:
                # Leave the open trades alone and try again next scan.
                eval_bars = []
                storage.log_pair(scan_id, s.pair, None, f"Bar backfill failed: {exc}")
        if eval_bars:
            try:
                storage.evaluate_tracked_signals(
                    s.pair, eval_bars, max_hold_hours=request.max_hold_hours,
                )
            except Exception as exc:
                storage.log_pair(scan_id, s.pair, None, f"Tracking eval failed: {exc}")
            try:
                storage.evaluate_alerts(
                    s.pair, eval_bars, max_hold_hours=request.max_hold_hours,
                )
            except Exception as exc:
                storage.log_pair(scan_id, s.pair, None, f"Alert eval failed: {exc}")

        storage.log_pair(scan_id, s.pair, s.trade_signal, None)
        if s.trade_signal not in ("AVOID", "WATCH_ONLY"):
            summary.signals_found += 1

        # Forward-tracking arms on what the *rules* proposed, not on what survived
        # the quality gate, and records the verdict alongside. Arming only gate-passers
        # would censor the ledger exactly the way an active model censors its own
        # evidence: the gate would only ever see outcomes for trades it already liked,
        # so its thresholds could never be re-derived or falsified. Keeping the
        # rejected setups in the ledger is what makes scripts/validate_gate.py able to
        # answer "would the gate still have helped?" six months from now.
        verdict = verdicts_by_pair.get(s.pair)
        arm_signal = pre_gate_signal_by_pair.get(s.pair, s.trade_signal)
        scoring = scoring_by_pair.get(s.pair, {})

        # Levels: the live ones when the setup is actionable, otherwise the
        # provisional ones the trade *would* have used. Same bracket either way —
        # only whether it was recommended differs.
        arm_entry = s.suggested_entry if s.suggested_entry is not None else scoring.get("prov_entry")
        arm_stop = s.suggested_stop if s.suggested_stop is not None else scoring.get("prov_stop")
        arm_target = s.suggested_target if s.suggested_target is not None else scoring.get("prov_target")
        arm_stop_pips = s.stop_pips if s.stop_pips is not None else scoring.get("prov_stop_pips")
        arm_target_pips = s.target_pips if s.target_pips is not None else scoring.get("prov_target_pips")

        # Thin-edge gate: don't forward-test signals whose target cannot clear the
        # round-trip cost by a sensible margin. The old 3× bar still left a third of
        # the target being paid away in spread; the cost_ratio veto in score_pair now
        # carries most of this, and 6× is the belt-and-braces check on the target side.
        thin_edge = (
            s.spread_pips is not None
            and arm_target_pips is not None
            and arm_target_pips < s.spread_pips * 6
        )
        if thin_edge and arm_signal in _ACTIONABLE:
            storage.log_pair(scan_id, s.pair, None,
                             f"Skipped tracking: target {arm_target_pips}p < 6× spread")
        if (
            arm_signal in _ACTIONABLE
            and arm_stop is not None
            and arm_target is not None
            and pair_bars
            and not thin_edge
        ):
            direction = -1 if "SHORT" in arm_signal else 1
            try:
                storage.record_tracked_signal(
                    pair=s.pair,
                    signal=arm_signal,
                    direction=direction,
                    entry=arm_entry,
                    stop=arm_stop,
                    target=arm_target,
                    stop_pips=arm_stop_pips or 0.0,
                    target_pips=arm_target_pips or 0.0,
                    quality_passed=None if verdict is None else verdict.passed,
                    quality_reason=None if verdict is None else verdict.reason,
                    extension_score=None if verdict is None else verdict.extension_score,
                    atr14=s.atr14 or 0.0,
                    entry_ts=pair_bars[-1]["timestamp"],
                    # The feature vector as it stood when the trade was armed. This is
                    # the row the next retrain learns from.
                    features=features_by_pair.get(s.pair),
                    feature_version=FEATURE_VERSION,
                    model_prob=s.model_prob,
                    required_prob=s.required_prob,
                    cost_ratio=s.cost_ratio,
                    spread_pips=s.spread_pips,
                    total_score=s.total_score,
                    adx14=s.adx14,
                    regime=s.regime,
                    session=s.current_session,
                    model_mode=(
                        "active" if model is not None
                        else ("shadow" if shadow_model is not None else None)
                    ),
                )
            except Exception as exc:
                storage.log_pair(scan_id, s.pair, None, f"Tracking record failed: {exc}")

    # ── Alerts ──────────────────────────────────────────────────────────────
    # Raised only for setups that survived every gate above. Persisting happens
    # first and delivery second, so an alert that was raised is recorded even if
    # every sink is unreachable — the dashboard feed stays the source of truth and
    # the webhook is a convenience on top of it.
    new_alerts = []
    for s in snapshots:
        alert = build_alert(s, verdicts_by_pair.get(s.pair),
                            financing=financing.get(s.pair))
        if alert is None:
            continue
        try:
            alert_id = storage.record_alert(alert)
        except Exception as exc:
            storage.log_pair(scan_id, s.pair, None, f"Alert record failed: {exc}")
            continue
        if alert_id is None:
            continue          # already open, or inside the dedupe window
        new_alerts.append((alert_id, alert))

    if new_alerts and alert_sinks:
        report = dispatch([a for _, a in new_alerts], alert_sinks)
        errors_by_pair = {}
        for err in report["errors"]:
            sink_pair, _, detail = err.partition(": ")
            errors_by_pair[sink_pair.split("/")[-1]] = detail or err
        for alert_id, alert in new_alerts:
            storage.mark_alert_delivered(alert_id, errors_by_pair.get(alert.pair))
        for err in report["errors"]:
            storage.log_pair(scan_id, "ALERT", None, f"Alert delivery failed: {err}")

    summary.alerts_raised = len(new_alerts)

    # Sort by score descending (after strength adjustment)
    snapshots.sort(key=lambda s: s.total_score, reverse=True)
    storage.save_snapshots(scan_id, snapshots)

    # Save live quotes too
    if quotes_by_pair:
        storage.save_quotes(list(quotes_by_pair.values()))

    storage.finish_scan(scan_id, summary)
    _report_feed(storage, summary.feed_error, alert_sinks)
    return summary
