"""
What the scanner does when its data is missing, old or refused.

Written after an expired OANDA token went unnoticed for days: every scan failed with a
green "scan complete" message, and twenty failures were enough to erase the last good one.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

import forex.oanda as oanda_mod
import forex.scanner as scanner_mod
from forex.alerts import Alert, AlertSink
from forex.models import ForexBar, ForexQuote, ScanRequest, ScanSummary
from forex.oanda import OandaAuthError, OandaClient
from forex.scanner import MAX_QUOTE_AGE, run_scan, stale_reason
from forex.storage import MAX_SCAN_RUNS

from test_scanner_integration import NOW, PAIRS, StubOanda, env  # noqa: F401


class SpySink(AlertSink):
    name = "spy"

    def __init__(self, works=True):
        self.works, self.notices, self.alerts = works, [], []

    def send(self, alert):
        self.alerts.append(alert)

    def notify(self, title, message):
        if not self.works:
            raise RuntimeError("push service unreachable")
        self.notices.append((title, message))
        return True


class RefusedOanda(StubOanda):
    calls = 0

    def get_pricing(self, pairs):
        type(self).calls += 1
        raise OandaAuthError("OANDA rejected the API token (401 Unauthorized).")

    def get_candles(self, *a, **kw):
        type(self).calls += 1
        raise OandaAuthError("refused")


def _scan(env, sinks=None, **kw):
    settings, storage = env
    return run_scan(settings, storage, ScanRequest(pairs=PAIRS, **kw), alert_sinks=sinks)


def _use(monkeypatch, client):
    monkeypatch.setattr(scanner_mod, "OandaClient",
                        client if isinstance(client, type) else lambda s: client)


def _client_answering(env, monkeypatch, statuses):
    """A real client whose requests get ``statuses`` in turn, and the paths it asked for."""
    settings, _ = env
    left, seen = list(statuses), []

    def answer(request):
        seen.append(request.url.path)
        return httpx.Response(left.pop(0), json={"prices": []})

    real = httpx.Client
    monkeypatch.setattr(oanda_mod.httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(answer), **kw))
    monkeypatch.setattr(oanda_mod, "RETRY_DELAYS", (0, 0))
    return OandaClient(settings.model_copy(update={
        "oanda_api_key": "s3cret-token", "oanda_account_id": "101-001-1234567-001"})), seen


class TestFaultyServer:
    """2026-12-24: OANDA mixed 401 and 504 with good answers to the same valid token."""

    @pytest.mark.parametrize("statuses", [[401, 200], [504, 200], [504, 401, 200]])
    def test_blip_is_retried(self, env, monkeypatch, statuses):
        client, seen = _client_answering(env, monkeypatch, statuses)
        assert client.get_pricing(["EUR_USD"]) == []
        assert len(seen) == len(statuses)

    def test_outage_is_reported_without_the_account_id(self, env, monkeypatch):
        client, seen = _client_answering(env, monkeypatch, [504, 504, 504])
        with pytest.raises(httpx.HTTPStatusError) as err:
            client.get_pricing(["EUR_USD"])
        assert len(seen) == 3 and "101-001-1234567-001" in seen[0]
        assert "504" in str(err.value) and "1234567" not in str(err.value)

    def test_bad_request_is_not_retried(self, env, monkeypatch):
        client, seen = _client_answering(env, monkeypatch, [400])
        with pytest.raises(httpx.HTTPStatusError) as err:
            client.get_pricing(["NOT_REAL"])
        assert len(seen) == 1 and err.value.response.status_code == 400
        assert "1234567" not in str(err.value)

    def test_a_set_account_id_skips_the_lookup(self, env, monkeypatch):
        client, seen = _client_answering(env, monkeypatch, [200])
        client.get_pricing(["EUR_USD"])
        assert seen == ["/v3/accounts/101-001-1234567-001/pricing"]


class TestRefusedToken:
    def test_scan_stops_after_one_request_and_says_why(self, env, monkeypatch):
        RefusedOanda.calls = 0
        _use(monkeypatch, RefusedOanda)
        summary = _scan(env)
        assert RefusedOanda.calls == 1
        assert summary.pairs_scanned == 0 and summary.errors == 1
        assert "401" in summary.feed_error

    def test_client_turns_401_into_an_auth_error_without_the_token(self, env, monkeypatch):
        client, seen = _client_answering(env, monkeypatch, [401, 401, 401])
        with pytest.raises(OandaAuthError) as err:
            client.get_pricing(["EUR_USD"])
        assert len(seen) == 3
        assert "s3cret-token" not in str(err.value)

    def test_last_good_scan_survives_a_long_outage(self, env, monkeypatch):
        _, storage = env
        _scan(env)
        good = {s["pair"]: s["close"] for s in storage.load_latest_snapshots()}
        assert len(good) == len(PAIRS)

        _use(monkeypatch, RefusedOanda)
        for _ in range(MAX_SCAN_RUNS + 5):
            _scan(env)
        assert {s["pair"]: s["close"] for s in storage.load_latest_snapshots()} == good
        assert storage.load_last_good_scan()["pairs_scanned"] == len(PAIRS)
        with storage._connect() as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM forex_scan_runs").fetchone()[0] == MAX_SCAN_RUNS + 1


class TestFeedNotices:
    def test_one_push_per_outage_and_one_on_recovery(self, env, monkeypatch):
        sink = SpySink()
        _use(monkeypatch, RefusedOanda)
        _scan(env, [sink])
        assert sink.notices == []               # one failure can be a blip
        for _ in range(4):
            _scan(env, [sink])
        assert [t for t, _ in sink.notices] == ["Forex scanner: price feed down"]

        _use(monkeypatch, StubOanda)
        _scan(env, [sink])
        _scan(env, [sink])
        assert [t for t, _ in sink.notices][1:] == ["Forex scanner: price feed is back"]

    def test_a_second_process_does_not_push_again(self, env, monkeypatch):
        dashboard, runner = SpySink(), SpySink()
        _use(monkeypatch, RefusedOanda)
        for _ in range(3):
            _scan(env, [dashboard])
            _scan(env, [runner])
        assert len(dashboard.notices) + len(runner.notices) == 1

    def test_undelivered_push_is_retried(self, env, monkeypatch):
        _use(monkeypatch, RefusedOanda)
        for _ in range(3):
            _scan(env, [SpySink(works=False)])
        sink = SpySink()
        _scan(env, [sink])
        assert len(sink.notices) == 1

    def test_blip_that_recovers_pushes_nothing(self, env, monkeypatch):
        sink = SpySink()
        _use(monkeypatch, RefusedOanda)
        _scan(env, [sink])
        _use(monkeypatch, StubOanda)
        _scan(env, [sink])
        assert sink.notices == []

    def test_every_pair_failing_counts_as_the_feed_being_down(self, env, monkeypatch):
        class NoCandles(StubOanda):
            def get_candles(self, *a, **kw):
                raise RuntimeError("503 Service Unavailable")

        _use(monkeypatch, NoCandles)
        assert "503" in _scan(env).feed_error


def test_one_pair_without_candles_does_not_stop_the_others(env, monkeypatch):
    class OneEmpty(StubOanda):
        def get_candles(self, pair, granularity="M5", count=200):
            return [] if pair == "GBP_USD" else super().get_candles(pair, granularity, count)

    _use(monkeypatch, OneEmpty)
    summary = _scan(env)
    assert summary.pairs_scanned == len(PAIRS) - 1 and summary.errors == 1
    assert summary.feed_error is None


class TestStalePrices:
    BAR = "2026-07-26T23:30:00.000000000Z"

    def _quote(self, age=timedelta(0), tradeable=True):
        return ForexQuote(pair="EUR_USD", bid=1.1, ask=1.1001, spread_pips=1.0,
                          as_of=(NOW - age).isoformat(), tradeable=tradeable)

    def test_live_price_is_accepted(self):
        assert stale_reason(self._quote(), self.BAR, "M15", NOW) is None

    @pytest.mark.parametrize("quote_kw, bar, expected", [
        ({"tradeable": False}, BAR, "market closed"),
        ({"age": MAX_QUOTE_AGE + timedelta(minutes=5)}, BAR, "last quote"),
        ({}, "2026-07-24T20:45:00.000000000Z", "last candle"),
        ({}, None, "last candle"),
    ])
    def test_old_or_closed_is_refused(self, quote_kw, bar, expected):
        assert expected in stale_reason(self._quote(**quote_kw), bar, "M15", NOW)

    def test_missing_quote_is_refused(self):
        assert stale_reason(None, self.BAR, "M15", NOW) == "no live quote"

    @pytest.mark.parametrize("closed", [True, False])
    def test_closed_market_never_arms_or_alerts(self, env, monkeypatch, closed):
        """The same setup, with only OANDA's tradeable flag changed."""
        class Market(StubOanda):
            def __init__(self, settings=None):
                super().__init__(settings, pullback_bars=6)

            def get_pricing(self, pairs):
                return [q.model_copy(update={"tradeable": not closed})
                        for q in super().get_pricing(pairs)]

        _, storage = env
        sink = SpySink()
        _use(monkeypatch, Market)
        summary = _scan(env, [sink])
        assert summary.feed_error is None       # answering, just not trading
        if closed:
            assert summary.stale_pairs == len(PAIRS) and summary.signals_found == 0
            assert storage.load_alerts() == [] and sink.alerts == []
            assert storage.load_tracked_signals() == []
            for snap in storage.load_latest_snapshots():
                assert snap["trade_signal"] in ("WATCH_ONLY", "AVOID")
                assert "STALE PRICE (market closed)" in snap["risk_notes"]
        else:
            assert summary.stale_pairs == 0
            assert storage.load_alerts() and sink.alerts
            assert storage.load_tracked_signals()


# ── Outcomes after an outage ────────────────────────────────────────────────

def _bars(start, count, price=1.1000, step=15, overrides=None):
    out = []
    for i in range(count):
        ts = start + timedelta(minutes=step * i)
        lo, hi, close = (overrides or {}).get(ts, (price - 0.0002, price + 0.0002, price))
        out.append({"pair": "EUR_USD", "timeframe": "M15", "open": close,
                    "high": hi, "low": lo, "close": close, "volume": 1,
                    "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S.000000000Z")})
    return out


def _alert(**kw):
    return Alert(**{**dict(pair="EUR_USD", signal="STRONG_BUY", direction=1, entry=1.1000,
                           stop=1.0970, target=1.1045, stop_pips=30.0, target_pips=45.0,
                           rr_ratio=1.5, spread_pips=1.0,
                           cost_ratio=0.033, total_score=60.0, regime="TREND", session="London",
                           extension_score=0.0, urgency="HIGH", reason="test"), **kw})


def _backdate(storage, table, row_id, when):
    with storage._connect() as conn:
        conn.execute(f"UPDATE {table} SET created_at=? WHERE id=?",
                     (when.strftime("%Y-%m-%d %H:%M:%S"), row_id))


class TestTimeoutExit:
    # Tuesday 2026-07-14 10:00 UTC, so a 24h limit falls while the market is open.
    ENTRY = datetime(2026, 7, 14, 10, 0, tzinfo=timezone.utc)
    LIMIT = ENTRY + timedelta(hours=24)

    def _armed(self, storage, entry):
        assert storage.record_tracked_signal(
            pair="EUR_USD", signal="STRONG_BUY", direction=1, entry=1.1000, stop=1.0970,
            target=1.1045, stop_pips=30.0, target_pips=45.0, atr14=0.0006,
            entry_ts=entry.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"), spread_pips=0.0)
        row_id = storage.load_tracked_signals()[0]["id"]
        _backdate(storage, "forex_signal_tracking", row_id, entry)
        alert_id = storage.record_alert(_alert())
        _backdate(storage, "forex_alerts", alert_id, entry)

    def _outcomes(self, storage, bars):
        storage.evaluate_tracked_signals("EUR_USD", bars, max_hold_hours=24)
        storage.evaluate_alerts("EUR_USD", bars, max_hold_hours=24)
        with storage._connect() as conn:
            trades = [dict(r) for r in conn.execute("SELECT * FROM forex_trade_outcomes")]
        return trades, storage.load_alerts()[0]

    def test_closes_at_the_limit_not_at_the_latest_bar(self, env):
        """A target touched two days after the limit is not a win."""
        _, storage = env
        self._armed(storage, self.ENTRY)
        hit = self.LIMIT + timedelta(days=2)
        last = self.LIMIT - timedelta(minutes=15)
        bars = _bars(self.ENTRY - timedelta(hours=1), 400, overrides={
            hit: (1.1050, 1.1060, 1.1055), last: (1.1008, 1.1012, 1.1010)})
        (trade,), alert = self._outcomes(storage, bars)
        assert trade["exit_reason"] == alert["exit_reason"] == "TIMEOUT"
        assert trade["exit_price"] == alert["exit_price"] == pytest.approx(1.1010)
        assert trade["exit_ts"] == alert["exit_ts"] == last.strftime(
            "%Y-%m-%dT%H:%M:%S.000000000Z")

    def test_limit_on_a_weekend_waits_for_the_reopening_price(self, env):
        _, storage = env
        friday = datetime(2026, 7, 17, 15, 0, tzinfo=timezone.utc)
        self._armed(storage, friday)
        before = _bars(friday - timedelta(hours=1), 28)            # to Friday 21:00
        trades, alert = self._outcomes(storage, before)
        assert trades == [] and alert["status"] == "open"

        reopen = datetime(2026, 7, 19, 21, 0, tzinfo=timezone.utc)
        (trade,), alert = self._outcomes(storage, before + _bars(reopen, 4, price=1.0985))
        assert trade["exit_price"] == alert["exit_price"] == pytest.approx(1.0985)
        assert trade["exit_reason"] == "TIMEOUT"

    def test_scan_fetches_the_bars_it_missed(self, env, monkeypatch):
        """The stop was hit during the outage, before the 200 bars a scan fetches."""
        _, storage = env
        entry = NOW - timedelta(days=6)
        entry = entry.replace(minute=0, second=0)
        self._armed(storage, entry)
        stopped = entry + timedelta(hours=5)
        asked = []

        class Gap(StubOanda):
            def get_candles_range(self, pair, start, end, granularity="M5"):
                asked.append((pair, start, end, granularity))
                rows = _bars(entry - timedelta(hours=2), 600,
                             overrides={stopped: (1.0965, 1.1001, 1.0980)})
                return [ForexBar(**r) for r in rows if start <= r["timestamp"] <= end]

        _use(monkeypatch, Gap)
        _scan(env)
        assert [a[0] for a in asked] == ["EUR_USD"] and asked[0][3] == "M15"
        with storage._connect() as conn:
            trade = dict(conn.execute("SELECT * FROM forex_trade_outcomes").fetchone())
        assert (trade["exit_reason"], trade["exit_price"]) == ("STOP", 1.0970)
        closed = [a for a in storage.load_alerts() if a["status"] == "closed"]
        assert [a["exit_reason"] for a in closed] == ["STOP"]

    def test_open_trades_are_left_alone_when_the_gap_cannot_be_fetched(self, env, monkeypatch):
        _, storage = env
        self._armed(storage, NOW - timedelta(days=6))

        class Broken(StubOanda):
            def get_candles_range(self, *a, **kw):
                raise RuntimeError("timeout")

        _use(monkeypatch, Broken)
        assert _scan(env).pairs_scanned == len(PAIRS)
        assert storage.load_alerts()[-1]["status"] == "open"
        with storage._connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM forex_trade_outcomes").fetchone()[0] == 0


class TestOneAlertPerOpenSetup:
    def test_repeat_is_suppressed_until_the_first_closes(self, env):
        _, storage = env
        first = storage.record_alert(_alert(), cooldown_minutes=45)
        _backdate(storage, "forex_alerts", first, datetime.now(timezone.utc)
                  - timedelta(hours=3))
        assert storage.record_alert(_alert(), cooldown_minutes=45) is None
        short = _alert(signal="STRONG_SHORT", direction=-1, stop=1.1030, target=1.0955)
        assert storage.record_alert(short, cooldown_minutes=45) is not None

        with storage._connect() as conn:
            conn.execute("UPDATE forex_alerts SET status='closed' WHERE id=?", (first,))
        assert storage.record_alert(_alert(), cooldown_minutes=45) is not None


def test_summary_defaults_mean_healthy():
    assert ScanSummary().feed_error is None and ScanSummary().stale_pairs == 0
