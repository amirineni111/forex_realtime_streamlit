"""
Interest rates: what each central bank charges, and what holding a pair costs.

Two different numbers, from two sources:

  * **Policy rate and 10Y yield** per currency, mirrored from ``forex_rates_daily``
    in SQL Server (filled daily at 18:00 ET by the ``sqlserver_copilot_forex`` repo).
    Context for the direction of a pair.
  * **Financing** per pair and side, from OANDA. This is the rate actually applied to
    a position held past 17:00 ET, broker markup included, so it is a trading cost.

Both carry the date of the underlying observation. The SQL table is forward-filled,
so its newest *row* is always recent even when the value in it is months old; that is
how non-US yields stayed frozen at June 2026 for six months without anyone noticing.
Age is therefore always judged on the observation date.

Nothing here feeds the score, the quality gate or the model. It is recorded and shown.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from .pairs import pip_value
from .timeutil import parse_ts

US_EASTERN = ZoneInfo("America/New_York")
ROLLOVER_ET = time(17, 0)

# The upstream rates job runs at 18:00 ET; allow it a margin.
RATES_READY_ET = time(18, 15)

SYNC_KIND_RATES = "rates"
RATES_HISTORY_DAYS = 120
FINANCING_MAX_AGE_HOURS = 12

RATE_CURRENCIES = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD")

# Oldest acceptable observation, in calendar days. Policy rates outside USD/EUR come
# from a weekly BIS release; 10Y yields outside USD/EUR are monthly averages, dated the
# 1st and published about 45 days later.
_DAILY_CURRENCIES = ("USD", "EUR")
MAX_AGE_DAYS = {
    "policy_rate": {True: 7, False: 21},
    "yield_10y": {True: 7, False: 85},
}


# ── Overnight financing ─────────────────────────────────────────────────────

def nightly_pips(pair: str, direction: int, price: float, financing: Optional[dict],
                 days: int = 1) -> Optional[float]:
    """
    Pips credited (+) or charged (-) for holding ``direction`` over one rollover.

    An approximation: OANDA applies the annual rate over 365 days to the position's
    value at the time, and ``price`` stands in for that.
    """
    if not financing or not price:
        return None
    rate = financing.get("long_rate" if direction >= 0 else "short_rate")
    if rate is None:
        return None
    return price * rate / 365.0 * days / pip_value(pair)


def rollover_days(entry: datetime, exit_: datetime, days_charged: Dict[int, int]) -> int:
    """Days of financing billed between two times: one 17:00 ET rollover per night."""
    start, end = entry.astimezone(US_EASTERN), exit_.astimezone(US_EASTERN)
    total, day = 0, start.date()
    while day <= end.date():
        rollover = datetime.combine(day, ROLLOVER_ET, tzinfo=US_EASTERN)
        if start < rollover <= end:
            total += days_charged.get(day.weekday(), 0)
        day += timedelta(days=1)
    return total


def trade_financing_pips(pair: str, direction: int, price: float,
                         financing: Optional[dict], entry: Optional[datetime],
                         exit_: Optional[datetime]) -> Optional[float]:
    """Total financing for one trade, or None when it cannot be known."""
    if not financing or entry is None or exit_ is None:
        return None
    days = rollover_days(entry, exit_, financing.get("days_charged") or {})
    if days == 0:
        return 0.0
    pips = nightly_pips(pair, direction, price, financing, days)
    return None if pips is None else round(pips, 2)


def refresh_financing(storage, client, pairs: List[str],
                      now: Optional[datetime] = None) -> int:
    """Fetch OANDA financing when the stored copy is missing a pair or has aged out."""
    now = now or datetime.now(timezone.utc)
    stored = storage.load_financing()
    fresh_after = now - timedelta(hours=FINANCING_MAX_AGE_HOURS)
    due = [p for p in pairs if p not in stored
           or (parse_ts(stored[p]["fetched_at"]) or fresh_after) <= fresh_after]
    if not due:
        return 0
    return storage.save_financing(client.get_financing(pairs))


# ── Central bank rates (SQL Server mirror) ──────────────────────────────────

def expected_rates_date(now: Optional[datetime] = None) -> date:
    """The newest business day the upstream job should already have written."""
    local = (now or datetime.now(timezone.utc)).astimezone(US_EASTERN)
    day = local.date()
    if local.time() < RATES_READY_ET:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def sync_rates(storage, settings, now: Optional[datetime] = None,
               force: bool = False) -> dict:
    """
    Mirror recent ``forex_rates_daily`` rows into SQLite when the mirror is behind.

    Same contract as ``ml_sync.sync_predictions``: at most one attempt per throttle
    window, failures logged so an unreachable server is not redialled every refresh,
    and always a status dict rather than an exception.
    """
    from .sqlserver import MLSourceError, fetch_rates

    now = now or datetime.now(timezone.utc)
    if not settings.ml_source_configured:
        return {"status": "skipped", "reason": "SQL Server is not configured", "rows": 0}
    if not force:
        newest = storage.load_rates_max_date()
        if newest and newest >= expected_rates_date(now).isoformat():
            return {"status": "skipped", "reason": f"up to date ({newest})", "rows": 0}
        last = storage.load_ml_last_sync(kind=SYNC_KIND_RATES)
        attempted = parse_ts(last.get("attempted_at")) if last else None
        if attempted and (now - attempted) < timedelta(
                minutes=settings.ml_sync_min_interval_minutes):
            return {"status": "skipped", "reason": "throttled", "rows": 0}
    try:
        rows = fetch_rates(settings, now.date() - timedelta(days=RATES_HISTORY_DAYS))
    except MLSourceError as exc:
        storage.log_ml_sync(SYNC_KIND_RATES, "error", 0, None, str(exc))
        return {"status": "error", "reason": str(exc), "rows": 0}
    saved = storage.save_central_bank_rates(rows)
    newest = storage.load_rates_max_date()
    storage.log_ml_sync(SYNC_KIND_RATES, "ok", saved, newest, "")
    return {"status": "ok", "reason": f"synced through {newest}", "rows": saved}


def rate_status(ccy: str, field: str, value: Optional[float], obs_date: Optional[str],
                today: Optional[date] = None) -> dict:
    """``{"age_days", "stale", "note"}`` for one currency's rate."""
    if value is None:
        return {"age_days": None, "stale": True, "note": "missing"}
    if not obs_date:
        return {"age_days": None, "stale": True, "note": "observation date unknown"}
    today = today or datetime.now(US_EASTERN).date()
    age = (today - date.fromisoformat(obs_date)).days
    limit = MAX_AGE_DAYS[field][ccy in _DAILY_CURRENCIES]
    return {"age_days": age, "stale": age > limit,
            "note": f"{age} days old, limit {limit}" if age > limit else ""}


def currency_table(rows: List[dict], today: Optional[date] = None) -> List[dict]:
    """Newest mirrored row per currency, with each value's age and stale flag."""
    latest: Dict[str, dict] = {}
    for row in sorted(rows, key=lambda r: r["trading_date"]):
        latest[row["ccy"]] = row
    out = []
    for ccy in RATE_CURRENCIES:
        row = latest.get(ccy, {})
        entry = {"ccy": ccy, "yield_2y": row.get("yield_2y")}
        for field in ("policy_rate", "yield_10y"):
            obs = row.get(f"{field}_obs_date")
            entry[field] = row.get(field)
            entry[f"{field}_obs_date"] = obs
            entry[f"{field}_status"] = rate_status(ccy, field, row.get(field), obs, today)
        out.append(entry)
    return out


def stale_rates(table: List[dict]) -> List[str]:
    """Readable list of every missing or out-of-date rate in ``currency_table``."""
    labels = {"policy_rate": "policy rate", "yield_10y": "10Y yield"}
    return [f"{row['ccy']} {label} ({row[f'{field}_status']['note']})"
            for row in table for field, label in labels.items()
            if row[f"{field}_status"]["stale"]]


def pair_table(pairs: List[str], table: List[dict], financing: Dict[str, dict],
               prices: Dict[str, float]) -> List[dict]:
    """Rate differentials (base minus quote) and nightly financing for each pair."""
    by_ccy = {row["ccy"]: row for row in table}

    def _diff(pair, field):
        base, quote = (by_ccy.get(c, {}).get(field) for c in pair.split("_"))
        return None if base is None or quote is None else round(base - quote, 3)

    out = []
    for pair in pairs:
        if pair.count("_") != 1:
            continue
        fin, price = financing.get(pair), prices.get(pair)
        nights = {side: nightly_pips(pair, d, price, fin) for side, d in
                  (("long", 1), ("short", -1))}
        charged = (fin or {}).get("days_charged") or {}
        out.append({
            "pair": pair,
            "policy_diff": _diff(pair, "policy_rate"),
            "yield_10y_diff": _diff(pair, "yield_10y"),
            "long_pips": nights["long"], "short_pips": nights["short"],
            "multi_day": ", ".join(
                f"{'Mon Tue Wed Thu Fri Sat Sun'.split()[wd]} x{n}"
                for wd, n in sorted(charged.items()) if n > 1),
        })
    return out
