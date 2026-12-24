from __future__ import annotations
from typing import List, Optional
from datetime import datetime, timezone
import time

import httpx

from .config import AppSettings
from .models import ForexBar, ForexQuote
from .pairs import spread_to_pips


_WEEKDAYS = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY")


# Seconds to wait before each retry. When OANDA's servers are faulty they answer 401 as
# well as 5xx at random, valid token or not, and the same request soon works again.
RETRY_DELAYS = (1.0, 2.0)


class OandaAuthError(RuntimeError):
    """OANDA refused the token on every try. Asking again per pair cannot help."""


class OandaClient:
    def __init__(self, settings: AppSettings) -> None:
        self._base_url = settings.base_url
        self._token = settings.oanda_api_key or ""
        self._account_id = settings.oanda_account_id or ""
        self._timeout = settings.request_timeout_seconds

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept-Datetime-Format": "RFC3339",
            "Content-Type": "application/json",
        }

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        url = f"{self._base_url}{path}"
        with httpx.Client(timeout=self._timeout) as client:
            for delay in (*RETRY_DELAYS, None):
                resp = client.get(url, headers=self._headers(), params=params)
                retryable = resp.status_code == 401 or resp.status_code >= 500
                if delay is None or not retryable:
                    break
                time.sleep(delay)
        tries = len(RETRY_DELAYS) + 1
        if resp.status_code == 401:
            raise OandaAuthError(
                f"OANDA refused the API token {tries} times in a row (401 Unauthorized). "
                "OANDA can do this to a valid token while its servers are faulty, so wait "
                "for a few more scans first. If it keeps failing, generate a new token, set "
                "OANDA_API_KEY in .env, then restart the dashboard and the alert runner."
            )
        if not resp.is_success:
            # Not raise_for_status(): its message includes the URL, which contains the
            # account ID, and scan errors are pushed to the phone.
            status = f"HTTP {resp.status_code} {resp.reason_phrase}".strip()
            raise httpx.HTTPStatusError(
                f"OANDA's servers are failing ({status}, {tries} tries)"
                if resp.status_code >= 500 else f"OANDA rejected the request ({status})",
                request=resp.request, response=resp,
            )
        return resp.json()

    def resolve_account_id(self) -> str:
        """Fetch first account ID if not already set; validates the API key."""
        if self._account_id:
            return self._account_id
        data = self._get("/v3/accounts")
        accounts = data.get("accounts", [])
        if not accounts:
            raise ValueError("No OANDA accounts found for this API key.")
        self._account_id = accounts[0]["id"]
        return self._account_id

    def get_pricing(self, pairs: List[str]) -> List[ForexQuote]:
        """Fetch current bid/ask for a list of instruments in a single call."""
        account_id = self.resolve_account_id()
        instruments = ",".join(pairs)
        data = self._get(
            f"/v3/accounts/{account_id}/pricing",
            params={"instruments": instruments},
        )
        quotes: List[ForexQuote] = []
        now_str = datetime.now(timezone.utc).isoformat()
        for price in data.get("prices", []):
            pair = price.get("instrument", "")
            bids = price.get("bids", [])
            asks = price.get("asks", [])
            if not bids or not asks:
                continue
            bid = float(bids[0]["price"])
            ask = float(asks[0]["price"])
            spread = ask - bid
            quotes.append(
                ForexQuote(
                    pair=pair,
                    bid=bid,
                    ask=ask,
                    spread_pips=spread_to_pips(pair, spread),
                    as_of=price.get("time", now_str),
                    tradeable=bool(price.get("tradeable", True)),
                )
            )
        return quotes

    def get_financing(self, pairs: List[str]) -> List[dict]:
        """
        OANDA's overnight financing rates: what holding each side past 17:00 ET costs.

        ``long_rate`` / ``short_rate`` are annual decimals (0.05 = 5%); negative means
        the position pays. ``days_charged`` maps weekday (0 = Monday) to the number of
        days billed, which is how the weekend is charged on one weeknight.
        """
        account_id = self.resolve_account_id()
        data = self._get(f"/v3/accounts/{account_id}/instruments",
                         params={"instruments": ",".join(pairs)})
        out = []
        for inst in data.get("instruments", []):
            fin = inst.get("financing") or {}
            if fin.get("longRate") is None or fin.get("shortRate") is None:
                continue
            out.append({
                "pair": inst.get("name", ""),
                "long_rate": float(fin["longRate"]),
                "short_rate": float(fin["shortRate"]),
                "days_charged": {
                    _WEEKDAYS.index(d["dayOfWeek"]): int(d.get("daysCharged", 0))
                    for d in fin.get("financingDaysOfWeek", [])
                    if d.get("dayOfWeek") in _WEEKDAYS
                },
            })
        return out

    def get_candles(
        self,
        pair: str,
        granularity: str = "M5",
        count: int = 200,
    ) -> List[ForexBar]:
        """Fetch OHLCV candles for an instrument."""
        data = self._get(
            f"/v3/instruments/{pair}/candles",
            params={"granularity": granularity, "count": count, "price": "M"},
        )
        return self._parse_candles(data, pair, granularity)

    def get_candles_range(
        self,
        pair: str,
        start: str,
        end: str,
        granularity: str = "M5",
    ) -> List[ForexBar]:
        """
        Fetch every completed candle in ``[start, end]`` (RFC3339 strings).

        ``get_candles`` can only reach backwards from now by ``count``, which is fine
        for live scanning but useless for replaying a trade that closed weeks ago.
        OANDA caps a single response at 5000 candles, so this pages forward on the
        last returned timestamp until the window is covered. The API rejects
        ``from``+``to``+``count`` together, so paging uses ``from``+``count`` and the
        tail is trimmed against ``end`` here.
        """
        bars: List[ForexBar] = []
        cursor = start
        seen: set = set()
        while cursor < end:
            data = self._get(
                f"/v3/instruments/{pair}/candles",
                params={
                    "granularity": granularity, "price": "M",
                    "from": cursor, "count": 5000,
                },
            )
            page = self._parse_candles(data, pair, granularity)
            fresh = [b for b in page if b.timestamp not in seen]
            if not fresh:
                break  # no forward progress (weekend gap or end of history)
            seen.update(b.timestamp for b in fresh)
            bars.extend(b for b in fresh if b.timestamp <= end)
            cursor = fresh[-1].timestamp
        return bars

    @staticmethod
    def _parse_candles(data: dict, pair: str, granularity: str) -> List[ForexBar]:
        bars: List[ForexBar] = []
        for candle in data.get("candles", []):
            # Skip the still-forming bar — including it makes every indicator
            # (RSI/MACD/EMA/breakout) repaint until the candle closes.
            if not candle.get("complete", False):
                continue
            mid = candle.get("mid")
            if mid is None:
                continue
            bars.append(
                ForexBar(
                    pair=pair,
                    timeframe=granularity,
                    timestamp=candle["time"],
                    open=float(mid["o"]),
                    high=float(mid["h"]),
                    low=float(mid["l"]),
                    close=float(mid["c"]),
                    volume=int(candle.get("volume", 0)),
                )
            )
        return bars
