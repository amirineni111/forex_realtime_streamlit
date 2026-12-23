"""Interest rates: ages judged on the observation, financing arithmetic, stale ML closes."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

import forex.sqlserver as sqlserver
from forex.alerts import Alert
from forex.config import AppSettings
from forex.ml_sync import stale_base_date
from forex.rates import (
    currency_table, expected_rates_date, nightly_pips, pair_table, refresh_financing,
    rollover_days, stale_rates, sync_rates, trade_financing_pips,
)
from forex.storage import Storage

DAYS = {0: 1, 1: 1, 2: 3, 3: 1, 4: 1, 5: 0, 6: 0}      # triple on Wednesday
FIN = {"long_rate": -0.0365, "short_rate": 0.0073, "days_charged": DAYS}
TODAY = date(2026, 12, 22)


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "rates.sqlite3")


def _et(*args):
    from forex.rates import US_EASTERN
    return datetime(*args, tzinfo=US_EASTERN)


def _row(ccy, day="2026-12-22", policy=4.0, y10=4.2, policy_obs="2026-12-21",
         y10_obs="2026-12-21"):
    return {"trading_date": day, "ccy": ccy, "policy_rate": policy, "yield_2y": None,
            "yield_10y": y10, "policy_rate_obs_date": policy_obs, "yield_10y_obs_date": y10_obs}


class TestFinancing:
    def test_pips_per_night(self):
        # 3.65% a year is 0.01% a day: 1.1000 x 0.0001 = 0.00011 = 1.1 pips.
        assert nightly_pips("EUR_USD", 1, 1.1000, FIN) == pytest.approx(-1.1)
        assert nightly_pips("EUR_USD", -1, 1.1000, FIN) == pytest.approx(0.22)
        assert nightly_pips("USD_JPY", 1, 150.0, FIN) == pytest.approx(-1.5)

    def test_unknown_financing_is_unknown_not_zero(self):
        assert nightly_pips("EUR_USD", 1, 1.1, None) is None
        assert nightly_pips("EUR_USD", 1, 1.1, {"long_rate": None}) is None
        assert trade_financing_pips("EUR_USD", 1, 1.1, None, _et(2026, 12, 1), _et(2026, 12, 2)) is None

    @pytest.mark.parametrize("start, end, days", [
        (_et(2026, 12, 1, 9), _et(2026, 12, 1, 16, 59), 0),
        (_et(2026, 12, 1, 9), _et(2026, 12, 1, 17, 0), 1),        # Tuesday rollover
        (_et(2026, 12, 1, 17, 0), _et(2026, 12, 2, 12), 0),       # opened at the rollover
        (_et(2026, 12, 2, 9), _et(2026, 12, 3, 9), 3),            # Wednesday counts triple
        (_et(2026, 12, 4, 9), _et(2026, 12, 7, 9), 1),            # Friday, then a weekend
    ])
    def test_rollovers_are_counted_at_5pm_new_york(self, start, end, days):
        assert rollover_days(start, end, DAYS) == days
        assert rollover_days(start.astimezone(timezone.utc),
                             end.astimezone(timezone.utc), DAYS) == days

    def test_refresh_only_when_missing_or_aged_out(self, storage):
        class Client:
            calls = 0

            def get_financing(self, pairs):
                self.calls += 1
                return [{"pair": p, **FIN} for p in pairs]

        client, now = Client(), datetime.now(timezone.utc)
        assert refresh_financing(storage, client, ["EUR_USD"], now) == 1
        assert refresh_financing(storage, client, ["EUR_USD"], now) == 0
        assert refresh_financing(storage, client, ["EUR_USD", "USD_JPY"], now) == 2
        assert refresh_financing(storage, client, ["EUR_USD"], now + timedelta(hours=13)) == 1
        assert client.calls == 3
        assert storage.load_financing()["EUR_USD"]["days_charged"] == DAYS

    def test_outcome_records_financing_without_changing_r(self, storage):
        storage.save_financing([{"pair": "EUR_USD", **FIN}])
        assert storage.record_tracked_signal(
            pair="EUR_USD", signal="STRONG_BUY", direction=1, entry=1.1000, stop=1.0970,
            target=1.1045, stop_pips=30.0, target_pips=45.0, atr14=0.0006,
            entry_ts="2026-12-01T15:00:00.000000000Z", spread_pips=0.0)
        bar = {"timestamp": "2026-12-02T10:00:00.000000000Z", "open": 1.104, "high": 1.105,
               "low": 1.103, "close": 1.1048}
        assert storage.evaluate_tracked_signals("EUR_USD", [bar], max_hold_hours=48) == 1
        with storage._connect() as conn:
            row = dict(conn.execute("SELECT * FROM forex_trade_outcomes").fetchone())
        assert row["financing_pips"] == pytest.approx(-1.1)
        assert row["r_multiple"] == pytest.approx(1.5)

    def test_alert_text_mentions_the_nightly_cost(self):
        kw = dict(pair="EUR_USD", signal="STRONG_BUY", direction=1, entry=1.1, stop=1.097,
                  target=1.1045, stop_pips=30.0, target_pips=45.0, rr_ratio=1.5,
                  spread_pips=1.0, cost_ratio=0.033, total_score=60.0, regime="TREND",
                  session="London", extension_score=0.0, urgency="HIGH", reason="test")
        assert "-1.1p per night" in Alert(**kw, financing_pips_night=-1.1).body()
        assert "per night" not in Alert(**kw).body()


class TestRateAges:
    def test_forward_filled_row_is_judged_on_its_observation(self):
        """The June yield carried on today's row is exactly what went unnoticed."""
        table = currency_table([_row(c) for c in ("USD", "EUR", "CHF", "AUD", "CAD", "NZD")]
                               + [_row("GBP", y10_obs="2026-06-01"),
                                  _row("JPY", y10=None, y10_obs=None)], TODAY)
        by = {r["ccy"]: r for r in table}
        assert by["GBP"]["yield_10y_status"]["stale"] and not by["GBP"]["policy_rate_status"]["stale"]
        assert by["JPY"]["yield_10y_status"]["note"] == "missing"
        assert [s.split(" (")[0] for s in stale_rates(table)] == ["GBP 10Y yield", "JPY 10Y yield"]

    def test_monthly_series_are_not_flagged_for_being_monthly(self):
        row = _row("CAD", policy_obs="2026-12-10", y10_obs="2026-10-01")
        entry = [r for r in currency_table([row], TODAY) if r["ccy"] == "CAD"][0]
        assert not entry["policy_rate_status"]["stale"] and not entry["yield_10y_status"]["stale"]
        same_age_usd = [r for r in currency_table([{**row, "ccy": "USD"}], TODAY)
                        if r["ccy"] == "USD"][0]
        assert same_age_usd["policy_rate_status"]["stale"]

    def test_value_without_an_observation_date_is_not_trusted(self):
        entry = currency_table([_row("USD", policy_obs=None)], TODAY)[0]
        assert entry["policy_rate_status"]["stale"]

    def test_pair_table_differentials_are_base_minus_quote(self):
        table = currency_table([_row("USD", policy=3.75), _row("JPY", policy=0.75)], TODAY)
        (row,) = pair_table(["USD_JPY"], table, {"USD_JPY": FIN}, {"USD_JPY": 150.0})
        assert row["policy_diff"] == pytest.approx(3.0)
        assert row["long_pips"] == pytest.approx(-1.5) and row["multi_day"] == "Wed x3"
        (blank,) = pair_table(["EUR_USD"], table, {}, {})
        assert blank["policy_diff"] is None and blank["long_pips"] is None


class TestSync:
    NOW = datetime(2026, 12, 23, 1, 0, tzinfo=timezone.utc)      # Tue 20:00 ET

    def _settings(self, tmp_path):
        return AppSettings(db_path=tmp_path / "x.sqlite3", sql_server="srv",
                           sql_database="db", sql_username="u", sql_password="p")

    def test_expected_date_follows_the_evening_job(self):
        assert expected_rates_date(_et(2026, 12, 22, 18, 30)) == date(2026, 12, 22)
        assert expected_rates_date(_et(2026, 12, 22, 9)) == date(2026, 12, 21)
        assert expected_rates_date(_et(2026, 12, 21, 9)) == date(2026, 12, 18)

    def test_reads_once_then_stays_quiet_when_up_to_date(self, storage, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(sqlserver, "fetch_rates",
                            lambda s, since: calls.append(since) or [_row("USD")])
        settings = self._settings(tmp_path)
        assert settings.ml_source_configured
        assert sync_rates(storage, settings, self.NOW)["status"] == "ok"
        assert sync_rates(storage, settings, self.NOW)["status"] == "skipped"
        assert len(calls) == 1

    def test_failure_is_reported_and_throttled(self, storage, tmp_path, monkeypatch):
        calls = []

        def _down(settings, since):
            calls.append(1)
            raise sqlserver.MLSourceError("server unreachable")

        monkeypatch.setattr(sqlserver, "fetch_rates", _down)
        settings, now = self._settings(tmp_path), datetime.now(timezone.utc)
        assert sync_rates(storage, settings, now)["status"] == "error"
        assert sync_rates(storage, settings, now)["reason"] == "throttled"
        assert len(calls) == 1


class TestStaleBaseClose:
    def _save(self, storage, day, closes):
        storage.save_ml_predictions([{
            "pair": p, "prediction_date": day, "target_date": day, "model_name": "m",
            "predicted_signal": "BUY", "base_close": c} for p, c in closes.items()])

    CLOSES = {"EUR_USD": 1.1, "GBP_USD": 1.27, "USD_JPY": 150.0}

    def test_identical_closes_point_back_to_the_earlier_run(self, storage):
        self._save(storage, "2026-12-18", self.CLOSES)
        self._save(storage, "2026-12-21", self.CLOSES)
        assert stale_base_date(storage) == "2026-12-18"

    def test_one_real_move_means_the_closes_are_genuine(self, storage):
        self._save(storage, "2026-12-18", self.CLOSES)
        self._save(storage, "2026-12-21", {**self.CLOSES, "EUR_USD": 1.1005})
        assert stale_base_date(storage) is None

    def test_nothing_to_compare(self, storage):
        assert stale_base_date(storage) is None
        self._save(storage, "2026-12-21", self.CLOSES)
        assert stale_base_date(storage) is None
