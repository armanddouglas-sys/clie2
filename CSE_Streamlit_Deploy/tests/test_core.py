from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from cse_lamvo.data_engineering import adjust_for_corporate_actions, fill_illiquid_days
from cse_lamvo.optimizer import LAMVOConfig, optimize_portfolio
from cse_lamvo.risk import active_share, add_market_days, normalized_benchmark_levels, settlement_schedule


class DataEngineeringTests(unittest.TestCase):
    def test_split_adjustment_back_adjusts_prior_prices(self):
        prices = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"]),
                "ticker": ["AAA"] * 3,
                "close": [100.0, 102.0, 51.0],
                "volume": [100, 100, 200],
            }
        )
        actions = pd.DataFrame(
            {
                "date": [pd.Timestamp("2026-01-05")],
                "ticker": ["AAA"],
                "action_type": ["SUBDIVISION"],
                "cash_dividend": [np.nan],
                "rights_ratio": [np.nan],
                "rights_price": [np.nan],
                "split_ratio": [2.0],
                "scrip_ratio": [np.nan],
            }
        )
        result = adjust_for_corporate_actions(prices, actions)
        self.assertAlmostEqual(result.iloc[1]["adjusted_close"], 51.0)
        self.assertAlmostEqual(result.iloc[2]["adjusted_close"], 51.0)

    def test_missing_day_is_forward_filled_and_flagged(self):
        prices = pd.DataFrame(
            {
                "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-01"]),
                "ticker": ["AAA", "AAA", "BBB"],
                "close": [10.0, 10.5, 20.0],
                "volume": [100, 120, 50],
                "bid": [np.nan] * 3,
                "ask": [np.nan] * 3,
            }
        )
        result = fill_illiquid_days(prices)
        bbb_day_2 = result[(result["ticker"] == "BBB") & (result["date"] == pd.Timestamp("2026-01-02"))].iloc[0]
        self.assertEqual(bbb_day_2["close"], 20.0)
        self.assertTrue(bool(bbb_day_2["stale_price"]))
        self.assertEqual(bbb_day_2["volume"], 0.0)


class OptimizerTests(unittest.TestCase):
    def test_optimizer_enforces_caps_long_only_and_full_investment(self):
        n = 12
        tickers = [f"S{i:02d}" for i in range(n)]
        holdings = pd.DataFrame(
            {
                "ticker": tickers,
                "sector": ["Banks"] * n,
                "current_weight": [1 / n] * n,
                "market_value": [1_000_000 / n] * n,
                "adtv_30d_lkr": [10_000_000] * n,
                "bid_ask_spread_pct": [0.01] * n,
                "expected_return": np.linspace(0.06, 0.18, n),
            }
        )
        rng = np.random.default_rng(7)
        returns = pd.DataFrame(rng.normal(0.0003, 0.01, (180, n)), columns=tickers)
        result = optimize_portfolio(
            holdings,
            returns,
            portfolio_value=1_000_000,
            config=LAMVOConfig(max_stock_weight=0.10, max_adtv_fraction=0.20),
        )
        weights = result.allocations["target_weight"]
        self.assertAlmostEqual(weights.sum(), 1.0, places=7)
        self.assertGreaterEqual(weights.min(), -1e-10)
        self.assertLessEqual(weights.max(), 0.1000001)


class RiskTests(unittest.TestCase):
    def test_active_share(self):
        p = pd.Series({"A": 0.6, "B": 0.4})
        b = pd.Series({"A": 0.5, "B": 0.5})
        self.assertAlmostEqual(active_share(p, b), 0.1)

    def test_blank_benchmark_levels_do_not_raise(self):
        levels = pd.Series([np.nan, np.nan], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
        normalized = normalized_benchmark_levels(levels)
        self.assertTrue(normalized.dropna().empty)

    def test_benchmark_levels_normalize_from_first_valid_value(self):
        levels = pd.Series([np.nan, 100.0, 105.0])
        normalized = normalized_benchmark_levels(levels)
        self.assertTrue(np.isnan(normalized.iloc[0]))
        self.assertAlmostEqual(normalized.iloc[1], 1.0)
        self.assertAlmostEqual(normalized.iloc[2], 1.05)

    def test_market_days_skip_weekend_and_holiday(self):
        date = pd.Timestamp("2026-07-17")  # Friday
        holiday = pd.DatetimeIndex(["2026-07-20"])
        self.assertEqual(add_market_days(date, 2, holiday), pd.Timestamp("2026-07-22"))

    def test_t2_cash_lockup(self):
        trades = pd.DataFrame(
            {
                "trade_date": [pd.Timestamp("2026-07-16")],
                "settlement_date": [pd.NaT],
                "ticker": ["AAA"],
                "side": ["BUY"],
                "gross_value": [1_000_000.0],
                "fees": [10_000.0],
            }
        )
        blotter, schedule = settlement_schedule(trades, margin_rate=0.15)
        self.assertEqual(blotter.iloc[0]["settlement_date"], pd.Timestamp("2026-07-20"))
        self.assertEqual(schedule.iloc[0]["buy_cash_locked"], 1_010_000.0)
        self.assertEqual(schedule.iloc[0]["margin_requirement"], 150_000.0)


if __name__ == "__main__":
    unittest.main()
