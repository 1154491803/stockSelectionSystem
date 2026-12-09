"""
单元测试
=========

测试核心模块的功能正确性。

运行方式:
    pytest tests/ -v
    或
    python -m pytest tests/ -v
"""

import sys
import os
import unittest
from datetime import datetime, timedelta

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.config import Config
from src.models import FinancialMetrics, TechnicalIndicators, SignalType
from src.core.multi_factor_scorer import (
    FactorScorer, MultiFactorScorer, StockPoolFilter, AlphaZoo
)
from src.core.backtest import BacktestEngine, BacktestConfig, Trade
from src.data.source import SimulatedSource, create_data_source


class TestFactorScorer(unittest.TestCase):
    """测试因子评分器"""

    def setUp(self):
        self.scorer = FactorScorer()

    def test_deterministic_scoring(self):
        """测试评分确定性：相同输入必须产生相同输出"""
        score1, ic1 = self.scorer.score_single_factor('roe', 15.0)
        score2, ic2 = self.scorer.score_single_factor('roe', 15.0)
        self.assertEqual(score1, score2, "相同因子值必须产生相同分数")
        self.assertEqual(ic1, ic2, "相同因子值必须产生相同IC")

    def test_high_roe_scores_high(self):
        """测试高ROE获得高分"""
        high_score, _ = self.scorer.score_single_factor('roe', 25.0)
        low_score, _ = self.scorer.score_single_factor('roe', 3.0)
        self.assertGreater(high_score, low_score,
                           "高ROE(25%)应比低ROE(3%)得分高")

    def test_low_pe_scores_high(self):
        """测试低PE获得高分（反向因子）"""
        low_pe_score, _ = self.scorer.score_single_factor('pe', 8.0)
        high_pe_score, _ = self.scorer.score_single_factor('pe', 60.0)
        self.assertGreater(low_pe_score, high_pe_score,
                           "低PE(8)应比高PE(60)得分高")

    def test_score_range(self):
        """测试分数在0-100范围内"""
        test_values = [-100, -10, 0, 1, 10, 50, 100, 1000]
        for value in test_values:
            score, ic = self.scorer.score_single_factor('roe', value)
            self.assertGreaterEqual(score, 0, f"roe={value} 分数应>=0")
            self.assertLessEqual(score, 100, f"roe={value} 分数应<=100")

    def test_unknown_factor_neutral(self):
        """测试未知因子返回中性分"""
        score, ic = self.scorer.score_single_factor('unknown_factor', 999)
        self.assertEqual(score, 50.0, "未知因子应返回中性分50")

    def test_icir_weights_sum_to_one(self):
        """测试ICIR权重之和为1"""
        scores = [(80.0, 0.05), (60.0, 0.03), (40.0, 0.01)]
        weights = self.scorer.calculate_icir_weights(scores)
        self.assertAlmostEqual(sum(weights), 1.0, places=6,
                               msg="ICIR权重之和应为1")

    def test_empty_factor_scores(self):
        """测试空因子列表"""
        weights = self.scorer.calculate_icir_weights([])
        self.assertEqual(weights, [], "空列表应返回空权重")


class TestMultiFactorScorer(unittest.TestCase):
    """测试多因子评分器"""

    def setUp(self):
        self.scorer = MultiFactorScorer()
        self.financial = FinancialMetrics(
            roe=20.0,
            pe=15.0,
            pb=3.0,
            dividend_yield=2.5,
            revenue_growth_yoy=15.0,
            profit_growth_yoy=12.0,
            debt_to_asset=40.0,
            current_ratio=2.0
        )
        self.technical = TechnicalIndicators(
            rsi_12=55.0,
            macd=0.15,
            volume_ratio=1.2
        )

    def test_score_stock_deterministic(self):
        """测试股票评分确定性"""
        score1 = self.scorer.score_stock('600519', '测试股票',
                                         self.financial, self.technical)
        score2 = self.scorer.score_stock('600519', '测试股票',
                                         self.financial, self.technical)
        self.assertEqual(score1.total_score, score2.total_score,
                         "相同输入必须产生相同总分")

    def test_score_stock_range(self):
        """测试总分在0-100范围内"""
        score = self.scorer.score_stock('600519', '测试股票',
                                        self.financial, self.technical)
        self.assertGreaterEqual(score.total_score, 0)
        self.assertLessEqual(score.total_score, 100)

    def test_good_fundamentals_score_higher(self):
        """测试优质基本面获得更高评分"""
        good_financial = FinancialMetrics(
            roe=25.0, pe=12.0, pb=2.0, dividend_yield=3.0,
            revenue_growth_yoy=20.0, profit_growth_yoy=18.0,
            debt_to_asset=30.0, current_ratio=3.0
        )
        bad_financial = FinancialMetrics(
            roe=3.0, pe=80.0, pb=10.0, dividend_yield=0.5,
            revenue_growth_yoy=-5.0, profit_growth_yoy=-10.0,
            debt_to_asset=90.0, current_ratio=0.8
        )

        good_score = self.scorer.score_stock('TEST', '优质股',
                                             good_financial, self.technical)
        bad_score = self.scorer.score_stock('TEST', '劣质股',
                                            bad_financial, self.technical)

        self.assertGreater(good_score.fundamental_score,
                           bad_score.fundamental_score,
                           "优质基本面应获得更高的基本面评分")

    def test_news_score_included(self):
        """测试news_score正确纳入综合评分"""
        score_low_news = self.scorer.score_stock('TEST', '测试',
                                                 self.financial, self.technical,
                                                 news_score=20.0)
        score_high_news = self.scorer.score_stock('TEST', '测试',
                                                  self.financial, self.technical,
                                                  news_score=90.0)

        self.assertGreater(score_high_news.total_score,
                           score_low_news.total_score,
                           "高消息面评分应提高总分")

    def test_weights_sum_to_one(self):
        """测试评分权重总和为1"""
        config = Config()
        total_weight = (config.scoring.fundamental_weight +
                        config.scoring.technical_weight +
                        config.scoring.news_weight +
                        config.scoring.market_weight +
                        config.scoring.ai_prediction_weight)
        self.assertAlmostEqual(total_weight, 1.0, places=6,
                               msg="评分权重总和应为1.0")


class TestStockPoolFilter(unittest.TestCase):
    """测试股票池过滤器"""

    def setUp(self):
        self.filter = StockPoolFilter()

    def test_filters_low_roe(self):
        """测试过滤低ROE股票"""
        stocks = [
            {'code': '001', 'north_money': 5, 'fund_holdings': 10,
             'roe': 5, 'pe': 15, 'dividend_yield': 2.0, 'market_cap': 100},
            {'code': '002', 'north_money': 5, 'fund_holdings': 10,
             'roe': 15, 'pe': 15, 'dividend_yield': 2.0, 'market_cap': 100},
        ]
        result = self.filter.filter_institutional_stocks(stocks)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['code'], '002')

    def test_filters_high_pe(self):
        """测试过滤高PE股票"""
        stocks = [
            {'code': '001', 'north_money': 5, 'fund_holdings': 10,
             'roe': 15, 'pe': 50, 'dividend_yield': 2.0, 'market_cap': 100},
            {'code': '002', 'north_money': 5, 'fund_holdings': 10,
             'roe': 15, 'pe': 20, 'dividend_yield': 2.0, 'market_cap': 100},
        ]
        result = self.filter.filter_institutional_stocks(stocks)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['code'], '002')

    def test_handles_bad_data(self):
        """测试异常数据处理"""
        stocks = [
            {'code': '001', 'north_money': None, 'fund_holdings': 10,
             'roe': 15, 'pe': 15, 'dividend_yield': 2.0, 'market_cap': 100},
        ]
        # 不应抛出异常
        result = self.filter.filter_institutional_stocks(stocks)
        self.assertEqual(len(result), 0)


class TestSimulatedSource(unittest.TestCase):
    """测试模拟数据源"""

    def setUp(self):
        self.source = SimulatedSource(seed=42)

    def test_stock_list_not_empty(self):
        """测试股票列表非空"""
        stocks = self.source.get_stock_list()
        self.assertGreater(len(stocks), 0)

    def test_daily_data_deterministic(self):
        """测试日K数据确定性"""
        start = datetime(2024, 1, 1)
        end = datetime(2024, 6, 30)

        df1 = self.source.get_daily_data('600519', start, end)
        df2 = self.source.get_daily_data('600519', start, end)

        self.assertFalse(df1.empty)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_codes_different_data(self):
        """测试不同代码产生不同数据"""
        start = datetime(2024, 1, 1)
        end = datetime(2024, 6, 30)

        df1 = self.source.get_daily_data('600519', start, end)
        df2 = self.source.get_daily_data('000858', start, end)

        self.assertFalse(df1.empty)
        self.assertFalse(df2.empty)
        # 价格不应完全相同
        self.assertFalse(np.allclose(df1['close'].values, df2['close'].values))


class TestBacktestEngine(unittest.TestCase):
    """测试回测引擎"""

    def setUp(self):
        self.config = Config()
        self.bt_config = BacktestConfig(
            initial_capital=100000,
            stop_loss_pct=0.05,
            take_profit_pct=0.20,
            max_hold_days=30,
            rebalance_interval=10,
            position_size=0.2
        )
        self.engine = BacktestEngine(self.config, self.bt_config)

        # 生成测试价格数据
        self.price_data = {}
        dates = pd.date_range('2024-01-01', '2024-06-30', freq='B')

        for i, code in enumerate(['001', '002', '003']):
            rng = np.random.default_rng(i + 100)
            prices = 100 * np.cumprod(1 + rng.normal(0.001, 0.02, len(dates)))
            self.price_data[code] = pd.DataFrame({
                'close': prices,
                'volume': rng.integers(100000, 500000, len(dates)).astype(float),
            }, index=dates)

        self.scores = {'001': 80.0, '002': 70.0, '003': 60.0}

    def test_backtest_runs(self):
        """测试回测能正常运行"""
        result = self.engine.run(self.price_data, self.scores, top_k=2)
        self.assertIsNotNone(result)
        self.assertGreater(result.initial_capital, 0)

    def test_backtest_equity_curve(self):
        """测试权益曲线非空"""
        self.engine.run(self.price_data, self.scores, top_k=2)
        self.assertGreater(len(self.engine.equity_curve), 0)

    def test_backtest_metrics_range(self):
        """测试绩效指标在合理范围"""
        result = self.engine.run(self.price_data, self.scores, top_k=2)

        # 最大回撤应在0-1之间
        self.assertGreaterEqual(result.max_drawdown, 0)
        self.assertLessEqual(result.max_drawdown, 1.0)

        # 胜率应在0-1之间
        self.assertGreaterEqual(result.win_rate, 0)
        self.assertLessEqual(result.win_rate, 1.0)

    def test_empty_scores(self):
        """测试空评分处理"""
        result = self.engine.run(self.price_data, {}, top_k=2)
        # 不应崩溃，返回空结果
        self.assertEqual(result.total_trades, 0)


class TestAlphaZoo(unittest.TestCase):
    """测试Alpha因子库"""

    def setUp(self):
        self.zoo = AlphaZoo()

    def test_factor_count(self):
        """测试因子数量"""
        count = self.zoo.get_factor_count()
        self.assertGreater(count, 30, "因子库应包含至少30个因子")

    def test_factor_categories(self):
        """测试因子分类"""
        fundamental = self.zoo.get_factor_names('fundamental')
        self.assertGreater(len(fundamental), 0)
        self.assertIn('roe', fundamental)

    def test_unknown_category(self):
        """测试未知分类返回空列表"""
        result = self.zoo.get_factor_names('nonexistent')
        self.assertEqual(result, [])


class TestConfig(unittest.TestCase):
    """测试配置模块"""

    def test_default_config(self):
        """测试默认配置"""
        config = Config()
        self.assertGreater(config.scoring.fundamental_weight, 0)
        self.assertGreater(config.portfolio.max_position_pct, 0)

    def test_weights_sum(self):
        """测试权重总和"""
        config = Config()
        total = (config.scoring.fundamental_weight +
                 config.scoring.technical_weight +
                 config.scoring.news_weight +
                 config.scoring.market_weight +
                 config.scoring.ai_prediction_weight)
        self.assertAlmostEqual(total, 1.0, places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
