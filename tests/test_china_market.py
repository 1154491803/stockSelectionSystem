"""
中国国情模块单元测试
====================

测试A股市场定制算法的正确性。

运行方式:
    python -m unittest tests.test_china_market -v
"""

import sys
import os
import unittest
from datetime import date, datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.core.china_rules import (
    detect_board, BoardType, get_price_limit_pct, calculate_limit_prices,
    is_limit_up, is_limit_down, can_buy_on_limit_up, can_sell_on_limit_down,
    check_t1_constraint, ChinaTradingRules
)
from src.core.china_analyzer import (
    ChinaCalendarAnalyzer, ChinaSignalAnalyzer, ChinaRiskAnalyzer,
    ChinaMarketAdjuster, POLICY_SECTOR_SUPPORT, ChinaSignal
)


class TestBoardDetection(unittest.TestCase):
    """测试板块识别"""

    def test_sh_main_board(self):
        """测试上交所主板识别"""
        self.assertEqual(detect_board('600519'), BoardType.SH_MAIN)
        self.assertEqual(detect_board('601398'), BoardType.SH_MAIN)
        self.assertEqual(detect_board('603288'), BoardType.SH_MAIN)

    def test_sz_main_board(self):
        """测试深交所主板识别"""
        self.assertEqual(detect_board('000651'), BoardType.SZ_MAIN)
        self.assertEqual(detect_board('000858'), BoardType.SZ_MAIN)
        self.assertEqual(detect_board('002415'), BoardType.SZ_MAIN)  # 原中小板

    def test_chinext_board(self):
        """测试创业板识别"""
        self.assertEqual(detect_board('300750'), BoardType.CHINEXT)
        self.assertEqual(detect_board('301236'), BoardType.CHINEXT)

    def test_star_board(self):
        """测试科创板识别"""
        self.assertEqual(detect_board('688981'), BoardType.STAR)

    def test_bse_board(self):
        """测试北交所识别"""
        self.assertEqual(detect_board('832000'), BoardType.BSE)
        self.assertEqual(detect_board('920001'), BoardType.BSE)


class TestPriceLimits(unittest.TestCase):
    """测试涨跌停规则"""

    def test_main_board_limit_10_pct(self):
        """测试主板涨跌停±10%"""
        self.assertAlmostEqual(get_price_limit_pct('600519'), 0.10)
        self.assertAlmostEqual(get_price_limit_pct('000651'), 0.10)

    def test_chinext_limit_20_pct(self):
        """测试创业板涨跌停±20%"""
        self.assertAlmostEqual(get_price_limit_pct('300750'), 0.20)

    def test_star_limit_20_pct(self):
        """测试科创板涨跌停±20%"""
        self.assertAlmostEqual(get_price_limit_pct('688981'), 0.20)

    def test_bse_limit_30_pct(self):
        """测试北交所涨跌停±30%"""
        self.assertAlmostEqual(get_price_limit_pct('832000'), 0.30)

    def test_st_main_limit_5_pct(self):
        """测试主板ST股±5%"""
        self.assertAlmostEqual(get_price_limit_pct('600519', is_st=True), 0.05)

    def test_st_chinext_limit_20_pct(self):
        """测试创业板ST股仍±20%"""
        self.assertAlmostEqual(get_price_limit_pct('300750', is_st=True), 0.20)

    def test_limit_price_calculation(self):
        """测试涨跌停价格计算（四舍五入到分）"""
        # 主板：前收10.00 → 涨停11.00，跌停9.00
        limit_up, limit_down = calculate_limit_prices(10.00, '600519')
        self.assertAlmostEqual(limit_up, 11.00)
        self.assertAlmostEqual(limit_down, 9.00)

        # 创业板：前收10.00 → 涨停12.00，跌停8.00
        limit_up, limit_down = calculate_limit_prices(10.00, '300750')
        self.assertAlmostEqual(limit_up, 12.00)
        self.assertAlmostEqual(limit_down, 8.00)

    def test_limit_price_rounding(self):
        """测试涨跌停价格四舍五入"""
        # 前收 10.03 → 涨停 10.03*1.1 = 11.033 → 四舍五入 11.03
        limit_up, _ = calculate_limit_prices(10.03, '600519')
        self.assertAlmostEqual(limit_up, 11.03)

    def test_is_limit_up(self):
        """测试涨停判断"""
        self.assertTrue(is_limit_up(11.00, 10.00, '600519'))
        self.assertFalse(is_limit_up(10.50, 10.00, '600519'))

    def test_is_limit_down(self):
        """测试跌停判断"""
        self.assertTrue(is_limit_down(9.00, 10.00, '600519'))
        self.assertFalse(is_limit_down(9.50, 10.00, '600519'))

    def test_cannot_buy_at_limit_up(self):
        """测试涨停无法买入"""
        self.assertFalse(can_buy_on_limit_up(11.00, 10.00, '600519'))
        self.assertTrue(can_buy_on_limit_up(10.50, 10.00, '600519'))

    def test_cannot_sell_at_limit_down(self):
        """测试跌停无法卖出"""
        self.assertFalse(can_sell_on_limit_down(9.00, 10.00, '600519'))
        self.assertTrue(can_sell_on_limit_down(9.50, 10.00, '600519'))


class TestT1Constraint(unittest.TestCase):
    """测试T+1交易约束"""

    def test_same_day_sell_violates(self):
        """测试当日买卖违反T+1"""
        d = datetime(2024, 6, 3)
        self.assertFalse(check_t1_constraint(d, d))

    def test_next_day_sell_ok(self):
        """测试次日卖出合规"""
        buy = datetime(2024, 6, 3)
        sell = datetime(2024, 6, 4)
        self.assertTrue(check_t1_constraint(buy, sell))

    def test_none_dates_pass(self):
        """测试空日期默认通过"""
        self.assertTrue(check_t1_constraint(None, None))


class TestPolicyFactor(unittest.TestCase):
    """测试产业政策因子"""

    def test_policy_sectors_covered(self):
        """测试主要行业都有政策映射"""
        key_industries = ['半导体', '计算机', '电力设备', '银行', '食品饮料',
                          '医药生物', '房地产', '煤炭']
        for industry in key_industries:
            self.assertIn(industry, POLICY_SECTOR_SUPPORT,
                          f"行业 {industry} 缺少政策映射")

    def test_policy_score_range(self):
        """测试政策评分在合理范围"""
        for industry, info in POLICY_SECTOR_SUPPORT.items():
            self.assertGreaterEqual(info['score'], 0, f"{industry} 评分>=0")
            self.assertLessEqual(info['score'], 100, f"{industry} 评分<=100")

    def test_strategic_industries_high_support(self):
        """测试战略行业获得高政策支持"""
        strategic = ['半导体', '电力设备', '计算机']
        for industry in strategic:
            self.assertGreaterEqual(POLICY_SECTOR_SUPPORT[industry]['score'], 80,
                                    f"{industry} 应获高政策支持")


class TestCalendarAnalyzer(unittest.TestCase):
    """测试日历效应分析器"""

    def setUp(self):
        self.analyzer = ChinaCalendarAnalyzer()

    def test_spring_festival_effect(self):
        """测试春节红包效应（1-2月触发）"""
        effects = self.analyzer.analyze(date(2024, 1, 15))
        effect_names = [e.name for e in effects]
        self.assertIn('春节红包效应', effect_names)

    def test_annual_report_risk(self):
        """测试财报季暴雷风险（1-4月触发）"""
        effects = self.analyzer.analyze(date(2024, 3, 10))
        effect_names = [e.name for e in effects]
        self.assertIn('财报季暴雷风险', effect_names)

    def test_goodwill_risk_january(self):
        """测试1月商誉减值高峰"""
        effects = self.analyzer.analyze(date(2024, 1, 20))
        effect_names = [e.name for e in effects]
        self.assertIn('商誉减值高峰', effect_names)

    def test_policy_window_march(self):
        """测试3月两会政策窗口"""
        effects = self.analyzer.analyze(date(2024, 3, 5))
        effect_names = [e.name for e in effects]
        self.assertIn('政策窗口期', effect_names)

    def test_summer_no_special_effect(self):
        """测试普通日期（7月中旬）无特殊日历效应"""
        effects = self.analyzer.analyze(date(2024, 7, 15))
        # 7月有政治局会议政策窗口，但无春节/财报效应
        effect_names = [e.name for e in effects]
        self.assertNotIn('春节红包效应', effect_names)
        self.assertNotIn('财报季暴雷风险', effect_names)

    def test_policy_events_calendar(self):
        """测试政策事件日历"""
        march_events = self.analyzer.get_policy_events(3)
        self.assertTrue(len(march_events) > 0)
        event_names = [e['event'] for e in march_events]
        self.assertTrue(any('两会' in name for name in event_names))


class TestSignalAnalyzer(unittest.TestCase):
    """测试资金信号分析器"""

    def setUp(self):
        self.analyzer = ChinaSignalAnalyzer()

    def test_north_money_positive(self):
        """测试北向资金净流入为正信号"""
        signal = self.analyzer.analyze_north_money(net_inflow_5d=100.0,
                                                   net_inflow_20d=300.0)
        self.assertIsNotNone(signal)
        self.assertGreater(signal.value, 0)

    def test_north_money_negative(self):
        """测试北向资金净流出为负信号"""
        signal = self.analyzer.analyze_north_money(net_inflow_5d=-100.0,
                                                   net_inflow_20d=-300.0)
        self.assertIsNotNone(signal)
        self.assertLess(signal.value, 0)

    def test_north_money_missing_data(self):
        """测试数据缺失返回None"""
        signal = self.analyzer.analyze_north_money()
        self.assertIsNone(signal)

    def test_insider_sell_plan_negative(self):
        """测试减持计划为利空"""
        signal = self.analyzer.analyze_insider(sell_plan_exists=True)
        self.assertIsNotNone(signal)
        self.assertLess(signal.value, 0)

    def test_insider_buy_positive(self):
        """测试增持为利好"""
        signal = self.analyzer.analyze_insider(net_buy_amount=5.0)
        self.assertIsNotNone(signal)
        self.assertGreater(signal.value, 0)

    def test_combined_signal_weighted(self):
        """测试综合信号加权计算"""
        signals = [
            ChinaSignal(name='a', value=1.0, weight=0.5, description=''),
            ChinaSignal(name='b', value=-1.0, weight=0.5, description=''),
        ]
        combined = self.analyzer.compute_combined_signal(signals)
        self.assertAlmostEqual(combined, 0.0)

    def test_combined_signal_empty(self):
        """测试空信号列表返回0"""
        combined = self.analyzer.compute_combined_signal([])
        self.assertEqual(combined, 0.0)


class TestRiskAnalyzer(unittest.TestCase):
    """测试中国特有风险识别"""

    def setUp(self):
        self.analyzer = ChinaRiskAnalyzer()

    def test_high_goodwill_risk(self):
        """测试高商誉风险识别"""
        flags = self.analyzer.analyze({'goodwill_ratio': 60.0})
        risk_types = [f.risk_type for f in flags]
        self.assertIn('goodwill_impairment', risk_types)
        # 应该是critical级别
        goodwill_flag = [f for f in flags if f.risk_type == 'goodwill_impairment'][0]
        self.assertEqual(goodwill_flag.severity, 'critical')

    def test_moderate_goodwill(self):
        """测试中等商誉风险"""
        flags = self.analyzer.analyze({'goodwill_ratio': 20.0})
        risk_types = [f.risk_type for f in flags]
        self.assertIn('goodwill_impairment', risk_types)

    def test_low_goodwill_no_flag(self):
        """测试低商誉不触发风险"""
        flags = self.analyzer.analyze({'goodwill_ratio': 5.0})
        risk_types = [f.risk_type for f in flags]
        self.assertNotIn('goodwill_impairment', risk_types)

    def test_high_pledge_risk(self):
        """测试高质押风险"""
        flags = self.analyzer.analyze({'pledge_ratio': 80.0})
        risk_types = [f.risk_type for f in flags]
        self.assertIn('share_pledge', risk_types)

    def test_st_risk(self):
        """测试ST风险"""
        flags = self.analyzer.analyze({'is_st': True})
        risk_types = [f.risk_type for f in flags]
        self.assertIn('st_risk', risk_types)

    def test_investigation_risk(self):
        """测试立案调查风险"""
        flags = self.analyzer.analyze({'investigation': True})
        risk_types = [f.risk_type for f in flags]
        self.assertIn('investigation', risk_types)

    def test_risk_penalties_negative(self):
        """测试风险扣分都是负值"""
        flags = self.analyzer.analyze({
            'goodwill_ratio': 60.0,
            'pledge_ratio': 80.0,
            'is_st': True
        })
        for flag in flags:
            self.assertLess(flag.score_penalty, 0,
                            f"{flag.risk_type} 扣分应为负值")

    def test_clean_stock_no_risk(self):
        """测试干净股票无风险标记"""
        flags = self.analyzer.analyze({
            'goodwill_ratio': 2.0,
            'pledge_ratio': 0.0,
            'is_st': False,
            'sell_plan': False
        })
        self.assertEqual(len(flags), 0)


class TestChinaMarketAdjuster(unittest.TestCase):
    """测试综合评分调整器"""

    def setUp(self):
        self.adjuster = ChinaMarketAdjuster()

    def test_adjustment_bounded(self):
        """测试总调整幅度在±10以内"""
        result = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='600519',
            industry='半导体',
            stock_data={'goodwill_ratio': 60.0, 'is_st': True},
            current_date=date(2024, 1, 15)
        )
        self.assertGreaterEqual(result.total_adjustment, -10.0)
        self.assertLessEqual(result.total_adjustment, 10.0)

    def test_adjusted_score_in_range(self):
        """测试调整后评分在0-100范围"""
        # 极端正面情况
        result = self.adjuster.adjust_score(
            base_score=95.0,
            stock_code='600519',
            industry='半导体',
            stock_data={'north_inflow_5d': 500.0},
            current_date=date(2024, 3, 5)
        )
        self.assertLessEqual(result.adjusted_score, 100.0)

        # 极端负面情况
        result = self.adjuster.adjust_score(
            base_score=5.0,
            stock_code='600519',
            industry='房地产',
            stock_data={'goodwill_ratio': 80.0, 'is_st': True,
                        'investigation': True},
            current_date=date(2024, 1, 15)
        )
        self.assertGreaterEqual(result.adjusted_score, 0.0)

    def test_policy_boost_for_strategic_industry(self):
        """测试战略行业获得政策加分"""
        result = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='688981',
            industry='半导体',
            current_date=date(2024, 6, 15)  # 普通日期，无日历效应
        )
        self.assertGreater(result.policy_adjustment, 0,
                           "半导体行业应获政策加分")

    def test_policy_penalty_for_restricted_industry(self):
        """测试受限行业获得政策减分"""
        result = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='600000',
            industry='房地产',
            current_date=date(2024, 6, 15)
        )
        self.assertLess(result.policy_adjustment, 0,
                        "房地产行业应获政策减分")

    def test_goodwill_penalty_applied(self):
        """测试高商誉风险扣分生效"""
        result_with = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='300001',
            industry='计算机',
            stock_data={'goodwill_ratio': 60.0}
        )
        result_without = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='300001',
            industry='计算机',
            stock_data={'goodwill_ratio': 1.0}
        )
        self.assertLess(result_with.adjusted_score, result_without.adjusted_score,
                        "高商誉股票评分应更低")

    def test_st_risk_penalty(self):
        """测试ST股票重罚"""
        result = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='600001',
            stock_data={'is_st': True}
        )
        self.assertLess(result.risk_penalties, -5.0,
                        "ST股票应获重罚")

    def test_deterministic(self):
        """测试调整确定性：相同输入相同输出"""
        kwargs = dict(
            base_score=60.0,
            stock_code='600519',
            industry='食品饮料',
            stock_data={'goodwill_ratio': 5.0, 'north_inflow_5d': 20.0},
            current_date=date(2024, 6, 15)
        )
        r1 = self.adjuster.adjust_score(**kwargs)
        r2 = self.adjuster.adjust_score(**kwargs)
        self.assertEqual(r1.adjusted_score, r2.adjusted_score)
        self.assertEqual(r1.total_adjustment, r2.total_adjustment)

    def test_execution_constraints(self):
        """测试交易执行约束查询"""
        constraints = self.adjuster.get_execution_constraints(
            stock_code='600519',
            current_price=11.00,
            prev_close=10.00
        )
        self.assertFalse(constraints['can_buy'])   # 涨停无法买入
        self.assertTrue(constraints['is_limit_up'])

        constraints = self.adjuster.get_execution_constraints(
            stock_code='600519',
            current_price=9.00,
            prev_close=10.00
        )
        self.assertFalse(constraints['can_sell'])  # 跌停无法卖出
        self.assertTrue(constraints['is_limit_down'])

    def test_notes_generated(self):
        """测试调整说明生成"""
        result = self.adjuster.adjust_score(
            base_score=60.0,
            stock_code='600519',
            industry='半导体',
            stock_data={'goodwill_ratio': 60.0}
        )
        self.assertTrue(len(result.notes) > 0,
                        "应生成调整说明")


class TestChinaTradingRules(unittest.TestCase):
    """测试交易规则引擎"""

    def setUp(self):
        self.rules = ChinaTradingRules()

    def test_board_names(self):
        """测试板块中文名"""
        self.assertEqual(self.rules.get_board_name('600519'), '上交所主板')
        self.assertEqual(self.rules.get_board_name('300750'), '创业板')
        self.assertEqual(self.rules.get_board_name('688981'), '科创板')

    def test_risk_levels(self):
        """测试风险等级"""
        self.assertEqual(self.rules.get_risk_level('600519'), 'normal')
        self.assertEqual(self.rules.get_risk_level('300750'), 'medium-high')
        self.assertEqual(self.rules.get_risk_level('832000'), 'high')
        self.assertEqual(self.rules.get_risk_level('600519', is_st=True), 'high')

    def test_limit_desc(self):
        """测试涨跌停描述"""
        desc = self.rules.get_limit_desc('600519')
        self.assertIn('10%', desc)
        desc_st = self.rules.get_limit_desc('600519', is_st=True)
        self.assertIn('5%', desc_st)


class TestBacktestPriceLimitConstraints(unittest.TestCase):
    """测试回测引擎的A股涨跌停执行约束（v2.2集成）"""

    def _make_engine(self, **bt_kwargs):
        from src.core.backtest import BacktestEngine, BacktestConfig
        import pandas as pd

        defaults = dict(
            initial_capital=100000,
            stop_loss_pct=0.04,
            take_profit_pct=0.15,
            rebalance_interval=1,
            position_size=1.0,
        )
        defaults.update(bt_kwargs)
        config = Config()
        engine = BacktestEngine(config, BacktestConfig(**defaults))
        return engine, pd.bdate_range

    def test_limit_up_buy_blocked(self):
        """测试涨停日买入被拦截（止盈后同日回买被拒）"""
        engine, bdate_range = self._make_engine(take_profit_pct=0.08)
        dates = bdate_range('2024-01-02', periods=6)
        # day1买入10.0 → day2涨停11.0(+10%≥8%止盈)卖出 → 同日回买被涨停拦截
        prices = [10.0, 10.0, 11.0, 11.0, 11.0, 11.0]
        df = pd.DataFrame({'close': prices}, index=dates)

        result = engine.run({'600519': df}, {'600519': 80.0}, top_k=1)

        self.assertGreaterEqual(engine.limit_up_buy_blocked, 1,
                                "涨停日买入应被拦截")
        self.assertGreater(result.total_trades, 0)

    def test_limit_down_sell_blocked(self):
        """测试跌停日止损无法执行（持仓延续）"""
        engine, bdate_range = self._make_engine()
        dates = bdate_range('2024-01-02', periods=6)
        # day1买入10.0 → day2跌停9.0(-10%触发止损但卖不出) → day3再跌停8.1
        prices = [10.0, 10.0, 9.0, 8.1, 8.1, 8.1]
        df = pd.DataFrame({'close': prices}, index=dates)

        result = engine.run({'600519': df}, {'600519': 80.0}, top_k=1)

        self.assertGreaterEqual(engine.limit_down_sell_blocked, 1,
                                "跌停日卖出应被拦截")

    def test_normal_day_no_block(self):
        """测试正常波动日不触发约束"""
        engine, bdate_range = self._make_engine()
        dates = bdate_range('2024-01-02', periods=6)
        prices = [10.0, 10.2, 10.4, 10.3, 10.5, 10.6]
        df = pd.DataFrame({'close': prices}, index=dates)

        engine.run({'600519': df}, {'600519': 80.0}, top_k=1)

        self.assertEqual(engine.limit_up_buy_blocked, 0)
        self.assertEqual(engine.limit_down_sell_blocked, 0)

    def test_constraint_disabled_by_config(self):
        """测试配置可关闭涨跌停约束"""
        import pandas as pd
        from src.core.backtest import BacktestEngine, BacktestConfig

        config = Config()
        config.china_market.enable_price_limit = False
        engine = BacktestEngine(config, BacktestConfig(
            initial_capital=100000, rebalance_interval=1, position_size=1.0))

        dates = pd.bdate_range('2024-01-02', periods=4)
        prices = [10.0, 10.0, 11.0, 11.0]
        df = pd.DataFrame({'close': prices}, index=dates)

        engine.run({'600519': df}, {'600519': 80.0}, top_k=1)

        self.assertEqual(engine.limit_up_buy_blocked, 0,
                         "关闭约束后不应拦截")


class TestChinaMarketConfig(unittest.TestCase):
    """测试中国国情配置"""

    def test_default_config(self):
        """测试默认配置"""
        config = Config()
        self.assertTrue(config.china_market.enable_policy_factor)
        self.assertTrue(config.china_market.enable_calendar_effect)
        self.assertTrue(config.china_market.enable_capital_signal)
        self.assertTrue(config.china_market.enable_price_limit)
        self.assertEqual(config.china_market.total_max_adjust, 10.0)

    def test_config_version(self):
        """测试版本号"""
        config = Config()
        self.assertEqual(config.version, '2.3.0')


if __name__ == '__main__':
    unittest.main(verbosity=2)
