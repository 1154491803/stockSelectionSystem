"""
量化魔方模块单元测试
====================

测试对标幻方AI量化方法论的量化魔方引擎。

运行方式:
    python -m unittest tests.test_quant_cube -v
"""

import sys
import os
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.core.quant_cube import (
    FactorCube, FactorSpec, FACTOR_SPECS, STRATEGY_FACTOR_WEIGHTS,
    DIMENSION_KEYS, compute_percentile_table, rank_ic, summarize_ic,
    RiskBudgetManager, QuantCubeEngine, CubeAnalysis, _safe_float
)


def make_synthetic_prices(seed: int, n_days: int = 80,
                          start_price: float = 20.0,
                          trend: float = 0.0) -> pd.DataFrame:
    """生成确定性合成行情（固定种子）"""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range('2024-01-02', periods=n_days)
    returns = rng.normal(trend, 0.02, n_days)
    prices = start_price * np.cumprod(1 + returns)
    volume = rng.randint(500000, 2000000, n_days).astype(float)
    return pd.DataFrame({
        'open': prices * 0.995,
        'high': prices * 1.01,
        'low': prices * 0.99,
        'close': prices,
        'volume': volume,
    }, index=dates)


def make_synthetic_stocks() -> list:
    """生成6只合成股票（含财务字段）"""
    return [
        {'code': '600001', 'name': '测试A', 'industry': '半导体',
         'roe': 25, 'pe': 20, 'pb': 3, 'dividend_yield': 1.0,
         'revenue_growth_yoy': 30, 'profit_growth_yoy': 35,
         'north_inflow_20d': 50.0, 'margin_change_5d': 10.0,
         'insider_net_buy': 2.0, 'sell_plan': False, 'fund_holdings': 10},
        {'code': '600002', 'name': '测试B', 'industry': '银行',
         'roe': 12, 'pe': 6, 'pb': 0.7, 'dividend_yield': 5.0,
         'revenue_growth_yoy': 5, 'profit_growth_yoy': 4,
         'north_inflow_20d': 80.0, 'margin_change_5d': 5.0,
         'insider_net_buy': None, 'sell_plan': False, 'fund_holdings': 20},
        {'code': '600003', 'name': '测试C', 'industry': '房地产',
         'roe': 5, 'pe': 15, 'pb': 1.2, 'dividend_yield': 0.5,
         'revenue_growth_yoy': -10, 'profit_growth_yoy': -15,
         'north_inflow_20d': -30.0, 'margin_change_5d': -8.0,
         'insider_net_buy': -3.0, 'sell_plan': True, 'fund_holdings': 3},
        {'code': '600004', 'name': '测试D', 'industry': '食品饮料',
         'roe': 20, 'pe': 30, 'pb': 6, 'dividend_yield': 2.0,
         'revenue_growth_yoy': 15, 'profit_growth_yoy': 18,
         'north_inflow_20d': 20.0, 'margin_change_5d': 3.0,
         'insider_net_buy': 0.5, 'sell_plan': False, 'fund_holdings': 8},
        {'code': '600005', 'name': '测试E', 'industry': '计算机',
         'roe': 15, 'pe': -5, 'pb': 4, 'dividend_yield': 0.0,
         'revenue_growth_yoy': 25, 'profit_growth_yoy': -20,
         'north_inflow_20d': 10.0, 'margin_change_5d': 1.0,
         'insider_net_buy': None, 'sell_plan': False, 'fund_holdings': 6},
        {'code': '600006', 'name': '测试F', 'industry': '电力设备',
         'roe': 18, 'pe': 25, 'pb': 4.5, 'dividend_yield': 1.5,
         'revenue_growth_yoy': 20, 'profit_growth_yoy': 22,
         'north_inflow_20d': 35.0, 'margin_change_5d': 7.0,
         'insider_net_buy': 1.0, 'sell_plan': False, 'fund_holdings': 9},
    ]


class TestFactorCube(unittest.TestCase):
    """测试因子库提取"""

    def setUp(self):
        self.cube = FactorCube()
        self.stock = make_synthetic_stocks()[0]
        self.df = make_synthetic_prices(seed=42)

    def test_all_factors_extracted(self):
        """测试17个因子全部提取"""
        matrices = self.cube.build_factor_matrices(self.stock, self.df)
        for spec in FACTOR_SPECS:
            self.assertIn(spec.name, matrices,
                          f"因子 {spec.name} 缺失")

    def test_momentum_factor(self):
        """测试20日动量计算正确"""
        matrices = self.cube.build_factor_matrices(self.stock, self.df)
        mom = matrices['mom_20d']
        close = self.df['close']
        # 手动验证最后一个有效值
        t = mom.dropna().index[-1]
        expected = float(close.loc[t] / close.shift(20).loc[t] - 1)
        self.assertAlmostEqual(float(mom.loc[t]), expected, places=10)

    def test_negative_pe_gives_nan_ep(self):
        """测试亏损股（PE<0）EP因子为NaN（中性处理）"""
        loss_stock = dict(self.stock)
        loss_stock['pe'] = -5
        matrices = self.cube.build_factor_matrices(loss_stock, self.df)
        self.assertTrue(np.isnan(matrices['ep']))

    def test_positive_pe_gives_ep(self):
        """测试正常股EP=1/PE"""
        matrices = self.cube.build_factor_matrices(self.stock, self.df)
        self.assertAlmostEqual(matrices['ep'], 1.0 / 20.0)

    def test_policy_factor_from_industry(self):
        """测试政策因子对接中国国情模块"""
        matrices = self.cube.build_factor_matrices(self.stock, self.df)
        # 半导体政策支持度95
        self.assertEqual(matrices['policy_support'], 95.0)

    def test_unknown_industry_policy_nan(self):
        """测试未知行业政策因子为NaN"""
        stock = dict(self.stock)
        stock['industry'] = '未知行业XYZ'
        matrices = self.cube.build_factor_matrices(stock, self.df)
        self.assertTrue(np.isnan(matrices['policy_support']))

    def test_sell_plan_discrete(self):
        """测试减持计划0/1离散值"""
        matrices = self.cube.build_factor_matrices(self.stock, self.df)
        self.assertEqual(matrices['sell_plan'], 0.0)
        stock2 = dict(self.stock)
        stock2['sell_plan'] = True
        matrices2 = self.cube.build_factor_matrices(stock2, self.df)
        self.assertEqual(matrices2['sell_plan'], 1.0)

    def test_empty_dataframe_no_crash(self):
        """测试空行情不崩溃"""
        matrices = self.cube.build_factor_matrices(
            self.stock, pd.DataFrame())
        self.assertIn('mom_20d', matrices)


class TestPercentileTable(unittest.TestCase):
    """测试截面百分位计算"""

    def setUp(self):
        self.cube = FactorCube()
        self.stocks = make_synthetic_stocks()
        self.prices = {s['code']: make_synthetic_prices(seed=i + 1)
                       for i, s in enumerate(self.stocks)}
        self.matrices = {
            s['code']: self.cube.build_factor_matrices(s, self.prices[s['code']])
            for s in self.stocks}
        self.codes = [s['code'] for s in self.stocks]

    def test_percentiles_in_range(self):
        """测试百分位都在0-100"""
        table = compute_percentile_table(self.matrices, self.codes)
        for code in self.codes:
            for name, pct in table[code].items():
                self.assertGreaterEqual(pct, 0.0, f"{code}.{name}")
                self.assertLessEqual(pct, 100.0, f"{code}.{name}")

    def test_direction_adjustment(self):
        """测试反向因子方向调整（PE越低EP百分位越高）"""
        table = compute_percentile_table(self.matrices, self.codes)
        # 600002 (PE=6, EP最高) 的ep百分位应最高
        ep_scores = {c: table[c]['ep'] for c in self.codes}
        self.assertEqual(max(ep_scores, key=ep_scores.get), '600002')

    def test_missing_value_neutral_50(self):
        """测试缺失值中性化为50"""
        # 600005 insider_net_buy=None
        table = compute_percentile_table(self.matrices, self.codes)
        self.assertEqual(table['600005']['insider_net_buy'], 50.0)

    def test_high_roe_high_percentile(self):
        """测试高ROE股票roe百分位更高"""
        table = compute_percentile_table(self.matrices, self.codes)
        # 600001 ROE=25最高
        self.assertGreater(table['600001']['roe'], table['600003']['roe'])


class TestICEvaluation(unittest.TestCase):
    """测试IC评估"""

    def test_perfect_positive_ic(self):
        """测试完美正相关因子IC≈1"""
        factors = {'a': 1.0, 'b': 2.0, 'c': 3.0, 'd': 4.0, 'e': 5.0}
        returns = {'a': 0.01, 'b': 0.02, 'c': 0.03, 'd': 0.04, 'e': 0.05}
        ic = rank_ic(factors, returns)
        self.assertAlmostEqual(ic, 1.0, places=6)

    def test_perfect_negative_ic(self):
        """测试完美负相关因子IC≈-1"""
        factors = {'a': 5.0, 'b': 4.0, 'c': 3.0, 'd': 2.0, 'e': 1.0}
        returns = {'a': 0.01, 'b': 0.02, 'c': 0.03, 'd': 0.04, 'e': 0.05}
        ic = rank_ic(factors, returns)
        self.assertAlmostEqual(ic, -1.0, places=6)

    def test_insufficient_samples_nan(self):
        """测试样本不足返回NaN"""
        factors = {'a': 1.0, 'b': 2.0}
        returns = {'a': 0.01, 'b': 0.02}
        ic = rank_ic(factors, returns)
        self.assertTrue(np.isnan(ic))

    def test_summarize_icir(self):
        """测试IC汇总（ICIR/连续负IC）"""
        summary = summarize_ic([0.1, 0.2, 0.15, -0.1, -0.05, -0.2])
        self.assertGreater(summary['ic_mean'], 0)
        self.assertEqual(summary['consec_neg'], 3)
        self.assertEqual(summary['n_samples'], 6)

    def test_summarize_all_nan(self):
        """测试全NaN序列"""
        summary = summarize_ic([np.nan, np.nan])
        self.assertEqual(summary['ic_mean'], 0.0)
        self.assertEqual(summary['n_samples'], 0)

    def test_consecutive_positive_no_breaker_count(self):
        """测试末端正IC时连续负计数为0"""
        summary = summarize_ic([-0.1, 0.2, 0.3])
        self.assertEqual(summary['consec_neg'], 0)


class TestStrategyFactory(unittest.TestCase):
    """测试策略工厂"""

    def test_strategy_weights_sum_to_one(self):
        """测试每个策略的因子权重和为1"""
        for name, weights in STRATEGY_FACTOR_WEIGHTS.items():
            total = sum(weights.values())
            self.assertAlmostEqual(total, 1.0, places=6,
                                   msg=f"策略 {name} 权重和≠1")

    def test_strategy_factors_exist(self):
        """测试策略引用的因子都在因子库中"""
        spec_names = {s.name for s in FACTOR_SPECS}
        for name, weights in STRATEGY_FACTOR_WEIGHTS.items():
            for fname in weights:
                self.assertIn(fname, spec_names,
                              f"策略 {name} 引用未知因子 {fname}")

    def test_six_strategies(self):
        """测试6个子策略（动量/反转/价值/质量/成长/聪明钱）"""
        self.assertEqual(len(STRATEGY_FACTOR_WEIGHTS), 6)


class TestRiskBudget(unittest.TestCase):
    """测试CVaR风险预算"""

    def setUp(self):
        self.config = Config()
        self.manager = RiskBudgetManager(self.config)

    def test_budget_in_bounds(self):
        """测试预算在[min, max]范围内"""
        df = make_synthetic_prices(seed=1)
        result = self.manager.compute('600001', df)
        self.assertGreaterEqual(result['risk_budget'],
                                self.config.quant_cube.risk_min_budget)
        self.assertLessEqual(result['risk_budget'],
                             self.config.quant_cube.risk_max_budget)

    def test_high_vol_lower_budget(self):
        """测试高波动股票预算更低"""
        low_vol = make_synthetic_prices(seed=2, trend=0.0005)
        # 高波动：放大收益波动
        rng = np.random.RandomState(99)
        dates = pd.bdate_range('2024-01-02', periods=80)
        high_ret = rng.normal(0, 0.05, 80)  # 5%日波动
        high_prices = 20 * np.cumprod(1 + high_ret)
        high_vol = pd.DataFrame({'close': high_prices}, index=dates)

        r_low = self.manager.compute('low', low_vol)
        r_high = self.manager.compute('high', high_vol)
        self.assertGreater(r_low['ann_vol'], 0)
        self.assertLessEqual(r_high['risk_budget'], r_low['risk_budget'])

    def test_cvar_negative(self):
        """测试CVaR为负值（亏损度量）"""
        df = make_synthetic_prices(seed=3)
        result = self.manager.compute('600001', df)
        self.assertLess(result['cvar_95'], 0)

    def test_insufficient_data_base_budget(self):
        """测试数据不足返回基础预算"""
        result = self.manager.compute('600001', pd.DataFrame())
        self.assertEqual(result['risk_budget'],
                         self.config.quant_cube.risk_base_budget)


class TestQuantCubeEngine(unittest.TestCase):
    """测试魔方引擎端到端"""

    def setUp(self):
        self.config = Config()
        self.engine = QuantCubeEngine(self.config)
        self.stocks = make_synthetic_stocks()
        self.prices = {s['code']: make_synthetic_prices(seed=i + 10)
                       for i, s in enumerate(self.stocks)}

    def test_analyze_returns_structure(self):
        """测试分析结果结构完整"""
        analysis = self.engine.analyze(self.stocks, self.prices)
        self.assertIsNotNone(analysis)
        self.assertIsInstance(analysis, CubeAnalysis)
        self.assertEqual(analysis.n_stocks, 6)
        self.assertEqual(len(analysis.scores), 6)

        # 每只股票结果字段完整
        for code, result in analysis.scores.items():
            self.assertEqual(len(result.dimension_scores), 4)
            self.assertEqual(len(result.strategy_scores), 6)
            self.assertGreaterEqual(result.ensemble_score, 0.0)
            self.assertLessEqual(result.ensemble_score, 100.0)

    def test_dimension_scores_in_range(self):
        """测试维度分都在0-100"""
        analysis = self.engine.analyze(self.stocks, self.prices)
        for result in analysis.scores.values():
            for dim, score in result.dimension_scores.items():
                self.assertIn(dim, DIMENSION_KEYS)
                self.assertGreaterEqual(score, 0.0)
                self.assertLessEqual(score, 100.0)

    def test_strategy_weights_normalized(self):
        """测试策略权重归一（和为1）"""
        analysis = self.engine.analyze(self.stocks, self.prices)
        total = sum(analysis.strategy_weights.values())
        self.assertAlmostEqual(total, 1.0, places=6)

    def test_cube_rank_assigned(self):
        """测试魔方排名唯一且连续"""
        analysis = self.engine.analyze(self.stocks, self.prices)
        ranks = sorted(r.cube_rank for r in analysis.scores.values())
        self.assertEqual(ranks, list(range(1, 7)))

    def test_deterministic(self):
        """测试确定性：相同输入相同输出"""
        a1 = self.engine.analyze(self.stocks, self.prices)
        a2 = self.engine.analyze(self.stocks, self.prices)
        for code in a1.scores:
            self.assertAlmostEqual(
                a1.scores[code].ensemble_score,
                a2.scores[code].ensemble_score, places=10)
            self.assertEqual(a1.scores[code].cube_rank,
                             a2.scores[code].cube_rank)
        self.assertEqual(a1.strategy_weights, a2.strategy_weights)

    def test_disabled_returns_none(self):
        """测试配置禁用时返回None"""
        config = Config()
        config.quant_cube.enable = False
        engine = QuantCubeEngine(config)
        result = engine.analyze(self.stocks, self.prices)
        self.assertIsNone(result)

    def test_insufficient_stocks_returns_none(self):
        """测试股票不足3只时返回None"""
        few = self.stocks[:2]
        few_prices = {s['code']: self.prices[s['code']] for s in few}
        result = self.engine.analyze(few, few_prices)
        self.assertIsNone(result)

    def test_breaker_logic(self):
        """测试熔断逻辑：连续负IC策略权重归零"""
        # 构造人工strategy_ic模拟熔断
        strategy_ic = {
            '动量策略': {'ic_mean': 0.1, 'ic_ir': 0.5, 'consec_neg': 0, 'n_samples': 5},
            '反转策略': {'ic_mean': -0.1, 'ic_ir': -0.3, 'consec_neg': 5, 'n_samples': 5},
            '价值策略': {'ic_mean': 0.05, 'ic_ir': 0.2, 'consec_neg': 1, 'n_samples': 5},
            '质量策略': {'ic_mean': 0.08, 'ic_ir': 0.3, 'consec_neg': 0, 'n_samples': 5},
            '成长策略': {'ic_mean': 0.06, 'ic_ir': 0.25, 'consec_neg': 0, 'n_samples': 5},
            '聪明钱策略': {'ic_mean': 0.04, 'ic_ir': 0.15, 'consec_neg': 0, 'n_samples': 5},
        }
        weights, breakers = self.engine._compute_strategy_weights(strategy_ic)
        self.assertIn('反转策略', breakers)
        self.assertEqual(weights['反转策略'], 0.0)
        # 非熔断策略权重为正
        self.assertGreater(weights['动量策略'], 0)

    def test_all_breakers_fallback_equal_weight(self):
        """测试全部熔断时等权回退"""
        strategy_ic = {
            name: {'ic_mean': -0.1, 'ic_ir': -0.2, 'consec_neg': 5, 'n_samples': 5}
            for name in STRATEGY_FACTOR_WEIGHTS}
        weights, breakers = self.engine._compute_strategy_weights(strategy_ic)
        self.assertEqual(len(breakers), 6)
        # 等权回退：所有权重和仍为1
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)

    def test_concentration_cap_applied(self):
        """测试集中度上限：单策略ICIR独大时权重被封顶"""
        # 价值策略ICIR极高，其余为0 → 无上限时100%，有上限时≤50%
        strategy_ic = {
            '动量策略': {'ic_mean': 0.0, 'ic_ir': 0.0, 'consec_neg': 0, 'n_samples': 5},
            '反转策略': {'ic_mean': 0.0, 'ic_ir': 0.0, 'consec_neg': 0, 'n_samples': 5},
            '价值策略': {'ic_mean': 0.5, 'ic_ir': 5.0, 'consec_neg': 0, 'n_samples': 5},
            '质量策略': {'ic_mean': 0.0, 'ic_ir': 0.0, 'consec_neg': 0, 'n_samples': 5},
            '成长策略': {'ic_mean': 0.0, 'ic_ir': 0.0, 'consec_neg': 0, 'n_samples': 5},
            '聪明钱策略': {'ic_mean': 0.0, 'ic_ir': 0.0, 'consec_neg': 0, 'n_samples': 5},
        }
        weights, breakers = self.engine._compute_strategy_weights(strategy_ic)
        self.assertEqual(len(breakers), 0)
        # 价值策略被封顶在max_strategy_weight
        cap = self.config.quant_cube.max_strategy_weight
        self.assertLessEqual(weights['价值策略'], cap + 1e-9)
        # 权重和仍为1
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)

    def test_cap_redistributes_to_others(self):
        """测试封顶后的超额权重再分配给其他正常策略"""
        strategy_ic = {
            '动量策略': {'ic_mean': 0.1, 'ic_ir': 0.4, 'consec_neg': 0, 'n_samples': 5},
            '反转策略': {'ic_mean': 0.05, 'ic_ir': 0.2, 'consec_neg': 0, 'n_samples': 5},
            '价值策略': {'ic_mean': 0.5, 'ic_ir': 3.0, 'consec_neg': 0, 'n_samples': 5},
            '质量策略': {'ic_mean': 0.08, 'ic_ir': 0.3, 'consec_neg': 0, 'n_samples': 5},
            '成长策略': {'ic_mean': 0.06, 'ic_ir': 0.25, 'consec_neg': 0, 'n_samples': 5},
            '聪明钱策略': {'ic_mean': 0.04, 'ic_ir': 0.15, 'consec_neg': 0, 'n_samples': 5},
        }
        weights, _ = self.engine._compute_strategy_weights(strategy_ic)
        cap = self.config.quant_cube.max_strategy_weight
        # 所有策略权重≤上限
        for w in weights.values():
            self.assertLessEqual(w, cap + 1e-9)
        # 价值策略虽ICIR最高但仍被封顶
        self.assertLessEqual(weights['价值策略'], cap + 1e-9)
        # 权重和为1
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)

    def test_distribute_capped_sums_to_one(self):
        """测试_distribute_capped工具方法：权重和恒为1"""
        raw = {'a': 10.0, 'b': 1.0, 'c': 1.0}
        weights = QuantCubeEngine._distribute_capped(raw, ['a', 'b', 'c'], 0.5)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertLessEqual(weights['a'], 0.5 + 1e-9)

    def test_distribute_capped_excludes_tripped(self):
        """测试_distribute_capped：非flexible策略权重为0"""
        raw = {'a': 1.0, 'b': 1.0, 'tripped': 1.0}
        weights = QuantCubeEngine._distribute_capped(raw, ['a', 'b'], 0.5)
        self.assertEqual(weights['tripped'], 0.0)
        self.assertAlmostEqual(weights['a'] + weights['b'], 1.0, places=6)

    def test_distribute_capped_all_zero_raw(self):
        """测试_distribute_capped：原始权重全0时等分"""
        raw = {'a': 0.0, 'b': 0.0, 'c': 0.0}
        weights = QuantCubeEngine._distribute_capped(raw, ['a', 'b', 'c'], 0.5)
        for w in weights.values():
            self.assertAlmostEqual(w, 1.0 / 3.0, places=6)

    def test_max_strategy_weight_config(self):
        """测试集中度上限配置默认值"""
        self.assertEqual(self.config.quant_cube.max_strategy_weight, 0.50)


class TestScoreFusion(unittest.TestCase):
    """测试评分融合"""

    def test_fusion_formula(self):
        """测试融合公式 final=(1-α)×base+α×cube"""
        fused = QuantCubeEngine.fuse_scores(60.0, 80.0, 0.3)
        expected = 0.7 * 60.0 + 0.3 * 80.0  # = 66.0
        self.assertAlmostEqual(fused, expected)

    def test_alpha_zero_keeps_base(self):
        """测试α=0时保持基础分"""
        fused = QuantCubeEngine.fuse_scores(60.0, 80.0, 0.0)
        self.assertAlmostEqual(fused, 60.0)

    def test_alpha_one_keeps_cube(self):
        """测试α=1时保持魔方分"""
        fused = QuantCubeEngine.fuse_scores(60.0, 80.0, 1.0)
        self.assertAlmostEqual(fused, 80.0)

    def test_fusion_bounded(self):
        """测试融合结果在0-100"""
        fused = QuantCubeEngine.fuse_scores(150.0, -20.0, 0.5)
        self.assertGreaterEqual(fused, 0.0)
        self.assertLessEqual(fused, 100.0)


class TestQuantCubeConfig(unittest.TestCase):
    """测试量化魔方配置"""

    def test_dimension_weights_sum_to_one(self):
        """测试维度权重和为1"""
        config = Config()
        qc = config.quant_cube
        total = (qc.weight_price_volume + qc.weight_fundamental
                 + qc.weight_alternative + qc.weight_smart_money)
        self.assertAlmostEqual(total, 1.0)

    def test_highflyer_benchmark_weights(self):
        """测试对标幻方因子构成（价量40/基本面30/另类20）"""
        config = Config()
        qc = config.quant_cube
        self.assertEqual(qc.weight_price_volume, 0.40)
        self.assertEqual(qc.weight_fundamental, 0.30)
        self.assertEqual(qc.weight_alternative, 0.20)

    def test_defaults(self):
        """测试默认配置"""
        config = Config()
        qc = config.quant_cube
        self.assertTrue(qc.enable)
        self.assertEqual(qc.fusion_alpha, 0.30)
        self.assertEqual(qc.ic_horizon_days, 20)
        self.assertEqual(qc.breaker_consecutive_loss, 3)

    def test_config_version(self):
        """测试版本号升级"""
        config = Config()
        self.assertEqual(config.version, '2.3.0')


class TestSafeFloat(unittest.TestCase):
    """测试安全浮点转换工具"""

    def test_none_to_default(self):
        self.assertEqual(_safe_float(None, 50.0), 50.0)

    def test_string_number(self):
        self.assertAlmostEqual(_safe_float('3.14', 0.0), 3.14)

    def test_invalid_string(self):
        self.assertEqual(_safe_float('abc', -1.0), -1.0)

    def test_nan_to_default(self):
        self.assertEqual(_safe_float(float('nan'), 7.0), 7.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
