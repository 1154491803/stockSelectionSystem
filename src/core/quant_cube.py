"""
量化魔方引擎（Quant Cube Engine）
==================================

对标梁文锋（幻方量化）AI量化方法论的模块化量化方案。

公开资料拆解的幻方方法论（本引擎逐项对标实现）：
1. 因子构成：价量因子40% / 基本面因子30% / 另类数据因子20%
   （参考：东方财富《幻方量化AI投资方法技术拆解》）
   → 本引擎增加"聪明钱因子"维度10%（北向/两融/增减持，对接中国国情模块）
2. 三层策略池架构：
   - 底层：多维因子库（17个因子，四维立方体结构）
   - 中层：策略工厂（6个子策略，ICIR驱动的动态集成权重）
   - 顶层：CVaR风险预算 + 连续亏损熔断
3. 因子有效性评估：Rank IC / ICIR（截面秩相关，滚动样本）
4. 多策略统一框架下有机组合，追求稳健的风险调整后收益

设计原则：
- 完全确定性：无随机数，相同输入 → 相同输出（可复现）
- 缺失数据中性化处理（百分位50），不惩罚不奖励
- 与现有评分体系线性融合（fusion_alpha可配置）

⚠️ 免责声明：本模块为教学/研究用途的框架性实现，
   使用模拟数据运行时不构成任何投资建议。
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import Config, get_config
from src.utils.logger import get_logger
from src.core.china_analyzer import POLICY_SECTOR_SUPPORT

logger = get_logger(__name__)


# ============================================================
# 数据模型
# ============================================================

@dataclass
class FactorSpec:
    """因子定义"""
    name: str
    dimension: str          # price_volume / fundamental / alternative / smart_money
    direction: int          # +1=越大越好, -1=越小越好
    description: str = ''


@dataclass
class CubeResult:
    """单只股票的魔方评分结果"""
    stock_code: str
    stock_name: str
    dimension_scores: Dict[str, float] = field(default_factory=dict)
    strategy_scores: Dict[str, float] = field(default_factory=dict)
    ensemble_score: float = 50.0
    cube_rank: int = 0
    risk_budget: float = 0.0
    ann_vol: float = 0.0
    cvar_95: float = 0.0
    notes: List[str] = field(default_factory=list)


@dataclass
class CubeAnalysis:
    """魔方分析完整结果"""
    scores: Dict[str, CubeResult] = field(default_factory=dict)
    factor_ic: Dict[str, Dict[str, float]] = field(default_factory=dict)
    strategy_ic: Dict[str, Dict[str, float]] = field(default_factory=dict)
    strategy_weights: Dict[str, float] = field(default_factory=dict)
    breakers_tripped: List[str] = field(default_factory=list)
    n_stocks: int = 0
    n_sample_dates: int = 0
    sample_window: Tuple = None


# ============================================================
# 底层：因子库（FactorCube）
# ============================================================

# 因子规格表：四维立方体（对标幻方因子构成 40/30/20 + 聪明钱10）
FACTOR_SPECS: List[FactorSpec] = [
    # --- 价量因子（40%）---
    FactorSpec('mom_20d', 'price_volume', +1, '20日动量'),
    FactorSpec('rev_5d', 'price_volume', -1, '5日反转（近5日涨幅越小越好）'),
    FactorSpec('vol_20d', 'price_volume', -1, '20日波动率（越低越好）'),
    FactorSpec('vol_ratio_20d', 'price_volume', +1, '量能活跃度（量/20日均量）'),
    FactorSpec('vp_corr_20d', 'price_volume', +1, '量价相关性（量价配合度）'),
    # --- 基本面因子（30%）---
    FactorSpec('roe', 'fundamental', +1, '净资产收益率'),
    FactorSpec('profit_growth', 'fundamental', +1, '利润增速'),
    FactorSpec('revenue_growth', 'fundamental', +1, '营收增速'),
    FactorSpec('ep', 'fundamental', +1, '盈利收益率（1/PE）'),
    FactorSpec('bp', 'fundamental', +1, '账面市值比（1/PB）'),
    FactorSpec('dividend_yield', 'fundamental', +1, '股息率'),
    # --- 另类数据因子（20%）---
    FactorSpec('north_inflow_20d', 'alternative', +1, '北向资金20日净流入'),
    FactorSpec('policy_support', 'alternative', +1, '产业政策支持度'),
    FactorSpec('fund_holdings', 'alternative', +1, '机构持仓数量（ proxy）'),
    # --- 聪明钱因子（10%，对接中国国情模块）---
    FactorSpec('margin_change_5d', 'smart_money', +1, '两融5日变化'),
    FactorSpec('insider_net_buy', 'smart_money', +1, '重要股东净增持'),
    FactorSpec('sell_plan', 'smart_money', -1, '减持计划（有无）'),
]

# 维度权重（对标幻方：价量40/基本面30/另类20，聪明钱10）
DIMENSION_KEYS = ['price_volume', 'fundamental', 'alternative', 'smart_money']

# 策略工厂：6个子策略（因子权重表，各自和为1）
STRATEGY_FACTOR_WEIGHTS: Dict[str, Dict[str, float]] = {
    '动量策略': {
        'mom_20d': 0.35, 'vp_corr_20d': 0.20, 'vol_ratio_20d': 0.15,
        'north_inflow_20d': 0.15, 'policy_support': 0.15,
    },
    '反转策略': {
        'rev_5d': 0.40, 'vol_20d': 0.30, 'dividend_yield': 0.15, 'ep': 0.15,
    },
    '价值策略': {
        'ep': 0.35, 'bp': 0.35, 'dividend_yield': 0.30,
    },
    '质量策略': {
        'roe': 0.40, 'profit_growth': 0.25, 'ep': 0.15,
        'vp_corr_20d': 0.10, 'vol_20d': 0.10,
    },
    '成长策略': {
        'profit_growth': 0.40, 'revenue_growth': 0.35,
        'mom_20d': 0.15, 'north_inflow_20d': 0.10,
    },
    '聪明钱策略': {
        'north_inflow_20d': 0.35, 'margin_change_5d': 0.25,
        'insider_net_buy': 0.20, 'policy_support': 0.20,
    },
}


class FactorCube:
    """
    多维因子库（魔方底层）

    从股票财务数据 + 行情数据提取17个因子，
    输出为"因子矩阵"（价量因子=时间序列，静态因子=标量）。
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.specs = {spec.name: spec for spec in FACTOR_SPECS}

    def build_factor_matrices(self, stock: Dict[str, Any],
                              df: pd.DataFrame) -> Dict[str, Any]:
        """
        为单只股票构建因子矩阵

        Args:
            stock: 股票字典（含财务字段）
            df: 行情DataFrame（date索引, open/high/low/close/volume）

        Returns:
            {因子名: pd.Series(价量因子) 或 float(静态因子)}
        """
        matrices: Dict[str, Any] = {}

        # --- 价量因子（时间序列）---
        if df is not None and not df.empty and 'close' in df.columns:
            close = df['close'].astype(float)
            volume = df['volume'].astype(float) if 'volume' in df.columns else None
            returns = close.pct_change()

            # 20日动量
            matrices['mom_20d'] = close / close.shift(20) - 1.0
            # 5日反转（原始值=近5日涨幅，方向为负）
            matrices['rev_5d'] = close / close.shift(5) - 1.0
            # 20日波动率
            matrices['vol_20d'] = returns.rolling(20).std()
            # 量能活跃度
            if volume is not None:
                vol_ma20 = volume.rolling(20).mean()
                matrices['vol_ratio_20d'] = volume / vol_ma20.replace(0, np.nan)
            else:
                matrices['vol_ratio_20d'] = pd.Series(np.nan, index=close.index)
            # 量价相关性（20日滚动）
            if volume is not None:
                matrices['vp_corr_20d'] = close.rolling(20).corr(volume)
            else:
                matrices['vp_corr_20d'] = pd.Series(np.nan, index=close.index)
        else:
            empty_idx = df.index if df is not None else pd.DatetimeIndex([])
            for name in ['mom_20d', 'rev_5d', 'vol_20d',
                         'vol_ratio_20d', 'vp_corr_20d']:
                matrices[name] = pd.Series(np.nan, index=empty_idx)

        # --- 基本面因子（静态标量）---
        pe = _safe_float(stock.get('pe'), np.nan)
        pb = _safe_float(stock.get('pb'), np.nan)
        matrices['roe'] = _safe_float(stock.get('roe'), np.nan)
        matrices['profit_growth'] = _safe_float(stock.get('profit_growth_yoy'), np.nan)
        matrices['revenue_growth'] = _safe_float(stock.get('revenue_growth_yoy'), np.nan)
        # EP/BP：亏损股（PE<=0）记为缺失→中性处理
        matrices['ep'] = (1.0 / pe) if (not np.isnan(pe) and pe > 0) else np.nan
        matrices['bp'] = (1.0 / pb) if (not np.isnan(pb) and pb > 0) else np.nan
        matrices['dividend_yield'] = _safe_float(stock.get('dividend_yield'), np.nan)

        # --- 另类数据因子（静态标量）---
        matrices['north_inflow_20d'] = _safe_float(
            stock.get('north_inflow_20d'), np.nan)
        industry = stock.get('industry', '')
        policy_info = POLICY_SECTOR_SUPPORT.get(industry)
        matrices['policy_support'] = (policy_info['score']
                                      if policy_info else np.nan)
        matrices['fund_holdings'] = _safe_float(stock.get('fund_holdings'), np.nan)

        # --- 聪明钱因子（静态标量）---
        matrices['margin_change_5d'] = _safe_float(
            stock.get('margin_change_5d'), np.nan)
        matrices['insider_net_buy'] = _safe_float(
            stock.get('insider_net_buy'), np.nan)
        # 减持计划：0/1离散值，方向为负
        matrices['sell_plan'] = 1.0 if stock.get('sell_plan') else 0.0

        return matrices


def _safe_float(value: Any, default: float) -> float:
    """安全浮点转换（None/异常→默认值）"""
    if value is None:
        return default
    try:
        result = float(value)
        if np.isnan(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


# ============================================================
# 中层工具：截面百分位 + IC评估
# ============================================================

def compute_percentile_table(
        factor_matrices: Dict[str, Dict[str, Any]],
        codes: List[str],
        date=None) -> Dict[str, Dict[str, float]]:
    """
    计算截面百分位表（方向调整后的0-100分位）

    Args:
        factor_matrices: {code: 因子矩阵}
        codes: 股票代码列表
        date: 价量因子取值日期（None=取各序列最后有效值）

    Returns:
        {code: {因子名: 调整后百分位0-100}}
        缺失值 → 50（中性）
    """
    # 第一步：收集各因子的原始截面值
    raw_table: Dict[str, Dict[str, float]] = {}
    for spec in FACTOR_SPECS:
        name = spec.name
        cross_section: Dict[str, float] = {}
        for code in codes:
            matrices = factor_matrices.get(code, {})
            value = matrices.get(name)
            if isinstance(value, pd.Series):
                if date is not None and date in value.index:
                    v = value.loc[date]
                else:
                    # 取最后一个非NaN值
                    valid = value.dropna()
                    v = valid.iloc[-1] if len(valid) > 0 else np.nan
                cross_section[code] = _safe_float(v, np.nan)
            else:
                cross_section[code] = _safe_float(value, np.nan)
        raw_table[name] = cross_section

    # 第二步：转百分位（方向调整），缺失→50
    pct_table: Dict[str, Dict[str, float]] = {code: {} for code in codes}
    for spec in FACTOR_SPECS:
        name = spec.name
        cross_section = raw_table[name]
        # 非缺失值做秩百分位
        valid_codes = [c for c in codes
                       if not np.isnan(cross_section.get(c, np.nan))]
        if valid_codes:
            values = pd.Series({c: cross_section[c] for c in valid_codes})
            ranks = values.rank(pct=True) * 100.0
        else:
            ranks = pd.Series(dtype=float)

        for code in codes:
            raw = cross_section.get(code, np.nan)
            if np.isnan(raw):
                pct = 50.0  # 缺失中性
            else:
                pct = float(ranks.get(code, 50.0))
                if spec.direction == -1:
                    pct = 100.0 - pct  # 反向因子取补
            pct_table[code][name] = pct

    return pct_table


def rank_ic(factor_values: Dict[str, float],
            forward_returns: Dict[str, float]) -> float:
    """
    计算单日截面Rank IC（Spearman秩相关）

    Returns:
        IC值（-1~1），有效样本不足返回NaN
    """
    codes = [c for c in factor_values
             if not np.isnan(factor_values.get(c, np.nan))
             and not np.isnan(forward_returns.get(c, np.nan))]
    if len(codes) < 3:  # 截面样本太少不可靠
        return np.nan

    x = pd.Series({c: factor_values[c] for c in codes})
    y = pd.Series({c: forward_returns[c] for c in codes})

    # 常量输入时秩相关未定义（显式返回NaN，避免pandas告警）
    if x.nunique() <= 1 or y.nunique() <= 1:
        return np.nan

    ic = x.corr(y, method='spearman')
    return float(ic) if not np.isnan(ic) else np.nan


def summarize_ic(ic_series: List[float]) -> Dict[str, float]:
    """
    汇总IC序列 → {ic_mean, ic_ir, consec_neg, n_samples}

    ic_ir = ic_mean / ic_std（IC信息比率，衡量稳定性）
    consec_neg = 末端连续负IC期数（熔断依据）
    """
    valid = [x for x in ic_series if not np.isnan(x)]
    if not valid:
        return {'ic_mean': 0.0, 'ic_ir': 0.0, 'consec_neg': 0, 'n_samples': 0}

    ic_mean = float(np.mean(valid))
    ic_std = float(np.std(valid))
    ic_ir = ic_mean / ic_std if ic_std > 1e-12 else 0.0

    # 末端连续负IC计数（按原始序列顺序，含NaN跳过）
    consec_neg = 0
    for x in reversed(ic_series):
        if np.isnan(x):
            continue
        if x < 0:
            consec_neg += 1
        else:
            break

    return {
        'ic_mean': ic_mean,
        'ic_ir': ic_ir,
        'consec_neg': consec_neg,
        'n_samples': len(valid),
    }


# ============================================================
# 顶层：CVaR风险预算 + 熔断
# ============================================================

class RiskBudgetManager:
    """
    CVaR风险预算管理（对标幻方顶层风险预算架构）

    - 个股风险：年化波动率 + 95% CVaR（历史最差5%日均亏损）
    - 预算分配：目标波动率倒数加权，带上下限
    """

    def __init__(self, config: Optional[Config] = None):
        cfg = (config or get_config()).quant_cube
        self.target_vol = cfg.risk_target_vol
        self.base_budget = cfg.risk_base_budget
        self.min_budget = cfg.risk_min_budget
        self.max_budget = cfg.risk_max_budget

    def compute(self, code: str, df: pd.DataFrame) -> Dict[str, float]:
        """计算单只股票的风险指标与预算"""
        if df is None or df.empty or len(df) < 25:
            return {'ann_vol': 0.0, 'cvar_95': 0.0,
                    'risk_budget': self.base_budget}

        returns = df['close'].astype(float).pct_change().dropna()
        if len(returns) < 20:
            return {'ann_vol': 0.0, 'cvar_95': 0.0,
                    'risk_budget': self.base_budget}

        ann_vol = float(returns.std() * np.sqrt(252))

        # CVaR95：最差5%交易日收益的均值（负值）
        worst_k = max(1, int(len(returns) * 0.05))
        worst_returns = np.sort(returns.values)[:worst_k]
        cvar_95 = float(np.mean(worst_returns))

        # 预算 = 目标波动/实际波动 × 基础预算，截断到[min, max]
        if ann_vol > 1e-6:
            budget = self.target_vol / ann_vol * self.base_budget
        else:
            budget = self.base_budget
        budget = float(np.clip(budget, self.min_budget, self.max_budget))

        return {'ann_vol': ann_vol, 'cvar_95': cvar_95, 'risk_budget': budget}


# ============================================================
# 引擎主体：QuantCubeEngine
# ============================================================

class QuantCubeEngine:
    """
    量化魔方引擎

    流程（对标幻方三层策略池架构）：
    1. 底层：为每只股票构建17因子矩阵
    2. IC评估：滚动采样日计算因子Rank IC → ICIR
    3. 中层：6子策略截面打分 → 策略IC → ICIR驱动集成权重 + 熔断
    4. 顶层：CVaR风险预算
    5. 输出：维度分/策略分/集成分/风险预算
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.cube_cfg = self.config.quant_cube
        self.factor_cube = FactorCube(self.config)
        self.risk_manager = RiskBudgetManager(self.config)

    def analyze(self, stocks: List[Dict[str, Any]],
                price_data: Dict[str, pd.DataFrame]) -> Optional[CubeAnalysis]:
        """
        运行量化魔方分析

        Args:
            stocks: 股票字典列表（含code/name/industry/财务字段）
            price_data: {股票代码: 行情DataFrame}

        Returns:
            CubeAnalysis 或 None（无可用数据）
        """
        if not self.cube_cfg.enable:
            logger.info("量化魔方已禁用（config.quant_cube.enable=False）")
            return None

        codes = [s.get('code') for s in stocks
                 if s.get('code') and s.get('code') in price_data]
        if len(codes) < 3:
            logger.warning("量化魔方：有效股票不足3只，跳过")
            return None

        name_map = {s['code']: s.get('name', s['code']) for s in stocks}

        # --- 1. 底层：构建因子矩阵 ---
        factor_matrices = {}
        for code in codes:
            stock = next(s for s in stocks if s.get('code') == code)
            factor_matrices[code] = self.factor_cube.build_factor_matrices(
                stock, price_data[code])
        logger.info(f"量化魔方：构建{len(codes)}只股票×{len(FACTOR_SPECS)}因子矩阵")

        # --- 2. 确定采样日期 ---
        sample_dates = self._get_sample_dates(price_data, codes)
        if len(sample_dates) < self.cube_cfg.min_sample_dates:
            logger.warning(f"量化魔方：采样日期不足"
                           f"({len(sample_dates)}<{self.cube_cfg.min_sample_dates})，跳过")
            return None

        # --- 3. 因子IC评估（滚动截面）---
        factor_ic: Dict[str, Dict[str, float]] = {}
        factor_ic_series: Dict[str, List[float]] = {
            spec.name: [] for spec in FACTOR_SPECS}

        # 预计算前向收益序列（每只股票）
        horizon = self.cube_cfg.ic_horizon_days
        fwd_returns: Dict[str, pd.Series] = {}
        for code in codes:
            close = price_data[code]['close'].astype(float)
            fwd_returns[code] = close.shift(-horizon) / close - 1.0

        for t in sample_dates:
            pct_table = compute_percentile_table(factor_matrices, codes, date=t)
            for spec in FACTOR_SPECS:
                factor_values = {c: pct_table[c][spec.name] for c in codes}
                ret_values = {}
                for c in codes:
                    fr = fwd_returns[c]
                    ret_values[c] = (_safe_float(fr.loc[t], np.nan)
                                     if t in fr.index else np.nan)
                ic = rank_ic(factor_values, ret_values)
                factor_ic_series[spec.name].append(ic)

        for name, series in factor_ic_series.items():
            factor_ic[name] = summarize_ic(series)

        # --- 4. 中层：策略工厂（截面打分 + 策略IC + 动态权重）---
        strategy_ic_series: Dict[str, List[float]] = {
            name: [] for name in STRATEGY_FACTOR_WEIGHTS}

        for t in sample_dates:
            pct_table = compute_percentile_table(factor_matrices, codes, date=t)
            strategy_scores_at_t = self._score_strategies(pct_table, codes)
            for sname, scores in strategy_scores_at_t.items():
                ret_values = {}
                for c in codes:
                    fr = fwd_returns[c]
                    ret_values[c] = (_safe_float(fr.loc[t], np.nan)
                                     if t in fr.index else np.nan)
                ic = rank_ic(scores, ret_values)
                strategy_ic_series[sname].append(ic)

        strategy_ic = {name: summarize_ic(series)
                       for name, series in strategy_ic_series.items()}

        # ICIR驱动权重 + 熔断
        strategy_weights, breakers = self._compute_strategy_weights(strategy_ic)

        # --- 5. 当前快照：维度分 + 策略分 + 集成分 ---
        latest_pct = compute_percentile_table(factor_matrices, codes)  # 取最新值
        current_strategy_scores = self._score_strategies(latest_pct, codes)

        analysis = CubeAnalysis(
            factor_ic=factor_ic,
            strategy_ic=strategy_ic,
            strategy_weights=strategy_weights,
            breakers_tripped=breakers,
            n_stocks=len(codes),
            n_sample_dates=len(sample_dates),
            sample_window=(str(sample_dates[0].date()),
                           str(sample_dates[-1].date())),
        )

        for code in codes:
            result = CubeResult(stock_code=code, stock_name=name_map[code])

            # 维度分（维度内等权，维度间按配置权重）
            dim_weights = {
                'price_volume': self.cube_cfg.weight_price_volume,
                'fundamental': self.cube_cfg.weight_fundamental,
                'alternative': self.cube_cfg.weight_alternative,
                'smart_money': self.cube_cfg.weight_smart_money,
            }
            for dim in DIMENSION_KEYS:
                dim_factors = [s.name for s in FACTOR_SPECS if s.dimension == dim]
                values = [latest_pct[code][f] for f in dim_factors]
                result.dimension_scores[dim] = float(np.mean(values))

            # 策略分
            result.strategy_scores = {
                name: current_strategy_scores[name][code]
                for name in STRATEGY_FACTOR_WEIGHTS}

            # 集成分（策略权重加权；权重全零则等权回退）
            weights = strategy_weights
            if not any(w > 0 for w in weights.values()):
                weights = {name: 1.0 / len(weights) for name in weights}
            ensemble = sum(weights[name] * result.strategy_scores[name]
                           for name in weights)
            result.ensemble_score = float(np.clip(ensemble, 0.0, 100.0))

            # 顶层：风险预算
            risk = self.risk_manager.compute(code, price_data[code])
            result.risk_budget = risk['risk_budget']
            result.ann_vol = risk['ann_vol']
            result.cvar_95 = risk['cvar_95']

            # 说明
            if code in breakers:
                result.notes.append('相关策略已熔断')
            analysis.scores[code] = result

        # 魔方排名
        ranked = sorted(analysis.scores.values(),
                        key=lambda r: r.ensemble_score, reverse=True)
        for rank, r in enumerate(ranked, 1):
            r.cube_rank = rank

        logger.info(f"量化魔方完成: {len(codes)}只股票, "
                    f"{len(sample_dates)}个采样日, "
                    f"熔断策略{len(breakers)}个")
        return analysis

    def _get_sample_dates(self, price_data: Dict[str, pd.DataFrame],
                          codes: List[str]) -> List:
        """确定IC评估采样日期（等间隔，排除末尾horizon天）"""
        # 取最长序列的索引作为基准
        longest = max((price_data[c] for c in codes),
                      key=lambda df: len(df))
        all_dates = list(longest.index)
        horizon = self.cube_cfg.ic_horizon_days
        # 末尾horizon天无前向收益，排除
        usable = all_dates[:-horizon] if len(all_dates) > horizon else []
        if not usable:
            return []
        interval = max(1, self.cube_cfg.ic_sample_interval)
        return usable[::interval]

    def _score_strategies(self, pct_table: Dict[str, Dict[str, float]],
                          codes: List[str]) -> Dict[str, Dict[str, float]]:
        """策略工厂：各子策略对全部股票的0-100打分"""
        result: Dict[str, Dict[str, float]] = {
            name: {} for name in STRATEGY_FACTOR_WEIGHTS}

        for sname, factor_weights in STRATEGY_FACTOR_WEIGHTS.items():
            for code in codes:
                score = 0.0
                for fname, w in factor_weights.items():
                    score += w * pct_table[code].get(fname, 50.0)
                result[sname][code] = float(np.clip(score, 0.0, 100.0))
        return result

    def _compute_strategy_weights(self, strategy_ic: Dict[str, Dict[str, float]]
                                  ) -> Tuple[Dict[str, float], List[str]]:
        """
        ICIR驱动的动态策略权重 + 熔断判定 + 集中度上限

        规则：
        - 基准权重 ∝ max(0, ICIR)
        - 熔断：连续负IC期数 ≥ 阈值 → 权重归零
        - 集中度上限：单策略权重不超过 max_strategy_weight（超额部分
          按比例再分配给其他正常策略，对标幻方"多策略有机组合"分散理念）
        - 全部熔断/无ICIR → 等权回退
        """
        breakers: List[str] = []
        raw_weights: Dict[str, float] = {}

        for name, ic_info in strategy_ic.items():
            tripped = (ic_info['consec_neg']
                       >= self.cube_cfg.breaker_consecutive_loss)
            if tripped:
                breakers.append(name)
                raw_weights[name] = 0.0
            else:
                raw_weights[name] = max(0.0, ic_info['ic_ir'])

        flexible = [n for n in raw_weights if n not in breakers]

        # 全部熔断 → 等权回退
        if not flexible:
            weights = {name: 1.0 / len(raw_weights) for name in raw_weights}
            return weights, breakers

        total_flex = sum(raw_weights[n] for n in flexible)
        # 正常策略ICIR全为0 → 正常策略间等权
        if total_flex <= 1e-12:
            weights = {name: 0.0 for name in raw_weights}
            for name in flexible:
                weights[name] = 1.0 / len(flexible)
            return weights, breakers

        # 带集中度上限的比例分配
        weights = self._distribute_capped(
            raw_weights, flexible, self.cube_cfg.max_strategy_weight)
        return weights, breakers

    @staticmethod
    def _distribute_capped(raw: Dict[str, float], flexible: List[str],
                           cap: float) -> Dict[str, float]:
        """
        Water-filling 分配：在 flexible 策略间按 raw 比例分配总权重1.0，
        单策略不超过 cap；超额部分迭代再分配给未达上限的策略。

        Args:
            raw: 各策略原始权重（∝ ICIR），flexible 外的策略视为0
            flexible: 参与分配的策略名（熔断策略不在其中）
            cap: 单策略权重上限

        Returns:
            归一化权重表（总和=1，熔断策略=0）
        """
        cap = float(np.clip(cap, 1.0 / max(1, len(flexible)), 1.0))
        result: Dict[str, float] = {}
        remaining = set(flexible)
        leftover = 1.0

        # 注意：迭代一律使用 flexible 列表的规范顺序（而非set迭代顺序），
        # 避免Python字符串哈希随机化导致跨进程输出顺序不确定
        while remaining and leftover > 1e-12:
            ordered_remaining = [k for k in flexible if k in remaining]
            raw_sum = sum(raw[k] for k in ordered_remaining)
            if raw_sum <= 1e-12:
                # 剩余策略原始权重全0 → 等分
                share = leftover / len(ordered_remaining)
                for k in ordered_remaining:
                    result[k] = share
                remaining = set()
                break

            # 本轮达到上限的策略
            frozen = [k for k in ordered_remaining
                      if leftover * raw[k] / raw_sum >= cap]
            if frozen:
                for k in frozen:
                    result[k] = cap
                    remaining.discard(k)
                leftover -= cap * len(frozen)
            else:
                # 无人达上限 → 剩余权重全部分配完毕
                for k in ordered_remaining:
                    result[k] = leftover * raw[k] / raw_sum
                remaining = set()
                leftover = 0.0

        # 未参与分配的策略（熔断）权重为0
        for k in raw:
            if k not in result:
                result[k] = 0.0

        # 可行性兜底：cap过低导致总和<1时重新归一化
        total = sum(result.values())
        if total > 1e-12 and abs(total - 1.0) > 1e-6:
            result = {k: v / total for k, v in result.items()}
        return result

    @staticmethod
    def fuse_scores(base_score: float, cube_score: float,
                    alpha: float) -> float:
        """
        融合评分：final = (1-α)×基础分 + α×魔方分

        Args:
            base_score: 现有体系评分（含国情调整）
            cube_score: 魔方集成评分
            alpha: 魔方融合权重（0-1）

        Returns:
            融合后评分（0-100）
        """
        alpha = float(np.clip(alpha, 0.0, 1.0))
        fused = (1.0 - alpha) * base_score + alpha * cube_score
        return float(np.clip(fused, 0.0, 100.0))
