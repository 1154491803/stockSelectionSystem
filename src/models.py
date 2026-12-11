"""
数据模型定义
=============

定义系统中的核心数据模型和实体。
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
from enum import Enum


class SignalType(Enum):
    """信号类型"""
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"
    NEUTRAL = "NEUTRAL"


class MarketRegime(Enum):
    """市场状态"""
    BULL = "bull"
    BEAR = "bear"
    SIDESWAY = "sideways"
    HIGH_VOLATILITY = "high_volatility"
    CRISIS = "crisis"


class EconomicRegime(Enum):
    """经济周期阶段"""
    RECOVERY = "recovery"
    OVERHEATING = "overheating"
    STAGFLATION = "stagflation"
    RECESSION = "recession"


@dataclass
class StockInfo:
    """股票基本信息"""
    code: str
    name: str
    exchange: str = "SSE"
    market_cap: float = 0.0
    industry: str = ""
    sector: str = ""
    north_money: float = 0.0
    fund_holdings: float = 0.0
    
    def is_institutional_stock(self) -> bool:
        """是否为机构持仓股"""
        return (self.north_money >= 1.0 and self.fund_holdings >= 5.0)


@dataclass
class FinancialMetrics:
    """财务指标"""
    roe: float = 0.0
    roa: float = 0.0
    net_profit_margin: float = 0.0
    gross_margin: float = 0.0
    revenue_growth_yoy: float = 0.0
    profit_growth_yoy: float = 0.0
    revenue_growth_qoq: float = 0.0
    debt_to_asset: float = 0.0
    current_ratio: float = 0.0
    quick_ratio: float = 0.0
    pe: float = 0.0
    pb: float = 0.0
    ps: float = 0.0
    dividend_yield: float = 0.0
    operating_cash_flow: float = 0.0
    free_cash_flow: float = 0.0
    quality_score: float = 0.0


@dataclass
class TechnicalIndicators:
    """技术指标"""
    sma_5: float = 0.0
    sma_10: float = 0.0
    sma_20: float = 0.0
    sma_60: float = 0.0
    ema_12: float = 0.0
    ema_26: float = 0.0
    macd: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    rsi_6: float = 0.0
    rsi_12: float = 0.0
    rsi_24: float = 0.0
    roc: float = 0.0
    atr_14: float = 0.0
    boll_upper: float = 0.0
    boll_middle: float = 0.0
    boll_lower: float = 0.0
    volume_ma_5: float = 0.0
    volume_ma_20: float = 0.0
    volume_ratio: float = 0.0
    kdj_k: float = 0.0
    kdj_d: float = 0.0
    kdj_j: float = 0.0
    cci: float = 0.0
    obv: float = 0.0
    psy: float = 0.0


@dataclass
class StockScore:
    """股票评分"""
    stock_code: str
    stock_name: str
    fundamental_score: float = 0.0
    technical_score: float = 0.0
    news_score: float = 0.0
    market_score: float = 0.0
    ai_prediction_score: float = 0.0
    total_score: float = 0.0
    rank: int = 0
    percentile: float = 0.0
    signal: SignalType = SignalType.HOLD
    confidence: float = 0.0
    entry_price: float = 0.0
    stop_loss_price: float = 0.0
    take_profit_price: float = 0.0
    analysis_summary: str = ""
    investment_rationale: str = ""
    # v2.3 量化魔方（对标幻方AI量化方法论）
    cube_score: float = 0.0          # 魔方集成评分（0-100）
    cube_rank: int = 0               # 魔方排名
    cube_risk_budget: float = 0.0    # CVaR风险预算
    cube_notes: List[str] = field(default_factory=list)
    
    def get_recommendation(self) -> str:
        """获取投资建议"""
        if self.signal == SignalType.BUY:
            if self.total_score >= 80:
                return "强烈推荐买入"
            elif self.total_score >= 60:
                return "推荐买入"
            else:
                return "谨慎买入"
        elif self.signal == SignalType.SELL:
            return "建议卖出"
        else:
            return "持有观望"


@dataclass
class PortfolioAllocation:
    """组合配置"""
    stock_code: str
    stock_name: str
    weight: float = 0.0
    expected_return: float = 0.0
    volatility: float = 0.0


@dataclass
class RiskMetrics:
    """风险指标"""
    var_95: float = 0.0
    var_99: float = 0.0
    max_drawdown: float = 0.0
    volatility: float = 0.0
    beta: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    information_ratio: float = 0.0


@dataclass
class BacktestResult:
    """回测结果"""
    total_return: float = 0.0
    annual_return: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    profit_loss_ratio: float = 0.0
    total_trades: int = 0
    profitable_trades: int = 0
    losing_trades: int = 0
    volatility: float = 0.0
    beta: float = 0.0
    alpha: float = 0.0
    benchmark_return: float = 0.0
    excess_return: float = 0.0
    information_ratio: float = 0.0
    monthly_returns: Dict[str, float] = field(default_factory=dict)
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    initial_capital: float = 1000000.0


@dataclass
class MacroIndicator:
    """宏观指标"""
    date: datetime
    cpi_yoy: float = 0.0
    pmi: float = 0.0
    m1_growth: float = 0.0
    m2_growth: float = 0.0
    gdp_growth: float = 0.0
    interest_rate: float = 0.0


@dataclass
class RegimeClassification:
    """周期分类结果"""
    regime: EconomicRegime
    probability: float = 0.0
    confidence: float = 0.0
    regime_weight: float = 1.0
