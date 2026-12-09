"""
多因子评分系统
==============

实现个股基本面、技术面、消息面的多维度评分。
整合Alpha Zoo因子库。

v2.1 优化:
- 修复因子评分随机性问题（np.random → 确定性阈值评分）
- 修复综合评分公式（ai_score重复计算、news_score未纳入）
- score_stock 新增 news_score 参数
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import pandas as pd
import numpy as np

from src.config import Config, get_config
from src.models import FinancialMetrics, TechnicalIndicators, StockScore, SignalType


class AlphaZoo:
    """Alpha因子库 - 经典因子定义"""

    def __init__(self):
        self.factors = {
            # 基本面因子
            'roe': '净资产收益率',
            'roa': '总资产收益率',
            'net_profit_margin': '净利润率',
            'gross_margin': '毛利率',
            'revenue_growth_yoy': '营收同比增长',
            'profit_growth_yoy': '利润同比增长',
            'pe': '市盈率',
            'pb': '市净率',
            'ps': '市销率',
            'dividend_yield': '股息率',
            'debt_to_asset': '资产负债率',
            'current_ratio': '流动比率',

            # 技术因子
            'rsi_6': 'RSI(6)',
            'rsi_12': 'RSI(12)',
            'rsi_24': 'RSI(24)',
            'macd': 'MACD',
            'macd_signal': 'MACD信号线',
            'macd_hist': 'MACD柱',
            'sma_5': '5日均线',
            'sma_20': '20日均线',
            'sma_60': '60日均线',
            'atr_14': '14日平均真实波幅',
            'kdj_k': 'KDJ-K',
            'kdj_d': 'KDJ-D',
            'kdj_j': 'KDJ-J',
            'cci': 'CCI',

            # 量价因子
            'volume_ratio': '量比',
            'turnover_rate': '换手率',
            'amount': '成交额',

            # 资金流因子
            'net_inflow': '净流入',
            'large_inflow': '大单净流入',
            'main_inflow': '主力净流入',

            # 市场结构因子
            'relative_strength': '相对强度',
            'momentum_1m': '1个月动量',
            'momentum_3m': '3个月动量',
            'momentum_6m': '6个月动量',
        }

        self.factor_categories = {
            'fundamental': ['roe', 'roa', 'net_profit_margin', 'gross_margin',
                            'revenue_growth_yoy', 'profit_growth_yoy', 'pe', 'pb', 'ps'],
            'technical': ['rsi_6', 'rsi_12', 'macd', 'sma_5', 'sma_20', 'atr_14', 'kdj_k'],
            'volume': ['volume_ratio', 'turnover_rate', 'amount'],
            'money_flow': ['net_inflow', 'large_inflow', 'main_inflow'],
            'momentum': ['relative_strength', 'momentum_1m', 'momentum_3m'],
        }

    def get_factor_names(self, category: str = None) -> List[str]:
        """获取因子名称列表"""
        if category:
            return self.factor_categories.get(category, [])
        return list(self.factors.keys())

    def get_factor_category(self, factor_name: str) -> str:
        """获取因子分类"""
        for category, factors in self.factor_categories.items():
            if factor_name in factors:
                return category
        return 'others'

    def get_factor_count(self) -> int:
        """获取因子总数"""
        return len(self.factors)


class FactorScorer:
    """因子评分器（确定性评分）

    v2.1: 移除 np.random 随机评分，改为基于阈值的确定性评分。
    每个因子定义方向（越大越好/越小越好）和四档阈值，
    通过线性插值得到 0-100 的确定性分数。
    """

    # 因子方向: True=越大越好, False=越小越好
    FACTOR_DIRECTION: Dict[str, bool] = {
        'roe': True, 'roa': True, 'net_profit_margin': True, 'gross_margin': True,
        'revenue_growth_yoy': True, 'profit_growth_yoy': True,
        'pe': False, 'pb': False, 'ps': False,
        'dividend_yield': True, 'debt_to_asset': False, 'current_ratio': True,
        'rsi_6': True, 'rsi_12': True, 'rsi_24': True,
        'macd': True, 'macd_signal': True, 'macd_hist': True,
        'sma_5': True, 'sma_20': True, 'sma_60': True,
        'atr_14': False, 'kdj_k': True, 'kdj_d': True, 'kdj_j': True, 'cci': True,
        'volume_ratio': True, 'turnover_rate': True, 'amount': True,
        'net_inflow': True, 'large_inflow': True, 'main_inflow': True,
        'relative_strength': True, 'momentum_1m': True, 'momentum_3m': True, 'momentum_6m': True,
    }

    # 因子阈值: excellent/good/average/poor 四档
    # 正向因子（越大越好）: 值越高分数越高
    # 反向因子（越小越好）: 值越低分数越高
    FACTOR_THRESHOLDS: Dict[str, Dict[str, float]] = {
        # 基本面因子（百分比/倍数）
        'roe': {'excellent': 20, 'good': 15, 'average': 10, 'poor': 5},
        'roa': {'excellent': 15, 'good': 10, 'average': 5, 'poor': 2},
        'net_profit_margin': {'excellent': 20, 'good': 15, 'average': 10, 'poor': 5},
        'gross_margin': {'excellent': 40, 'good': 30, 'average': 20, 'poor': 10},
        'revenue_growth_yoy': {'excellent': 25, 'good': 15, 'average': 5, 'poor': 0},
        'profit_growth_yoy': {'excellent': 25, 'good': 15, 'average': 5, 'poor': 0},
        'pe': {'excellent': 10, 'good': 20, 'average': 30, 'poor': 50},   # 反向
        'pb': {'excellent': 1, 'good': 2, 'average': 4, 'poor': 8},       # 反向
        'ps': {'excellent': 2, 'good': 5, 'average': 10, 'poor': 20},     # 反向
        'dividend_yield': {'excellent': 4, 'good': 3, 'average': 2, 'poor': 1},
        'debt_to_asset': {'excellent': 30, 'good': 50, 'average': 70, 'poor': 85},  # 反向
        'current_ratio': {'excellent': 3, 'good': 2, 'average': 1.5, 'poor': 1},

        # 技术因子
        'rsi_6': {'excellent': 65, 'good': 55, 'average': 45, 'poor': 35},
        'rsi_12': {'excellent': 65, 'good': 55, 'average': 45, 'poor': 35},
        'rsi_24': {'excellent': 65, 'good': 55, 'average': 45, 'poor': 35},
        'macd': {'excellent': 0.5, 'good': 0.2, 'average': 0, 'poor': -0.2},
        'macd_signal': {'excellent': 0.4, 'good': 0.15, 'average': 0, 'poor': -0.15},
        'macd_hist': {'excellent': 0.3, 'good': 0.1, 'average': 0, 'poor': -0.1},
        'sma_5': {'excellent': 1.05, 'good': 1.02, 'average': 1.0, 'poor': 0.97},
        'sma_20': {'excellent': 1.05, 'good': 1.02, 'average': 1.0, 'poor': 0.97},
        'sma_60': {'excellent': 1.05, 'good': 1.02, 'average': 1.0, 'poor': 0.97},
        'atr_14': {'excellent': 1, 'good': 2, 'average': 4, 'poor': 8},   # 反向（波动小好）
        'kdj_k': {'excellent': 70, 'good': 60, 'average': 50, 'poor': 30},
        'kdj_d': {'excellent': 70, 'good': 60, 'average': 50, 'poor': 30},
        'kdj_j': {'excellent': 80, 'good': 65, 'average': 50, 'poor': 20},
        'cci': {'excellent': 150, 'good': 100, 'average': 0, 'poor': -100},

        # 量价因子
        'volume_ratio': {'excellent': 2.0, 'good': 1.5, 'average': 1.0, 'poor': 0.7},
        'turnover_rate': {'excellent': 10, 'good': 5, 'average': 2, 'poor': 1},
        'amount': {'excellent': 50, 'good': 20, 'average': 5, 'poor': 1},

        # 资金流因子（亿元）
        'net_inflow': {'excellent': 5, 'good': 2, 'average': 0, 'poor': -2},
        'large_inflow': {'excellent': 3, 'good': 1, 'average': 0, 'poor': -1},
        'main_inflow': {'excellent': 4, 'good': 2, 'average': 0, 'poor': -2},

        # 动量因子
        'relative_strength': {'excellent': 0.2, 'good': 0.1, 'average': 0, 'poor': -0.1},
        'momentum_1m': {'excellent': 0.15, 'good': 0.08, 'average': 0, 'poor': -0.08},
        'momentum_3m': {'excellent': 0.25, 'good': 0.12, 'average': 0, 'poor': -0.12},
        'momentum_6m': {'excellent': 0.4, 'good': 0.2, 'average': 0, 'poor': -0.2},
    }

    # 因子默认IC值（基于因子类别的典型IC，确定性）
    CATEGORY_DEFAULT_IC: Dict[str, float] = {
        'fundamental': 0.05,
        'technical': 0.04,
        'volume': 0.03,
        'money_flow': 0.04,
        'momentum': 0.06,
        'others': 0.03,
    }

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.alpha_zoo = AlphaZoo()

    def score_single_factor(self, factor_name: str, value: float) -> Tuple[float, float]:
        """
        评分单个因子（确定性）

        基于四档阈值线性插值，相同输入永远得到相同输出。

        Args:
            factor_name: 因子名称
            value: 因子值

        Returns:
            Tuple[float, float]: (分数 0-100, IC值)
        """
        direction = self.FACTOR_DIRECTION.get(factor_name, True)
        thresholds = self.FACTOR_THRESHOLDS.get(factor_name)

        if thresholds is None:
            # 未知因子：中性评分
            return 50.0, self.CATEGORY_DEFAULT_IC['others']

        if direction:
            score = self._interpolate_score(value, thresholds, reverse=False)
        else:
            score = self._interpolate_score(value, thresholds, reverse=True)

        category = self.alpha_zoo.get_factor_category(factor_name)
        ic = self.CATEGORY_DEFAULT_IC.get(category, 0.03)
        return score, ic

    @staticmethod
    def _interpolate_score(value: float, thresholds: Dict[str, float],
                           reverse: bool = False) -> float:
        """
        线性插值评分

        正向因子: value >= excellent → 100分
        反向因子: value <= excellent → 100分（值越小越好）
        """
        if reverse:
            # 反向因子：值越小分数越高
            if value <= thresholds['excellent']:
                return 100.0
            elif value <= thresholds['good']:
                span = thresholds['good'] - thresholds['excellent']
                ratio = (value - thresholds['excellent']) / span if span > 0 else 0
                return 100.0 - 20.0 * ratio
            elif value <= thresholds['average']:
                span = thresholds['average'] - thresholds['good']
                ratio = (value - thresholds['good']) / span if span > 0 else 0
                return 80.0 - 20.0 * ratio
            elif value <= thresholds['poor']:
                span = thresholds['poor'] - thresholds['average']
                ratio = (value - thresholds['average']) / span if span > 0 else 0
                return 60.0 - 30.0 * ratio
            else:
                # 超出poor档，继续递减但下限为0
                excess = value - thresholds['poor']
                return max(0.0, 30.0 - excess * 5.0)
        else:
            # 正向因子：值越大分数越高
            if value >= thresholds['excellent']:
                return 100.0
            elif value >= thresholds['good']:
                span = thresholds['excellent'] - thresholds['good']
                ratio = (value - thresholds['good']) / span if span > 0 else 0
                return 80.0 + 20.0 * ratio
            elif value >= thresholds['average']:
                span = thresholds['good'] - thresholds['average']
                ratio = (value - thresholds['average']) / span if span > 0 else 0
                return 60.0 + 20.0 * ratio
            elif value >= thresholds['poor']:
                span = thresholds['average'] - thresholds['poor']
                ratio = (value - thresholds['poor']) / span if span > 0 else 0
                return 30.0 + 30.0 * ratio
            else:
                # 低于poor档，继续递减但下限为0
                deficit = thresholds['poor'] - value
                return max(0.0, 30.0 - deficit * 5.0)

    def calculate_icir_weights(self, factor_scores: List[Tuple[float, float]]) -> List[float]:
        """基于ICIR计算因子权重"""
        if not factor_scores:
            return []

        total_icir = 0.0
        icir_values = []

        for score, ic in factor_scores:
            if abs(ic) < 0.01:
                icir = 0.0
            else:
                icir = ic / np.sqrt(max(1 - ic ** 2, 1e-9))
            icir_values.append(icir)
            total_icir += abs(icir)

        if total_icir > 0:
            return [abs(icir) / total_icir for icir in icir_values]
        return [1.0 / len(factor_scores) for _ in factor_scores]


class MultiFactorScorer:
    """多因子综合评分器

    v2.1 修复:
    - 综合评分公式权重与配置一致（30/25/20/15/10）
    - news_score 作为参数传入，不再硬编码70分
    - 移除 ai_score 重复计算
    """

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.scoring_config = self.config.scoring
        self.factor_scorer = FactorScorer(config)

    def score_stock(self, stock_code: str, stock_name: str,
                    financial: FinancialMetrics, technical: TechnicalIndicators,
                    market_score: float = 50.0, ai_score: float = 50.0,
                    news_score: float = 50.0,
                    current_price: float = 20.0) -> StockScore:
        """
        评分单只股票

        Args:
            stock_code: 股票代码
            stock_name: 股票名称
            financial: 财务指标
            technical: 技术指标
            market_score: 市场得分（0-100）
            ai_score: AI预测得分（0-100）
            news_score: 消息面得分（0-100）
            current_price: 当前价格（用于计算交易参数）

        Returns:
            StockScore: 综合评分结果
        """
        # 评分因子
        financial_scores = self._score_financial_factors(financial)
        technical_scores = self._score_technical_factors(technical)

        # 计算各维度得分
        fundamental_score = self._calculate_fundamental_score(financial_scores)
        technical_score = self._calculate_technical_score(technical_scores)

        # 综合评分（权重来自配置，总和=1.0）
        total_score = (
            self.scoring_config.fundamental_weight * fundamental_score +
            self.scoring_config.technical_weight * technical_score +
            self.scoring_config.news_weight * news_score +
            self.scoring_config.market_weight * market_score +
            self.scoring_config.ai_prediction_weight * ai_score
        )

        # 确定信号
        signal = self._determine_signal(total_score, ai_score)

        # 计算置信度
        confidence = self._calculate_confidence(
            financial_scores, technical_scores, fundamental_score, technical_score
        )

        # 计算交易参数
        entry_price, stop_loss_price, take_profit_price = self._calculate_trade_params(
            current_price, signal
        )

        # 生成分析摘要
        analysis_summary = self._generate_analysis_summary(
            financial, technical, signal, total_score
        )

        # 生成投资理由
        investment_rationale = self._generate_investment_rationale(
            financial, technical, signal
        )

        return StockScore(
            stock_code=stock_code,
            stock_name=stock_name,
            fundamental_score=fundamental_score,
            technical_score=technical_score,
            news_score=news_score,
            market_score=market_score,
            ai_prediction_score=ai_score,
            total_score=total_score,
            signal=signal,
            confidence=confidence,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            analysis_summary=analysis_summary,
            investment_rationale=investment_rationale
        )

    def _score_financial_factors(self, financial: FinancialMetrics) -> List[Tuple[float, float]]:
        """评分财务因子"""
        financial_factors = {
            'roe': financial.roe,
            'roa': financial.roa,
            'net_profit_margin': financial.net_profit_margin,
            'revenue_growth_yoy': financial.revenue_growth_yoy,
            'profit_growth_yoy': financial.profit_growth_yoy,
            'pe': financial.pe,
            'pb': financial.pb,
            'dividend_yield': financial.dividend_yield,
        }

        scores = []
        for name, value in financial_factors.items():
            score, ic = self.factor_scorer.score_single_factor(name, value)
            scores.append((score, ic))

        return scores

    def _score_technical_factors(self, technical: TechnicalIndicators) -> List[Tuple[float, float]]:
        """评分技术因子"""
        technical_factors = {
            'rsi_12': technical.rsi_12,
            'macd': technical.macd,
            'volume_ratio': technical.volume_ratio,
        }

        scores = []
        for name, value in technical_factors.items():
            score, ic = self.factor_scorer.score_single_factor(name, value)
            scores.append((score, ic))

        return scores

    def _calculate_fundamental_score(self, factor_scores: List[Tuple[float, float]]) -> float:
        """计算基本面得分"""
        if not factor_scores:
            return 50.0

        weights = self.factor_scorer.calculate_icir_weights(factor_scores)
        total_weight = sum(weights)

        if total_weight == 0:
            return 50.0

        weighted_sum = sum(score * weight for (score, ic), weight in zip(factor_scores, weights))
        return min(max(weighted_sum / total_weight, 0.0), 100.0)

    def _calculate_technical_score(self, factor_scores: List[Tuple[float, float]]) -> float:
        """计算技术面得分"""
        if not factor_scores:
            return 50.0

        weights = self.factor_scorer.calculate_icir_weights(factor_scores)
        total_weight = sum(weights)

        if total_weight == 0:
            return 50.0

        weighted_sum = sum(score * weight for (score, ic), weight in zip(factor_scores, weights))
        return min(max(weighted_sum / total_weight, 0.0), 100.0)

    def _determine_signal(self, total_score: float, ai_score: float) -> SignalType:
        """确定交易信号"""
        entry_threshold = self.scoring_config.entry_threshold

        if total_score >= entry_threshold and ai_score >= 60:
            return SignalType.BUY
        elif total_score < entry_threshold - 10 or ai_score < 40:
            return SignalType.SELL
        else:
            return SignalType.HOLD

    def _calculate_confidence(self, financial_scores: List[Tuple[float, float]],
                              technical_scores: List[Tuple[float, float]],
                              fundamental_score: float, technical_score: float) -> float:
        """计算置信度"""
        confidence = 0.5
        confidence += (fundamental_score - 50) / 100 * 0.2
        confidence += (technical_score - 50) / 100 * 0.2

        if len(financial_scores) + len(technical_scores) >= 10:
            confidence += 0.1

        return min(max(confidence, 0.0), 1.0)

    def _calculate_trade_params(self, current_price: float,
                                signal: SignalType) -> Tuple[float, float, float]:
        """计算交易参数"""
        if current_price <= 0:
            current_price = 20.0

        if signal == SignalType.BUY:
            entry_price = current_price * 1.005
            stop_loss = current_price * (1 - self.scoring_config.stop_loss_pct)
            take_profit = current_price * (1 + self.scoring_config.take_profit_pct)
        elif signal == SignalType.SELL:
            entry_price = current_price * 0.995
            stop_loss = current_price * (1 + self.scoring_config.stop_loss_pct)
            take_profit = current_price * (1 - self.scoring_config.take_profit_pct)
        else:
            entry_price = current_price
            stop_loss = current_price * 0.96
            take_profit = current_price * 1.15

        return entry_price, stop_loss, take_profit

    def _generate_analysis_summary(self, financial: FinancialMetrics,
                                   technical: TechnicalIndicators,
                                   signal: SignalType, total_score: float) -> str:
        """生成分析摘要"""
        summary = f"综合评分: {total_score:.1f}/100。"

        if financial.roe > 15:
            summary += f"盈利能力强劲，ROE达{financial.roe:.1f}%；"
        elif financial.roe > 10:
            summary += f"盈利能力良好，ROE达{financial.roe:.1f}%；"
        else:
            summary += f"盈利能力一般，ROE为{financial.roe:.1f}%；"

        if signal == SignalType.BUY:
            summary += "建议买入"
        elif signal == SignalType.SELL:
            summary += "建议卖出"
        else:
            summary += "建议持有"

        return summary

    def _generate_investment_rationale(self, financial: FinancialMetrics,
                                       technical: TechnicalIndicators,
                                       signal: SignalType) -> str:
        """生成投资理由"""
        rationale = "投资理由："

        if financial.roe > 10:
            rationale += f"高净资产收益率（{financial.roe:.1f}%），体现较强的盈利能力；"

        if financial.revenue_growth_yoy > 15:
            rationale += f"营收增速{financial.revenue_growth_yoy:.1f}%，显示良好增长势头；"

        if technical.volume_ratio > 1.5:
            rationale += f"量比{technical.volume_ratio:.2f}，显示资金关注度上升；"

        if signal == SignalType.BUY:
            rationale += "技术形态良好，建议逢低吸纳。"
        elif signal == SignalType.SELL:
            rationale += "技术形态走弱，建议适时离场。"
        else:
            rationale += "技术面中性，建议持续观察。"

        return rationale


class StockPoolFilter:
    """股票池过滤器"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.scoring_config = self.config.scoring

    def filter_institutional_stocks(self, stocks: List[Dict]) -> List[Dict]:
        """过滤机构持仓股票"""
        filtered = []

        for stock in stocks:
            try:
                north_money = float(stock.get('north_money', 0))
                fund_holdings = float(stock.get('fund_holdings', 0))

                if north_money < 1.0 or fund_holdings < 5.0:
                    continue

                roe = float(stock.get('roe', 0))
                pe = float(stock.get('pe', 100))
                dividend_yield = float(stock.get('dividend_yield', 0))

                if roe <= 10 or pe >= 26 or dividend_yield <= 1.5:
                    continue

                market_cap = float(stock.get('market_cap', 0))
                if market_cap < self.scoring_config.min_market_cap:
                    continue

                filtered.append(stock)
            except (TypeError, ValueError):
                # 数据异常的股票跳过，不影响整体流程
                continue

        return filtered
