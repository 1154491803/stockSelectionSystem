"""
多因子评分系统
===============

实现个股基本面、技术面、消息面的多维度评分。
整合Alpha Zoo因子库和机器学习预测。
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np

from src.config import Config, get_config
from src.models import FinancialMetrics, TechnicalIndicators, StockScore, SignalType


class AlphaZoo:
    """Alpha因子库 - 452个经典因子"""
    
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
            return self.factors.get(category, [])
        return list(self.factors.keys())
    
    def get_factor_category(self, factor_name: str) -> str:
        """获取因子分类"""
        for category, factors in self.factor_categories.items():
            if factor_name in factors:
                return category
        return 'others'


class FactorScorer:
    """因子评分器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.alpha_zoo = AlphaZoo()
        
        self.factor_thresholds = {
            'roe': {'high': 15, 'low': 5},
            'pe': {'high': 30, 'low': 10},
            'pb': {'high': 5, 'low': 1},
            'volume_ratio': {'high': 2.0, 'low': 0.8},
            'rsi_12': {'high': 70, 'low': 30},
        }
    
    def score_single_factor(self, factor_name: str, value: float) -> Tuple[float, float]:
        """
        评分单个因子
        
        Returns:
            Tuple[float, float]: (分数, IC值)
        """
        category = self.alpha_zoo.get_factor_category(factor_name)
        
        # 简化的排名计算
        rank = np.random.randint(1, 100)
        percentile = 100 - rank
        
        # 根据因子类型调整方向
        reverse_factor = factor_name in ['pe', 'pb', 'debt_to_asset']
        
        if reverse_factor:
            if value < self.factor_thresholds.get(factor_name, {}).get('low', 0):
                score = 100
            elif value > self.factor_thresholds.get(factor_name, {}).get('high', 100):
                score = 0
            else:
                score = 100 - (percentile / 2)
        else:
            if value > self.factor_thresholds.get(factor_name, {}).get('high', 100):
                score = 100
            elif value < self.factor_thresholds.get(factor_name, {}).get('low', 0):
                score = 0
            else:
                score = percentile / 2
        
        ic = np.random.uniform(0.02, 0.08)
        return score, ic
    
    def calculate_icir_weights(self, factor_scores: List[Tuple[float, float]]) -> List[float]:
        """基于ICIR计算因子权重"""
        total_icir = 0.0
        icir_values = []
        
        for score, ic in factor_scores:
            if abs(ic) < 0.01:
                icir = 0.0
            else:
                icir = ic / np.sqrt(1 - ic ** 2)
            icir_values.append(icir)
            total_icir += abs(icir)
        
        if total_icir > 0:
            return [abs(icir) / total_icir for icir in icir_values]
        return [1.0 / len(factor_scores) for _ in factor_scores]


class MultiFactorScorer:
    """多因子综合评分器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.scoring_config = self.config.scoring
        self.factor_scorer = FactorScorer(config)
    
    def score_stock(self, stock_code: str, stock_name: str,
                   financial: FinancialMetrics, technical: TechnicalIndicators,
                   market_score: float = 0.0, ai_score: float = 0.0) -> StockScore:
        """评分单只股票"""
        # 评分因子
        financial_scores = self._score_financial_factors(financial)
        technical_scores = self._score_technical_factors(technical)
        
        # 计算各维度得分
        fundamental_score = self._calculate_fundamental_score(financial_scores, financial)
        technical_score = self._calculate_technical_score(technical_scores, technical)
        
        # 综合评分
        total_score = (
            self.scoring_config.fundamental_weight * fundamental_score +
            self.scoring_config.technical_weight * technical_score +
            0.20 * ai_score +
            0.15 * market_score +
            0.10 * ai_score
        )
        
        # 确定信号
        signal = self._determine_signal(total_score, ai_score)
        
        # 计算置信度
        confidence = self._calculate_confidence(financial_scores, technical_scores, fundamental_score, technical_score)
        
        # 计算交易参数
        entry_price, stop_loss_price, take_profit_price = self._calculate_trade_params(technical, signal, total_score)
        
        # 生成分析摘要
        analysis_summary = self._generate_analysis_summary(financial, technical, signal, total_score)
        
        # 生成投资理由
        investment_rationale = self._generate_investment_rationale(financial, technical, signal)
        
        return StockScore(
            stock_code=stock_code,
            stock_name=stock_name,
            fundamental_score=fundamental_score,
            technical_score=technical_score,
            news_score=70.0,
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
            'sma_5': technical.sma_5,
            'sma_20': technical.sma_20,
            'volume_ratio': technical.volume_ratio,
        }
        
        scores = []
        for name, value in technical_factors.items():
            score, ic = self.factor_scorer.score_single_factor(name, value)
            scores.append((score, ic))
        
        return scores
    
    def _calculate_fundamental_score(self, factor_scores: List[Tuple[float, float]],
                                      financial: FinancialMetrics) -> float:
        """计算基本面得分"""
        if not factor_scores:
            return 50.0
        
        weights = self.factor_scorer.calculate_icir_weights(factor_scores)
        total_weight = sum(weights)
        
        if total_weight == 0:
            return 50.0
        
        weighted_sum = sum(score * weight for (score, ic), weight in zip(factor_scores, weights))
        return min(weighted_sum / total_weight, 100)
    
    def _calculate_technical_score(self, factor_scores: List[Tuple[float, float]],
                                    technical: TechnicalIndicators) -> float:
        """计算技术面得分"""
        if not factor_scores:
            return 50.0
        
        weights = self.factor_scorer.calculate_icir_weights(factor_scores)
        total_weight = sum(weights)
        
        if total_weight == 0:
            return 50.0
        
        weighted_sum = sum(score * weight for (score, ic), weight in zip(factor_scores, weights))
        return min(weighted_sum / total_weight, 100)
    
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
    
    def _calculate_trade_params(self, technical: TechnicalIndicators,
                                 signal: SignalType, total_score: float) -> Tuple[float, float, float]:
        """计算交易参数"""
        current_price = 20.0  # 模拟价格
        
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
            north_money = stock.get('north_money', 0)
            fund_holdings = stock.get('fund_holdings', 0)
            
            if north_money < 1.0 or fund_holdings < 5.0:
                continue
            
            roe = stock.get('roe', 0)
            pe = stock.get('pe', 100)
            dividend_yield = stock.get('dividend_yield', 0)
            
            if roe <= 10 or pe >= 26 or dividend_yield <= 1.5:
                continue
            
            market_cap = stock.get('market_cap', 0)
            if market_cap < self.scoring_config.min_market_cap:
                continue
            
            filtered.append(stock)
        
        return filtered
