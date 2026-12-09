"""
宏观分析模块
=============

实现市场周期识别、行业配置权重计算等功能。
基于Merrill Lynch投资时钟和行业动量分析。
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
import numpy as np
from enum import Enum

from src.config import Config, get_config
from src.models import MarketRegime, EconomicRegime, MacroIndicator, RegimeClassification


class MacroAnalyzer:
    """宏观分析器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.macro_config = self.config.macro
        
        self.sector_weights = {
            EconomicRegime.RECOVERY: {
                '电子': 0.20, '计算机': 0.18, '通信': 0.15, '机械': 0.12, 
                '汽车': 0.10, '家电': 0.10, '商贸零售': 0.08, '非银金融': 0.07
            },
            EconomicRegime.OVERHEATING: {
                '煤炭': 0.25, '石油石化': 0.20, '基础化工': 0.18, 
                '钢铁': 0.12, '有色金属': 0.10, '建筑材料': 0.08,
                '工业金属': 0.07
            },
            EconomicRegime.STAGFLATION: {
                '公用事业': 0.25, '食品饮料': 0.25, '医药生物': 0.20,
                '电力设备': 0.10, '环保': 0.05, '银行': 0.08, '公路': 0.07
            },
            EconomicRegime.RECESSION: {
                '公用事业': 0.30, '食品饮料': 0.25, '医药生物': 0.20,
                '银行': 0.10, '公路': 0.08, '房地产': 0.05, '保险': 0.02
            }
        }
    
    def classify_regime(self, cpi_yoy: float, pmi: float, 
                        m1_growth: float, m2_growth: float) -> RegimeClassification:
        """分类经济周期阶段"""
        cpi_trend = 'down' if m1_growth < m2_growth else 'up'
        pmi_level = 'high' if pmi > self.macro_config.pmi_threshold else 'low'
        
        if cpi_trend == 'down' and pmi_level == 'high':
            regime = EconomicRegime.RECOVERY
        elif cpi_trend == 'up' and pmi_level == 'high':
            regime = EconomicRegime.OVERHEATING
        elif cpi_trend == 'up' and pmi_level == 'low':
            regime = EconomicRegime.STAGFLATION
        else:
            regime = EconomicRegime.RECESSION
        
        confidence = self._calculate_confidence(cpi_yoy, pmi, m1_growth, m2_growth)
        regime_weight = self._get_regime_weight(regime)
        
        return RegimeClassification(
            regime=regime,
            probability=confidence,
            confidence=confidence,
            regime_weight=regime_weight
        )
    
    def _calculate_confidence(self, cpi_yoy: float, pmi: float,
                              m1_growth: float, m2_growth: float) -> float:
        """计算分类置信度"""
        confidence = 0.5
        pmi_distance = abs(pmi - 50.0)
        confidence += min(pmi_distance / 50.0 * 0.2, 0.2)
        cpi_diff = abs(m1_growth - m2_growth)
        confidence += min(cpi_diff / 0.1 * 0.2, 0.2)
        if (pmi > 50 and m1_growth > m2_growth) or (pmi < 50 and m1_growth < m2_growth):
            confidence += 0.1
        return min(confidence, 1.0)
    
    def _get_regime_weight(self, regime: EconomicRegime) -> float:
        """获取周期权重"""
        weights = {
            EconomicRegime.RECOVERY: 1.0,
            EconomicRegime.OVERHEATING: 0.9,
            EconomicRegime.STAGFLATION: 0.8,
            EconomicRegime.RECESSION: 0.7
        }
        return weights.get(regime, 0.8)
    
    def calculate_industry_weights(self, regime: EconomicRegime,
                                    industry_momentum: Dict[str, float],
                                    top_n: int = 8) -> Dict[str, float]:
        """计算行业配置权重"""
        period_weights = self.sector_weights.get(regime, {})
        
        total_momentum = sum(abs(v) for v in industry_momentum.values())
        if total_momentum > 0:
            momentum_weights = {k: abs(v) / total_momentum 
                              for k, v in industry_momentum.items()}
        else:
            momentum_weights = {k: 1.0 / len(industry_momentum) 
                              for k in industry_momentum.keys()}
        
        final_weights = {}
        all_industries = set(period_weights.keys()) | set(momentum_weights.keys())
        
        for industry in all_industries:
            macro_w = period_weights.get(industry, 0.0)
            mom_w = momentum_weights.get(industry, 0.0)
            final_w = (self.macro_config.macro_weight * macro_w + 
                      (1 - self.macro_config.macro_weight) * mom_w)
            if final_w > 0:
                final_weights[industry] = final_w
        
        total_weight = sum(final_weights.values())
        if total_weight > 0:
            final_weights = {k: v / total_weight 
                           for k, v in final_weights.items()}
        
        sorted_industries = sorted(final_weights.items(), 
                                   key=lambda x: x[1], reverse=True)
        return dict(sorted_industries[:top_n])
    
    def analyze_market_condition(self, macro_indicators: List[MacroIndicator],
                                  industry_returns: Dict[str, List[float]]) -> Dict:
        """分析市场状况"""
        if not macro_indicators:
            return {}
        
        latest = macro_indicators[-1]
        regime = self.classify_regime(
            cpi_yoy=latest.cpi_yoy,
            pmi=latest.pmi,
            m1_growth=latest.m1_growth,
            m2_growth=latest.m2_growth
        )
        
        industry_momentum = {}
        for industry, returns in industry_returns.items():
            if len(returns) >= 12:
                momentum = 0.0
                weights = [0.4, 0.3, 0.2, 0.1]
                for i, weight in enumerate(weights[:len(returns)]):
                    momentum += weight * returns[i]
                industry_momentum[industry] = momentum
        
        industry_weights = self.calculate_industry_weights(
            regime.regime, industry_momentum
        )
        
        return {
            'regime': regime,
            'industry_momentum': industry_momentum,
            'industry_weights': industry_weights,
            'latest_indicator': latest
        }
    
    def get_market_regime(self, regime: EconomicRegime) -> MarketRegime:
        """将经济周期转换为市场状态"""
        mapping = {
            EconomicRegime.RECOVERY: MarketRegime.BULL,
            EconomicRegime.OVERHEATING: MarketRegime.HIGH_VOLATILITY,
            EconomicRegime.STAGFLATION: MarketRegime.SIDESWAY,
            EconomicRegime.RECESSION: MarketRegime.BEAR
        }
        return mapping.get(regime, MarketRegime.SIDESWAY)


class MacroDataLoader:
    """宏观数据加载器"""
    
    def __init__(self, config: Optional[Config] = None, seed: int = 42):
        self.config = config or get_config()
        self.rng = np.random.default_rng(seed)
    
    def get_macro_indicators(self, start_date: datetime, end_date: datetime) -> List[MacroIndicator]:
        """获取宏观指标序列"""
        # 模拟数据 - 实际应从数据库或API获取
        dates = pd.date_range(start=start_date, end=end_date, freq='ME')
        
        indicators = []
        for date in dates:
            # 使用固定种子的确定性模拟数据
            cpi_yoy = self.rng.normal(2.5, 0.5)
            pmi = self.rng.normal(50, 3)
            m1_growth = self.rng.normal(8, 2)
            m2_growth = self.rng.normal(10, 2)
            
            indicator = MacroIndicator(
                date=date,
                cpi_yoy=cpi_yoy,
                pmi=pmi,
                m1_growth=m1_growth,
                m2_growth=m2_growth
            )
            indicators.append(indicator)
        
        return indicators
