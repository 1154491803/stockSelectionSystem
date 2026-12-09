"""
行业轮动分析模块
=================

实现行业生命周期判断、行业相对强度分析、行业配置建议等功能。
"""

from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass
import pandas as pd
import numpy as np

from src.config import Config, get_config
from src.models import EconomicRegime


@dataclass
class IndustryCyclePhase:
    """行业生命周期阶段"""
    phase: str
    score: float = 0.0
    momentum: float = 0.0


class IndustryRotator:
    """行业轮动分析器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.macro_analyzer = None  # 延迟初始化
    
    def _get_macro_analyzer(self):
        """获取宏观分析器"""
        if self.macro_analyzer is None:
            from .macro_analyzer import MacroAnalyzer
            self.macro_analyzer = MacroAnalyzer(self.config)
        return self.macro_analyzer
    
    def analyze_industry_cycle(self, industry_returns: Dict[str, List[float]],
                                market_returns: List[float]) -> Dict[str, IndustryCyclePhase]:
        """分析行业生命周期阶段"""
        phases = {}
        
        for industry, returns in industry_returns.items():
            if len(returns) < 12:
                continue
            
            relative_strength = self._calculate_relative_strength(returns, market_returns)
            momentum = self._calculate_momentum(returns)
            volatility = np.std(returns[-6:]) if len(returns) >= 6 else 0.0
            
            phase = self._determine_phase(relative_strength, momentum, volatility)
            score = self._calculate_phase_score(phase, relative_strength, momentum, volatility)
            
            phases[industry] = IndustryCyclePhase(
                phase=phase,
                score=score,
                momentum=momentum
            )
        
        return phases
    
    def _calculate_relative_strength(self, industry_returns: List[float],
                                      market_returns: List[float]) -> float:
        """计算相对强度"""
        if len(industry_returns) != len(market_returns):
            return 0.0
        
        industry_cumprod = np.cumprod(1 + np.array(industry_returns))
        market_cumprod = np.cumprod(1 + np.array(market_returns))
        
        return industry_cumprod[-1] / market_cumprod[-1] - 1
    
    def _calculate_momentum(self, returns: List[float]) -> float:
        """计算动量"""
        if len(returns) < 12:
            return 0.0
        
        momentum_1m = returns[-1] if returns else 0.0
        momentum_3m = np.mean(returns[-3:]) if len(returns) >= 3 else 0.0
        momentum_6m = np.mean(returns[-6:]) if len(returns) >= 6 else 0.0
        
        return 0.2 * momentum_1m + 0.3 * momentum_3m + 0.5 * momentum_6m
    
    def _determine_phase(self, relative_strength: float, momentum: float,
                          volatility: float) -> str:
        """确定生命周期阶段"""
        if relative_strength > 0.1 and momentum > 0.05 and volatility < 0.15:
            return 'early'
        elif relative_strength > -0.05 and momentum > 0.0 and volatility < 0.2:
            return 'middle'
        elif relative_strength > -0.15 and momentum > -0.05 and volatility < 0.25:
            return 'late'
        else:
            return 'decline'
    
    def _calculate_phase_score(self, phase: str, relative_strength: float,
                                momentum: float, volatility: float) -> float:
        """计算阶段得分"""
        phase_scores = {
            'early': min(relative_strength * 100, 100),
            'middle': min(abs(momentum) * 100, 100),
            'late': max(100 - relative_strength * 100, 0),
            'decline': max(100 - momentum * 100, 0)
        }
        
        volatility_penalty = min(volatility * 200, 20)
        return max(phase_scores.get(phase, 50) - volatility_penalty, 0)
    
    def optimize_industry_weights(self, industry_scores: Dict[str, float],
                                   macro_weights: Dict[str, float],
                                   max_industries: int = 8) -> Dict[str, float]:
        """优化行业配置权重"""
        if not industry_scores:
            return {}
        
        max_score = max(industry_scores.values())
        normalized_scores = {k: v / max_score for k, v in industry_scores.items()}
        
        final_weights = {}
        for industry in set(industry_scores.keys()) | set(macro_weights.keys()):
            score = normalized_scores.get(industry, 0.5)
            macro_w = macro_weights.get(industry, 0.5)
            combined_score = 0.6 * score + 0.4 * macro_w
            final_weights[industry] = combined_score
        
        sorted_industries = sorted(final_weights.items(), 
                                   key=lambda x: x[1], reverse=True)
        top_industries = dict(sorted_industries[:max_industries])
        
        total_weight = sum(top_industries.values())
        if total_weight > 0:
            top_industries = {k: v / total_weight 
                            for k, v in top_industries.items()}
        
        return top_industries


class IndustryDataLoader:
    """行业数据加载器"""
    
    def __init__(self, config: Optional[Config] = None, seed: int = 42):
        self.config = config or get_config()
        self.rng = np.random.default_rng(seed)
    
    def load_industry_indices(self, start_date: datetime, end_date: datetime,
                               industry_codes: List[str]) -> Dict[str, pd.DataFrame]:
        """加载行业指数数据"""
        industry_data = {}
        
        for code in industry_codes:
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            prices = self.rng.normal(1000, 50, len(dates)).cumsum()
            
            industry_data[code] = pd.DataFrame({
                'date': dates,
                'close': prices,
                'volume': self.rng.normal(1000000, 200000, len(dates)),
                'return': self.rng.normal(0.002, 0.015, len(dates))
            }).set_index('date')
        
        return industry_data
