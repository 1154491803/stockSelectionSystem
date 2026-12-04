"""
股票智能选择系统
=================

一个基于多层次分析架构的智能股票筛选系统。
"""

__version__ = "2.0.0"
__author__ = "Stock Selection System Team"

from .config import Config
from .core.macro_analyzer import MacroAnalyzer
from .core.industry_rotator import IndustryRotator
from .core.multi_factor_scorer import MultiFactorScorer
from .core.ai_analyzer import AIAnalyzer
from .core.portfolio_optimizer import PortfolioOptimizer
from .data.loader import DataLoader
from .services.scheduler import Scheduler

__all__ = [
    'Config',
    'MacroAnalyzer',
    'IndustryRotator',
    'MultiFactorScorer',
    'AIAnalyzer',
    'PortfolioOptimizer',
    'DataLoader',
    'Scheduler',
]
