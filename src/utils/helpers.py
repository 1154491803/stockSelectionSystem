"""
工具模块
=========

提供常用的工具函数。
"""

from datetime import datetime
from typing import List, Dict, Any


def format_price(price: float, decimals: int = 2) -> str:
    """格式化价格"""
    return f"¥{price:.{decimals}f}"


def format_percent(value: float, decimals: int = 2) -> str:
    """格式化百分比"""
    return f"{value:.{decimals}%}"


def calculate_moving_average(prices: List[float], window: int) -> float:
    """计算移动平均"""
    if len(prices) < window:
        return sum(prices) / len(prices)
    return sum(prices[-window:]) / window


def calculate_std(values: List[float]) -> float:
    """计算标准差"""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return variance ** 0.5


def safe_divide(a: float, b: float, default: float = 0.0) -> float:
    """安全除法"""
    if b == 0:
        return default
    return a / b


def normalize(values: List[float]) -> List[float]:
    """归一化到0-1区间"""
    if not values:
        return []
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [0.5] * len(values)
    return [(v - min_val) / (max_val - min_val) for v in values]


def rank_values(values: List[float]) -> List[int]:
    """计算排名（更大的值排名更高）"""
    if not values:
        return []
    sorted_indices = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0] * len(values)
    for rank, idx in enumerate(sorted_indices):
        ranks[idx] = rank + 1
    return ranks
