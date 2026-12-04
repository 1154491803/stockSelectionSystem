"""
数据加载模块
=============

提供股票数据、行业数据、宏观数据的加载功能。
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
import pandas as pd
import numpy as np

from src.config import Config, get_config


class DataLoader:
    """数据加载器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
    
    def load_stock_data(self, codes: List[str], days: int = 250) -> Dict[str, pd.DataFrame]:
        """加载股票数据"""
        data = {}
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        for code in codes:
            dates = pd.date_range(start=start_date, end=end_date, freq='D')
            prices = np.random.normal(20, 2, len(dates)).cumsum()
            
            data[code] = pd.DataFrame({
                'date': dates,
                'open': prices * (1 + np.random.normal(0, 0.01, len(dates))),
                'high': prices * (1 + np.random.normal(0, 0.01, len(dates))),
                'low': prices * (1 + np.random.normal(0, 0.01, len(dates))),
                'close': prices,
                'volume': np.random.normal(1000000, 200000, len(dates)),
            }).set_index('date')
        
        return data
    
    def load_sample_stocks(self, count: int = 20) -> List[Dict]:
        """加载示例股票数据"""
        stocks = []
        
        # 高质量股票
        high_quality = [
            {'code': '600519', 'name': '贵州茅台', 'industry': '食品饮料', 'market_cap': 25000, 'north_money': 500, 'fund_holdings': 12, 'roe': 30, 'pe': 35, 'pb': 8, 'dividend_yield': 1.8, 'revenue_growth_yoy': 20, 'profit_growth_yoy': 18},
            {'code': '000858', 'name': '五粮液', 'industry': '食品饮料', 'market_cap': 5000, 'north_money': 120, 'fund_holdings': 6.5, 'roe': 25, 'pe': 28, 'pb': 6, 'dividend_yield': 2.0, 'revenue_growth_yoy': 16, 'profit_growth_yoy': 14},
            {'code': '601318', 'name': '中国平安', 'industry': '非银金融', 'market_cap': 6000, 'north_money': 180, 'fund_holdings': 9, 'roe': 18, 'pe': 12, 'pb': 1.8, 'dividend_yield': 2.3, 'revenue_growth_yoy': 14, 'profit_growth_yoy': 12},
            {'code': '600036', 'name': '招商银行', 'industry': '银行', 'market_cap': 7000, 'north_money': 200, 'fund_holdings': 7.5, 'roe': 15, 'pe': 10, 'pb': 1.5, 'dividend_yield': 2.5, 'revenue_growth_yoy': 12, 'profit_growth_yoy': 11},
            {'code': '600276', 'name': '恒瑞医药', 'industry': '医药生物', 'market_cap': 3500, 'north_money': 100, 'fund_holdings': 8, 'roe': 17, 'pe': 60, 'pb': 9, 'dividend_yield': 1.2, 'revenue_growth_yoy': 15, 'profit_growth_yoy': 13},
            {'code': '600085', 'name': '同仁堂', 'industry': '医药生物', 'market_cap': 1000, 'north_money': 50, 'fund_holdings': 6, 'roe': 14, 'pe': 30, 'pb': 5, 'dividend_yield': 2.0, 'revenue_growth_yoy': 10, 'profit_growth_yoy': 9},
            {'code': '600887', 'name': '伊利股份', 'industry': '食品饮料', 'market_cap': 2200, 'north_money': 80, 'fund_holdings': 7, 'roe': 16, 'pe': 22, 'pb': 4, 'dividend_yield': 2.2, 'revenue_growth_yoy': 11, 'profit_growth_yoy': 10},
            {'code': '000651', 'name': '格力电器', 'industry': '家电', 'market_cap': 2000, 'north_money': 60, 'fund_holdings': 5.5, 'roe': 18, 'pe': 9, 'pb': 1.2, 'dividend_yield': 5.0, 'revenue_growth_yoy': 8, 'profit_growth_yoy': 7},
        ]
        
        for stock in high_quality[:count]:
            stocks.append({
                **stock,
                'technical': {
                    'rsi_12': np.random.uniform(40, 70),
                    'macd': np.random.uniform(-0.1, 0.3),
                    'sma_5': stock.get('current_price', 20) * np.random.uniform(0.95, 1.05),
                    'sma_20': stock.get('current_price', 20) * np.random.uniform(0.95, 1.05),
                    'volume_ratio': np.random.uniform(0.8, 1.5),
                }
            })
        
        return stocks
