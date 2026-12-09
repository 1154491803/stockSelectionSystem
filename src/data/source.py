"""
数据源模块
===========

提供真实数据源接入能力。

v2.1 新增:
- DataSourceBase: 数据源抽象基类
- AkshareSource: akshare数据源（A股真实数据）
- SimulatedSource: 模拟数据源（离线测试用）
- 数据源工厂函数
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

from src.config import Config, get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataSourceBase(ABC):
    """数据源抽象基类"""

    @abstractmethod
    def get_stock_list(self) -> List[Dict[str, Any]]:
        """获取股票列表"""
        pass

    @abstractmethod
    def get_daily_data(self, code: str, start_date: datetime,
                       end_date: datetime) -> pd.DataFrame:
        """获取日K数据"""
        pass

    @abstractmethod
    def get_financial_data(self, code: str) -> Dict[str, float]:
        """获取财务数据"""
        pass

    @abstractmethod
    def get_realtime_quote(self, code: str) -> Dict[str, Any]:
        """获取实时行情"""
        pass


class AkshareSource(DataSourceBase):
    """akshare数据源（A股真实数据）

    依赖: pip install akshare

    注意: akshare接口可能变化，如遇错误请更新akshare版本。
    """

    def __init__(self):
        self._ak = None
        self._init_akshare()

    def _init_akshare(self):
        """初始化akshare"""
        try:
            import akshare as ak
            self._ak = ak
            logger.info("akshare数据源初始化成功")
        except ImportError:
            logger.warning("akshare未安装，无法使用真实数据源。"
                           "请运行: pip install akshare")
        except Exception as e:
            logger.error(f"akshare初始化失败: {e}")

    @property
    def available(self) -> bool:
        """数据源是否可用"""
        return self._ak is not None

    def get_stock_list(self) -> List[Dict[str, Any]]:
        """获取A股股票列表"""
        if not self.available:
            return []

        try:
            df = self._ak.stock_zh_a_spot_em()
            stocks = []
            for _, row in df.iterrows():
                stocks.append({
                    'code': str(row.get('代码', '')),
                    'name': str(row.get('名称', '')),
                    'price': float(row.get('最新价', 0)),
                    'change_pct': float(row.get('涨跌幅', 0)),
                    'volume': float(row.get('成交量', 0)),
                    'amount': float(row.get('成交额', 0)),
                    'market_cap': float(row.get('总市值', 0)) / 1e8,  # 转换为亿元
                    'pe': float(row.get('市盈率-动态', 0)),
                    'pb': float(row.get('市净率', 0)),
                    'turnover_rate': float(row.get('换手率', 0)),
                })
            logger.info(f"获取股票列表成功: {len(stocks)}只")
            return stocks
        except Exception as e:
            logger.error(f"获取股票列表失败: {e}")
            return []

    def get_daily_data(self, code: str, start_date: datetime,
                       end_date: datetime) -> pd.DataFrame:
        """获取日K数据"""
        if not self.available:
            return pd.DataFrame()

        try:
            symbol = code.zfill(6)
            df = self._ak.stock_zh_a_hist(
                symbol=symbol,
                period='daily',
                start_date=start_date.strftime('%Y%m%d'),
                end_date=end_date.strftime('%Y%m%d'),
                adjust='qfq'  # 前复权
            )

            if df.empty:
                return pd.DataFrame()

            # 标准化列名
            df = df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume',
                '成交额': 'amount',
                '换手率': 'turnover_rate',
            })

            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')

            logger.debug(f"获取 {code} 日K数据: {len(df)}条")
            return df

        except Exception as e:
            logger.error(f"获取 {code} 日K数据失败: {e}")
            return pd.DataFrame()

    def get_financial_data(self, code: str) -> Dict[str, float]:
        """获取财务数据"""
        if not self.available:
            return {}

        try:
            symbol = code.zfill(6)
            # 获取财务指标
            df = self._ak.stock_financial_abstract_ths(symbol=symbol, indicator='按报告期')

            if df.empty:
                return {}

            latest = df.iloc[0]
            return {
                'roe': float(latest.get('净资产收益率', 0)),
                'net_profit_margin': float(latest.get('销售净利率', 0)),
                'gross_margin': float(latest.get('销售毛利率', 0)),
                'revenue_growth_yoy': float(latest.get('营业总收入同比增长率', 0)),
                'profit_growth_yoy': float(latest.get('净利润同比增长率', 0)),
                'debt_to_asset': float(latest.get('资产负债率', 0)),
                'current_ratio': float(latest.get('流动比率', 0)),
            }

        except Exception as e:
            logger.error(f"获取 {code} 财务数据失败: {e}")
            return {}

    def get_realtime_quote(self, code: str) -> Dict[str, Any]:
        """获取实时行情"""
        if not self.available:
            return {}

        try:
            symbol = code.zfill(6)
            df = self._ak.stock_zh_a_spot_em()
            row = df[df['代码'] == symbol]

            if row.empty:
                return {}

            row = row.iloc[0]
            return {
                'code': code,
                'name': str(row.get('名称', '')),
                'price': float(row.get('最新价', 0)),
                'change_pct': float(row.get('涨跌幅', 0)),
                'volume': float(row.get('成交量', 0)),
                'amount': float(row.get('成交额', 0)),
                'high': float(row.get('最高', 0)),
                'low': float(row.get('最低', 0)),
                'open': float(row.get('今开', 0)),
                'prev_close': float(row.get('昨收', 0)),
            }

        except Exception as e:
            logger.error(f"获取 {code} 实时行情失败: {e}")
            return {}

    def get_north_money_flow(self, code: str) -> float:
        """获取北向资金持仓（亿元）"""
        if not self.available:
            return 0.0

        try:
            df = self._ak.stock_hk_gs_hold_analysis_em(
                symbol=code.zfill(6),
                indicator='当日增幅'
            )
            if df.empty:
                return 0.0
            return float(df.iloc[0].get(' holding amount', 0))
        except Exception:
            return 0.0


class SimulatedSource(DataSourceBase):
    """模拟数据源（离线测试用）

    使用确定性随机数生成器（固定种子），确保可复现。
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self._stock_cache: Dict[str, pd.DataFrame] = {}

    def get_stock_list(self) -> List[Dict[str, Any]]:
        """生成模拟股票列表（含中国国情信号数据）"""
        stocks = [
            {'code': '600519', 'name': '贵州茅台', 'industry': '食品饮料',
             'market_cap': 25000, 'north_money': 500, 'fund_holdings': 12,
             'roe': 30, 'pe': 35, 'pb': 8, 'dividend_yield': 1.8,
             'revenue_growth_yoy': 20, 'profit_growth_yoy': 18,
             'debt_to_asset': 20, 'current_ratio': 5,
             # 中国国情信号数据
             'north_inflow_5d': 45.0, 'north_inflow_20d': 120.0,
             'margin_change_5d': 12.0, 'margin_balance': 800.0,
             'goodwill_ratio': 0.5, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '000858', 'name': '五粮液', 'industry': '食品饮料',
             'market_cap': 5000, 'north_money': 120, 'fund_holdings': 6.5,
             'roe': 25, 'pe': 28, 'pb': 6, 'dividend_yield': 2.0,
             'revenue_growth_yoy': 16, 'profit_growth_yoy': 14,
             'debt_to_asset': 25, 'current_ratio': 4,
             'north_inflow_5d': 18.0, 'north_inflow_20d': 55.0,
             'margin_change_5d': 5.0, 'margin_balance': 350.0,
             'goodwill_ratio': 0.2, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '601318', 'name': '中国平安', 'industry': '非银金融',
             'market_cap': 6000, 'north_money': 180, 'fund_holdings': 9,
             'roe': 18, 'pe': 12, 'pb': 1.8, 'dividend_yield': 2.3,
             'revenue_growth_yoy': 14, 'profit_growth_yoy': 12,
             'debt_to_asset': 88, 'current_ratio': 1.4,
             'north_inflow_5d': 32.0, 'north_inflow_20d': 95.0,
             'margin_change_5d': 8.0, 'margin_balance': 620.0,
             'goodwill_ratio': 2.0, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '600036', 'name': '招商银行', 'industry': '银行',
             'market_cap': 7000, 'north_money': 200, 'fund_holdings': 7.5,
             'roe': 15, 'pe': 10, 'pb': 1.5, 'dividend_yield': 2.5,
             'revenue_growth_yoy': 12, 'profit_growth_yoy': 11,
             'debt_to_asset': 92, 'current_ratio': 1.3,
             'north_inflow_5d': 28.0, 'north_inflow_20d': 88.0,
             'margin_change_5d': 6.0, 'margin_balance': 480.0,
             'goodwill_ratio': 0.1, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '600276', 'name': '恒瑞医药', 'industry': '医药生物',
             'market_cap': 3500, 'north_money': 100, 'fund_holdings': 8,
             'roe': 17, 'pe': 60, 'pb': 9, 'dividend_yield': 1.2,
             'revenue_growth_yoy': 15, 'profit_growth_yoy': 13,
             'debt_to_asset': 15, 'current_ratio': 6,
             'north_inflow_5d': 15.0, 'north_inflow_20d': 42.0,
             'margin_change_5d': 3.0, 'margin_balance': 280.0,
             'goodwill_ratio': 8.0, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '600887', 'name': '伊利股份', 'industry': '食品饮料',
             'market_cap': 2200, 'north_money': 80, 'fund_holdings': 7,
             'roe': 16, 'pe': 22, 'pb': 4, 'dividend_yield': 2.2,
             'revenue_growth_yoy': 11, 'profit_growth_yoy': 10,
             'debt_to_asset': 45, 'current_ratio': 3,
             'north_inflow_5d': 8.0, 'north_inflow_20d': 25.0,
             'margin_change_5d': 2.0, 'margin_balance': 150.0,
             'goodwill_ratio': 12.0, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '000651', 'name': '格力电器', 'industry': '家用电器',
             'market_cap': 2000, 'north_money': 60, 'fund_holdings': 5.5,
             'roe': 18, 'pe': 9, 'pb': 1.2, 'dividend_yield': 5.0,
             'revenue_growth_yoy': 8, 'profit_growth_yoy': 7,
             'debt_to_asset': 40, 'current_ratio': 2.5,
             'north_inflow_5d': -5.0, 'north_inflow_20d': 15.0,
             'margin_change_5d': -2.0, 'margin_balance': 120.0,
             'goodwill_ratio': 1.0, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            {'code': '601398', 'name': '工商银行', 'industry': '银行',
             'market_cap': 16000, 'north_money': 300, 'fund_holdings': 10,
             'roe': 11, 'pe': 5, 'pb': 0.6, 'dividend_yield': 6.0,
             'revenue_growth_yoy': 3, 'profit_growth_yoy': 2,
             'debt_to_asset': 92, 'current_ratio': 1.1,
             'north_inflow_5d': 55.0, 'north_inflow_20d': 180.0,
             'margin_change_5d': 10.0, 'margin_balance': 700.0,
             'goodwill_ratio': 0.0, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            # 高商誉风险示例股（触发中国特有风险标记）
            {'code': '300124', 'name': '汇川技术', 'industry': '电力设备',
             'market_cap': 1800, 'north_money': 90, 'fund_holdings': 6,
             'roe': 20, 'pe': 35, 'pb': 5, 'dividend_yield': 0.8,
             'revenue_growth_yoy': 25, 'profit_growth_yoy': 22,
             'debt_to_asset': 50, 'current_ratio': 2.0,
             'north_inflow_5d': 20.0, 'north_inflow_20d': 60.0,
             'margin_change_5d': 15.0, 'margin_balance': 300.0,
             'goodwill_ratio': 35.0, 'pledge_ratio': 0.0,
             'sell_plan': False, 'is_st': False},
            # 减持计划示例股（触发利空信号）
            {'code': '600585', 'name': '海螺水泥', 'industry': '建筑材料',
             'market_cap': 1600, 'north_money': 40, 'fund_holdings': 4,
             'roe': 12, 'pe': 11, 'pb': 0.9, 'dividend_yield': 3.5,
             'revenue_growth_yoy': 5, 'profit_growth_yoy': 4,
             'debt_to_asset': 30, 'current_ratio': 1.8,
             'north_inflow_5d': -12.0, 'north_inflow_20d': -30.0,
             'margin_change_5d': -8.0, 'margin_balance': 90.0,
             'goodwill_ratio': 0.5, 'pledge_ratio': 0.0,
             'sell_plan': True, 'is_st': False},
        ]
        return stocks

    def get_daily_data(self, code: str, start_date: datetime,
                       end_date: datetime) -> pd.DataFrame:
        """生成模拟日K数据（确定性）"""
        if code in self._stock_cache:
            cached = self._stock_cache[code]
            mask = (cached.index >= start_date) & (cached.index <= end_date)
            return cached[mask]

        # 生成确定性价格序列
        dates = pd.date_range(start=start_date, end=end_date, freq='B')  # 工作日
        n = len(dates)

        # 使用code的确定性哈希作为种子（避免Python hash随机化）
        import hashlib
        code_hash = int(hashlib.md5(code.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(code_hash)

        # 几何布朗运动模拟价格
        base_price = {'600519': 1800, '000858': 150, '601318': 50,
                      '600036': 35, '600276': 45, '600887': 30,
                      '000651': 35, '601398': 5.5,
                      '300124': 55, '600585': 22}.get(code, 20)

        returns = rng.normal(0.0003, 0.015, n)
        prices = base_price * np.cumprod(1 + returns)

        df = pd.DataFrame({
            'open': prices * (1 + rng.normal(0, 0.005, n)),
            'high': prices * (1 + abs(rng.normal(0, 0.01, n))),
            'low': prices * (1 - abs(rng.normal(0, 0.01, n))),
            'close': prices,
            'volume': rng.integers(500000, 2000000, n).astype(float),
            'amount': prices * rng.integers(500000, 2000000, n),
        }, index=dates)

        self._stock_cache[code] = df
        return df

    def get_financial_data(self, code: str) -> Dict[str, float]:
        """从股票列表获取财务数据"""
        for stock in self.get_stock_list():
            if stock['code'] == code:
                return {
                    'roe': stock.get('roe', 0),
                    'pe': stock.get('pe', 0),
                    'pb': stock.get('pb', 0),
                    'dividend_yield': stock.get('dividend_yield', 0),
                    'revenue_growth_yoy': stock.get('revenue_growth_yoy', 0),
                    'profit_growth_yoy': stock.get('profit_growth_yoy', 0),
                    'debt_to_asset': stock.get('debt_to_asset', 0),
                    'current_ratio': stock.get('current_ratio', 0),
                }
        return {}

    def get_realtime_quote(self, code: str) -> Dict[str, Any]:
        """生成模拟实时行情"""
        df = self.get_daily_data(code, datetime.now() - timedelta(days=5), datetime.now())
        if df.empty:
            return {}

        latest = df.iloc[-1]
        return {
            'code': code,
            'price': float(latest['close']),
            'volume': float(latest['volume']),
        }


def create_data_source(source_type: str = 'simulated', **kwargs) -> DataSourceBase:
    """
    数据源工厂函数

    Args:
        source_type: 'akshare' 或 'simulated'
        **kwargs: 数据源特定参数

    Returns:
        DataSourceBase实例
    """
    if source_type == 'akshare':
        source = AkshareSource()
        if not source.available:
            logger.warning("akshare不可用，回退到模拟数据源")
            return SimulatedSource(**kwargs)
        return source
    elif source_type == 'simulated':
        return SimulatedSource(**kwargs)
    else:
        raise ValueError(f"未知数据源类型: {source_type}，支持 'akshare' 或 'simulated'")
