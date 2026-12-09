"""
A股交易规则模块
===============

中国A股市场特有的交易制度定制规则。

v2.2 新增 — 中国国情定制：
- 板块识别（主板/创业板/科创板/北交所）
- 涨跌停幅度计算（按板块+ST状态）
- 涨跌停价格计算（四舍五入到分）
- T+1 交易约束
- 交易时段规则
- 回测执行约束（涨停无法买入/跌停无法卖出）

A股特殊制度说明：
1. 涨跌停板制度：主板±10%，创业板/科创板±20%，北交所±30%，ST股±5%
2. T+1 交易：当日买入的股票次日才能卖出
3. 全面注册制（2023）：主板新股上市前5日无涨跌幅限制
4. 集合竞价：9:15-9:25 开盘，14:57-15:00 收盘（深市）
"""

from enum import Enum
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


class BoardType(Enum):
    """板块类型"""
    SH_MAIN = 'sh_main'        # 上交所主板（600/601/603/605）
    SZ_MAIN = 'sz_main'        # 深交所主板（000/001/002/003）
    CHINEXT = 'chinext'        # 创业板（300/301）
    STAR = 'star'              # 科创板（688/689）
    BSE = 'bse'                # 北交所（43/83/87/88/920）
    UNKNOWN = 'unknown'


# 各板块涨跌停幅度（普通股票）
BOARD_PRICE_LIMITS: Dict[BoardType, float] = {
    BoardType.SH_MAIN: 0.10,      # 主板 ±10%
    BoardType.SZ_MAIN: 0.10,      # 主板 ±10%
    BoardType.CHINEXT: 0.20,      # 创业板 ±20%
    BoardType.STAR: 0.20,         # 科创板 ±20%
    BoardType.BSE: 0.30,          # 北交所 ±30%
    BoardType.UNKNOWN: 0.10,      # 默认按主板
}

# ST股涨跌停幅度（仅主板适用，创业板/科创板ST股仍为±20%）
ST_PRICE_LIMIT_MAIN = 0.05        # 主板ST ±5%
ST_PRICE_LIMIT_GROWTH = 0.20      # 创业板/科创板ST ±20%（不变）


def detect_board(stock_code: str) -> BoardType:
    """
    根据股票代码识别板块

    Args:
        stock_code: 股票代码（如 '600519', '300750', '688981'）

    Returns:
        BoardType 板块类型
    """
    code = str(stock_code).strip().zfill(6)

    # 沪市主板
    if code.startswith(('600', '601', '603', '605')):
        return BoardType.SH_MAIN

    # 科创板
    if code.startswith(('688', '689')):
        return BoardType.STAR

    # 创业板
    if code.startswith(('300', '301')):
        return BoardType.CHINEXT

    # 深市主板（含原中小板002）
    if code.startswith(('000', '001', '002', '003')):
        return BoardType.SZ_MAIN

    # 北交所（43/83/87/88开头 + 920新代码段）
    if code.startswith(('43', '83', '87', '88', '92')):
        return BoardType.BSE

    return BoardType.UNKNOWN


def get_price_limit_pct(stock_code: str, is_st: bool = False,
                        is_new_listing: bool = False) -> float:
    """
    获取涨跌停幅度

    Args:
        stock_code: 股票代码
        is_st: 是否ST/*ST股票
        is_new_listing: 是否新股上市前5日（注册制下无涨跌幅限制）

    Returns:
        涨跌停幅度（如 0.10 表示 ±10%）
    """
    # 注册制新股上市前5日无涨跌幅限制
    if is_new_listing:
        return 0.0

    board = detect_board(stock_code)

    # ST股规则
    if is_st:
        if board in (BoardType.CHINEXT, BoardType.STAR):
            # 创业板/科创板ST股仍为±20%
            return ST_PRICE_LIMIT_GROWTH
        elif board in (BoardType.SH_MAIN, BoardType.SZ_MAIN):
            # 主板ST股±5%
            return ST_PRICE_LIMIT_MAIN
        elif board == BoardType.BSE:
            # 北交所ST股仍为±30%
            return BOARD_PRICE_LIMITS[BoardType.BSE]
        return ST_PRICE_LIMIT_MAIN

    # 普通股票按板块
    return BOARD_PRICE_LIMITS.get(board, 0.10)


def calculate_limit_prices(prev_close: float, stock_code: str,
                           is_st: bool = False) -> Tuple[float, float]:
    """
    计算涨停价和跌停价

    A股规则：涨跌停价格 = 前收盘价 × (1 ± 幅度)，四舍五入到0.01元

    Args:
        prev_close: 前收盘价
        stock_code: 股票代码
        is_st: 是否ST股票

    Returns:
        (涨停价, 跌停价)
    """
    limit_pct = get_price_limit_pct(stock_code, is_st)

    if limit_pct == 0.0:
        # 无涨跌幅限制（新股上市前5日）
        return float('inf'), 0.0

    # 四舍五入到分（0.01元）
    limit_up = round(prev_close * (1 + limit_pct), 2)
    limit_down = round(prev_close * (1 - limit_pct), 2)

    return limit_up, limit_down


def is_limit_up(current_price: float, prev_close: float,
                stock_code: str, is_st: bool = False) -> bool:
    """判断是否涨停（触及涨停价）"""
    limit_up, _ = calculate_limit_prices(prev_close, stock_code, is_st)
    return current_price >= limit_up


def is_limit_down(current_price: float, prev_close: float,
                  stock_code: str, is_st: bool = False) -> bool:
    """判断是否跌停（触及跌停价）"""
    _, limit_down = calculate_limit_prices(prev_close, stock_code, is_st)
    return current_price <= limit_down


def can_buy_on_limit_up(current_price: float, prev_close: float,
                        stock_code: str, is_st: bool = False) -> bool:
    """
    涨停时能否买入

    A股规则：涨停时买盘远大于卖盘，普通投资者几乎无法成交。
    回测中应视为"无法买入"。

    Returns:
        True = 可以买入（未涨停），False = 涨停无法买入
    """
    return not is_limit_up(current_price, prev_close, stock_code, is_st)


def can_sell_on_limit_down(current_price: float, prev_close: float,
                           stock_code: str, is_st: bool = False) -> bool:
    """
    跌停时能否卖出

    A股规则：跌停时卖盘远大于买盘，普通投资者几乎无法成交。
    回测中应视为"无法卖出"（止损失效，风险延续）。

    Returns:
        True = 可以卖出（未跌停），False = 跌停无法卖出
    """
    return not is_limit_down(current_price, prev_close, stock_code, is_st)


def check_t1_constraint(buy_date, sell_date) -> bool:
    """
    T+1 交易约束检查

    A股规则：当日（T日）买入的股票，次一交易日（T+1日）才能卖出。

    Args:
        buy_date: 买入日期
        sell_date: 卖出日期

    Returns:
        True = 满足T+1约束，False = 违规（当日买当日卖）
    """
    if buy_date is None or sell_date is None:
        return True
    return sell_date > buy_date


@dataclass
class TradingSession:
    """交易时段定义"""
    morning_open: str = '09:30'
    morning_close: str = '11:30'
    afternoon_open: str = '13:00'
    afternoon_close: str = '15:00'
    # 集合竞价
    opening_auction_start: str = '09:15'
    opening_auction_end: str = '09:25'
    closing_auction_start: str = '14:57'   # 深市/创业板/科创板
    closing_auction_end: str = '15:00'


def is_trading_day_weekday(date) -> bool:
    """
    简单判断是否为工作日（周一至周五）

    注意：实际交易日还需排除法定节假日和调休。
    完整实现应接入交易日历（如 akshare 的交易日历接口）。

    Args:
        date: datetime.date 或 datetime.datetime

    Returns:
        True = 工作日
    """
    return date.weekday() < 5  # 0-4 = 周一到周五


class ChinaTradingRules:
    """
    中国A股交易规则引擎

    提供统一的规则查询接口，供评分器、回测引擎、组合优化器调用。
    """

    def __init__(self):
        self.session = TradingSession()

    def get_board_name(self, stock_code: str) -> str:
        """获取板块中文名称"""
        board = detect_board(stock_code)
        names = {
            BoardType.SH_MAIN: '上交所主板',
            BoardType.SZ_MAIN: '深交所主板',
            BoardType.CHINEXT: '创业板',
            BoardType.STAR: '科创板',
            BoardType.BSE: '北交所',
            BoardType.UNKNOWN: '未知板块',
        }
        return names.get(board, '未知板块')

    def get_limit_desc(self, stock_code: str, is_st: bool = False) -> str:
        """获取涨跌停描述（用于报告展示）"""
        pct = get_price_limit_pct(stock_code, is_st)
        if pct == 0.0:
            return '无涨跌幅限制（新股上市前5日）'
        board = detect_board(stock_code)
        st_suffix = '（ST）' if is_st else ''
        return f'±{pct*100:.0f}%{st_suffix} [{self.get_board_name(stock_code)}]'

    def get_risk_level(self, stock_code: str, is_st: bool = False) -> str:
        """
        获取波动风险等级

        创业板/科创板/北交所波动幅度大，风险等级更高。
        """
        board = detect_board(stock_code)
        if board == BoardType.BSE:
            return 'high'       # 北交所±30%，流动性较低
        if board in (BoardType.CHINEXT, BoardType.STAR):
            return 'medium-high'  # ±20%
        if is_st:
            return 'high'       # ST股有退市风险
        return 'normal'         # 主板±10%
