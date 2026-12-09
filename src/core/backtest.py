"""
回测模块
=========

提供策略回测功能，验证选股策略的历史表现。

v2.1 新增:
- BacktestEngine: 回测引擎
- 支持买入持有、止损止盈、再平衡策略
- 计算完整绩效指标（年化收益、夏普比率、最大回撤等）

v2.2 新增 — 中国国情定制:
- A股涨跌停执行约束（涨停无法买入/跌停无法卖出）
- T+1 交易约束显式校验
- 板块识别（不同板块涨跌停幅度不同）
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.config import Config, get_config
from src.models import BacktestResult
from src.utils.logger import get_logger
from src.core.china_rules import (
    is_limit_up, is_limit_down, calculate_limit_prices, check_t1_constraint
)

logger = get_logger(__name__)


@dataclass
class Trade:
    """单笔交易记录"""
    stock_code: str
    stock_name: str
    entry_date: datetime
    entry_price: float
    exit_date: Optional[datetime] = None
    exit_price: Optional[float] = None
    shares: int = 0
    profit: float = 0.0
    profit_pct: float = 0.0
    hold_days: int = 0
    exit_reason: str = ""  # stop_loss / take_profit / signal / rebalance


@dataclass
class BacktestConfig:
    """回测配置"""
    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.0003      # 佣金（万3）
    stamp_tax_rate: float = 0.001        # 印花税（卖出千1）
    slippage: float = 0.002              # 滑点
    stop_loss_pct: float = 0.04          # 止损线
    take_profit_pct: float = 0.15        # 止盈线
    max_hold_days: int = 60              # 最长持有天数
    rebalance_interval: int = 20         # 再平衡周期（交易日）
    position_size: float = 0.1           # 单只股票仓位比例


class BacktestEngine:
    """回测引擎

    支持功能:
    - 基于评分的股票选择
    - 止损/止盈自动退出
    - 定期再平衡
    - 完整绩效指标计算
    """

    def __init__(self, config: Optional[Config] = None,
                 bt_config: Optional[BacktestConfig] = None):
        self.config = config or get_config()
        self.bt_config = bt_config or BacktestConfig()
        self.trades: List[Trade] = []
        self.equity_curve: List[float] = []
        self.daily_returns: List[float] = []
        # v2.2 A股执行约束统计
        self.limit_up_buy_blocked: int = 0     # 涨停无法买入次数
        self.limit_down_sell_blocked: int = 0  # 跌停无法卖出次数
        self.t1_violations_prevented: int = 0  # T+1约束拦截次数

    def _get_prev_close(self, code: str, date,
                        price_data: Dict[str, pd.DataFrame]) -> Optional[float]:
        """获取前一交易日收盘价（用于涨跌停价计算）"""
        df = price_data.get(code)
        if df is None:
            return None
        prev_dates = df.index[df.index < date]
        if len(prev_dates) == 0:
            return None
        return float(df.loc[prev_dates[-1], 'close'])

    def _is_price_limit_enabled(self) -> bool:
        """是否启用涨跌停约束"""
        china_cfg = getattr(self.config, 'china_market', None)
        if china_cfg is None:
            return True
        return getattr(china_cfg, 'enable_price_limit', True)

    def _buy_blocked_by_limit(self, code: str, current_price: float, date,
                              price_data: Dict[str, pd.DataFrame]) -> bool:
        """涨停无法买入（A股制度：涨停时买盘远大于卖盘）"""
        if not self._is_price_limit_enabled():
            return False
        prev_close = self._get_prev_close(code, date, price_data)
        if prev_close is None or prev_close <= 0:
            return False
        return is_limit_up(current_price, prev_close, code)

    def _sell_blocked_by_limit(self, code: str, current_price: float, date,
                               price_data: Dict[str, pd.DataFrame]) -> bool:
        """跌停无法卖出（A股制度：跌停时卖盘远大于买盘，止损失效）"""
        if not self._is_price_limit_enabled():
            return False
        prev_close = self._get_prev_close(code, date, price_data)
        if prev_close is None or prev_close <= 0:
            return False
        return is_limit_down(current_price, prev_close, code)

    def run(self, price_data: Dict[str, pd.DataFrame],
            stock_scores: Dict[str, float],
            top_k: int = 5) -> BacktestResult:
        """
        运行回测

        Args:
            price_data: {股票代码: DataFrame(date, close, ...)}
            stock_scores: {股票代码: 综合评分}
            top_k: 持有股票数量

        Returns:
            BacktestResult: 回测结果
        """
        logger.info(f"开始回测: {len(price_data)}只股票, TopK={top_k}")

        # 按评分排序，选取前K只
        ranked = sorted(stock_scores.items(), key=lambda x: x[1], reverse=True)
        selected_codes = [code for code, score in ranked[:top_k]]

        if not selected_codes:
            logger.warning("无可用股票，回测终止")
            return BacktestResult()

        # 获取公共日期范围
        all_dates = None
        for code in selected_codes:
            if code not in price_data:
                logger.warning(f"股票 {code} 无价格数据，跳过")
                continue
            dates = set(price_data[code].index)
            if all_dates is None:
                all_dates = dates
            else:
                all_dates &= dates

        if not all_dates:
            logger.warning("无公共交易日，回测终止")
            return BacktestResult()

        sorted_dates = sorted(all_dates)
        logger.info(f"回测区间: {sorted_dates[0].date()} ~ {sorted_dates[-1].date()}, "
                    f"共{len(sorted_dates)}个交易日")

        # 初始化
        capital = self.bt_config.initial_capital
        positions: Dict[str, Dict] = {}  # {code: {shares, entry_price, entry_date, ...}}
        self.trades = []
        self.equity_curve = []
        self.daily_returns = []

        # 等权分配初始资金
        position_capital = capital / len(selected_codes)

        # 逐日回测
        for i, date in enumerate(sorted_dates):
            daily_pnl = 0.0
            portfolio_value = capital

            # 计算当前持仓市值
            for code, pos in list(positions.items()):
                if date not in price_data[code].index:
                    continue
                current_price = float(price_data[code].loc[date, 'close'])
                pos['current_price'] = current_price
                pos['unrealized_pnl'] = (current_price - pos['entry_price']) * pos['shares']
                portfolio_value += pos['unrealized_pnl']

                # 检查止损/止盈
                pnl_pct = (current_price - pos['entry_price']) / pos['entry_price']
                hold_days = (date - pos['entry_date']).days

                exit_reason = None
                if pnl_pct <= -self.bt_config.stop_loss_pct:
                    exit_reason = 'stop_loss'
                elif pnl_pct >= self.bt_config.take_profit_pct:
                    exit_reason = 'take_profit'
                elif hold_days >= self.bt_config.max_hold_days:
                    exit_reason = 'max_hold'

                if exit_reason:
                    # v2.2 A股执行约束1: T+1（当日买入次日才能卖出）
                    if not check_t1_constraint(pos['entry_date'], date):
                        self.t1_violations_prevented += 1
                        exit_reason = None  # 延迟到次日卖出

                if exit_reason:
                    # v2.2 A股执行约束2: 跌停无法卖出（止损失效，风险延续）
                    if self._sell_blocked_by_limit(code, current_price, date, price_data):
                        self.limit_down_sell_blocked += 1
                        logger.debug(f"{date.date()} {code} 触发{exit_reason}但跌停无法卖出，持仓延续")
                        exit_reason = None  # 无法卖出，持仓延续

                if exit_reason:
                    # 执行卖出
                    sell_price = current_price * (1 - self.bt_config.slippage)
                    proceeds = sell_price * pos['shares']
                    commission = proceeds * self.bt_config.commission_rate
                    stamp_tax = proceeds * self.bt_config.stamp_tax_rate
                    net_proceeds = proceeds - commission - stamp_tax

                    profit = net_proceeds - pos['entry_cost']
                    trade = Trade(
                        stock_code=code,
                        stock_name=pos.get('stock_name', code),
                        entry_date=pos['entry_date'],
                        entry_price=pos['entry_price'],
                        exit_date=date,
                        exit_price=sell_price,
                        shares=pos['shares'],
                        profit=profit,
                        profit_pct=profit / pos['entry_cost'] if pos['entry_cost'] > 0 else 0,
                        hold_days=hold_days,
                        exit_reason=exit_reason
                    )
                    self.trades.append(trade)
                    capital += net_proceeds
                    daily_pnl += profit
                    del positions[code]

                    logger.debug(f"{date.date()} 卖出 {code} @ {sell_price:.2f}, "
                               f"原因: {exit_reason}, 盈亏: {profit:.2f}")

            # 再平衡：每N个交易日买入
            if i > 0 and i % self.bt_config.rebalance_interval == 0:
                for code in selected_codes:
                    if code in positions or code not in price_data:
                        continue
                    if date not in price_data[code].index:
                        continue

                    current_price = float(price_data[code].loc[date, 'close'])

                    # v2.2 A股执行约束3: 涨停无法买入（一字板买不进）
                    if self._buy_blocked_by_limit(code, current_price, date, price_data):
                        self.limit_up_buy_blocked += 1
                        logger.debug(f"{date.date()} {code} 涨停，无法买入，跳过")
                        continue

                    buy_price = current_price * (1 + self.bt_config.slippage)
                    alloc = capital * self.bt_config.position_size

                    if alloc < 1000:  # 资金不足
                        continue

                    shares = int(alloc / buy_price / 100) * 100  # 取整到100股
                    if shares <= 0:
                        continue

                    cost = buy_price * shares
                    commission = cost * self.bt_config.commission_rate
                    total_cost = cost + commission

                    if total_cost > capital:
                        continue

                    capital -= total_cost
                    positions[code] = {
                        'shares': shares,
                        'entry_price': buy_price,
                        'entry_date': date,
                        'entry_cost': total_cost,
                        'stock_name': code,
                        'current_price': buy_price,
                        'unrealized_pnl': 0.0,
                    }

                    logger.debug(f"{date.date()} 买入 {code} @ {buy_price:.2f}, {shares}股")

            # 记录当日组合价值
            total_value = capital
            for pos in positions.values():
                total_value += pos['shares'] * pos.get('current_price', pos['entry_price'])

            self.equity_curve.append(total_value)
            if len(self.equity_curve) > 1:
                prev = self.equity_curve[-2]
                daily_ret = (total_value - prev) / prev if prev > 0 else 0.0
                self.daily_returns.append(daily_ret)

        # 强制平仓所有持仓
        last_date = sorted_dates[-1]
        for code, pos in list(positions.items()):
            if code in price_data and last_date in price_data[code].index:
                final_price = float(price_data[code].loc[last_date, 'close'])
                profit = (final_price - pos['entry_price']) * pos['shares']
                trade = Trade(
                    stock_code=code,
                    stock_name=pos.get('stock_name', code),
                    entry_date=pos['entry_date'],
                    entry_price=pos['entry_price'],
                    exit_date=last_date,
                    exit_price=final_price,
                    shares=pos['shares'],
                    profit=profit,
                    profit_pct=profit / pos['entry_cost'] if pos['entry_cost'] > 0 else 0,
                    hold_days=(last_date - pos['entry_date']).days,
                    exit_reason='backtest_end'
                )
                self.trades.append(trade)
                capital += final_price * pos['shares']

        # 计算绩效指标
        result = self._calculate_metrics(sorted_dates[0], sorted_dates[-1])
        logger.info(f"回测完成: 总收益{result.total_return:.2%}, "
                    f"夏普比率{result.sharpe_ratio:.2f}, "
                    f"最大回撤{result.max_drawdown:.2%}")
        # v2.2 A股执行约束统计
        if self.limit_up_buy_blocked or self.limit_down_sell_blocked or self.t1_violations_prevented:
            logger.info(f"A股约束执行: 涨停拒买{self.limit_up_buy_blocked}次, "
                        f"跌停拒卖{self.limit_down_sell_blocked}次, "
                        f"T+1拦截{self.t1_violations_prevented}次")
        return result

    def _calculate_metrics(self, start_date: datetime, end_date: datetime) -> BacktestResult:
        """计算绩效指标"""
        if not self.equity_curve:
            return BacktestResult()

        initial = self.bt_config.initial_capital
        final = self.equity_curve[-1]

        total_return = (final - initial) / initial
        n_days = len(self.equity_curve)
        n_years = max(n_days / 252, 1 / 252)
        annual_return = (1 + total_return) ** (1 / n_years) - 1 if total_return > -1 else -1.0

        # 最大回撤
        peak = self.equity_curve[0]
        max_drawdown = 0.0
        for value in self.equity_curve:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown

        # 夏普比率（无风险利率按3%算）
        returns_arr = np.array(self.daily_returns)
        if len(returns_arr) > 1 and np.std(returns_arr) > 0:
            sharpe_ratio = (np.mean(returns_arr) - 0.03 / 252) / np.std(returns_arr) * np.sqrt(252)
        else:
            sharpe_ratio = 0.0

        # Sortino比率
        negative_returns = returns_arr[returns_arr < 0]
        if len(negative_returns) > 1 and np.std(negative_returns) > 0:
            sortino_ratio = (np.mean(returns_arr) - 0.03 / 252) / np.std(negative_returns) * np.sqrt(252)
        else:
            sortino_ratio = 0.0

        # 交易统计
        total_trades = len(self.trades)
        profitable_trades = sum(1 for t in self.trades if t.profit > 0)
        losing_trades = total_trades - profitable_trades
        win_rate = profitable_trades / total_trades if total_trades > 0 else 0.0

        avg_profit = np.mean([t.profit_pct for t in self.trades if t.profit > 0]) if profitable_trades > 0 else 0.0
        avg_loss = abs(np.mean([t.profit_pct for t in self.trades if t.profit < 0])) if losing_trades > 0 else 0.0
        profit_loss_ratio = avg_profit / avg_loss if avg_loss > 0 else 0.0

        # 波动率
        volatility = float(np.std(returns_arr) * np.sqrt(252)) if len(returns_arr) > 1 else 0.0

        # Calmar比率
        calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0.0

        # 月度收益
        monthly_returns = self._calculate_monthly_returns()

        return BacktestResult(
            total_return=total_return,
            annual_return=annual_return,
            max_drawdown=max_drawdown,
            sharpe_ratio=float(sharpe_ratio),
            sortino_ratio=float(sortino_ratio),
            calmar_ratio=float(calmar_ratio),
            win_rate=win_rate,
            profit_loss_ratio=float(profit_loss_ratio),
            total_trades=total_trades,
            profitable_trades=profitable_trades,
            losing_trades=losing_trades,
            volatility=volatility,
            start_date=start_date,
            end_date=end_date,
            initial_capital=initial,
            monthly_returns=monthly_returns
        )

    def _calculate_monthly_returns(self) -> Dict[str, float]:
        """计算月度收益"""
        if len(self.equity_curve) < 2:
            return {}

        # 简化：按21个交易日分组
        monthly = {}
        group_size = 21
        for i in range(0, len(self.equity_curve) - group_size, group_size):
            group = self.equity_curve[i:i + group_size + 1]
            if group[0] > 0:
                ret = (group[-1] - group[0]) / group[0]
                month_key = f"M{i // group_size + 1}"
                monthly[month_key] = ret

        return monthly

    def get_trade_summary(self) -> Dict:
        """获取交易摘要"""
        if not self.trades:
            return {'total_trades': 0}

        exit_reasons = {}
        for trade in self.trades:
            exit_reasons[trade.exit_reason] = exit_reasons.get(trade.exit_reason, 0) + 1

        return {
            'total_trades': len(self.trades),
            'exit_reasons': exit_reasons,
            'avg_hold_days': np.mean([t.hold_days for t in self.trades]),
            'total_profit': sum(t.profit for t in self.trades),
            'best_trade': max(self.trades, key=lambda t: t.profit),
            'worst_trade': min(self.trades, key=lambda t: t.profit),
        }
