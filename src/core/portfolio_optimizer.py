"""
组合优化和风险管理模块
========================

实现仓位优化分配、风险控制、Kelly准则计算等功能。
整合马科维茨均值方差优化和风险平价策略。
"""

from datetime import datetime
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from src.config import Config, get_config
from src.models import PortfolioAllocation, BacktestResult, MarketRegime, RiskMetrics


class PortfolioOptimizer:
    """组合优化器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.portfolio_config = self.config.portfolio
    
    def optimize_weights(self, expected_returns: np.ndarray,
                        covariance_matrix: np.ndarray,
                        target_return: float = None) -> np.ndarray:
        """使用均值方差优化计算最优权重"""
        n_assets = len(expected_returns)
        initial_weights = np.ones(n_assets) / n_assets
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},
        ]
        
        bounds = [(0.0, self.portfolio_config.max_position_pct) for _ in range(n_assets)]
        
        def objective(weights):
            portfolio_return = np.dot(weights, expected_returns)
            portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(covariance_matrix, weights)))
            
            if portfolio_volatility > 0:
                return -portfolio_return / portfolio_volatility
            else:
                return 1e10
        
        if target_return is not None:
            constraints.append({
                'type': 'eq',
                'fun': lambda w: np.dot(w, expected_returns) - target_return
            })
        
        result = minimize(
            objective,
            initial_weights,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-6, 'maxiter': 1000}
        )
        
        if result.success:
            return result.x
        else:
            return initial_weights
    
    def optimize_with_kelly(self, win_rate: float, profit_loss_ratio: float,
                            capital: float = 1000000.0) -> float:
        """使用Kelly准则计算最优仓位"""
        if win_rate <= 0 or win_rate >= 1 or profit_loss_ratio <= 0:
            return 0.0
        
        kelly_fraction = self.portfolio_config.kelly_fraction * (
            win_rate - (1 - win_rate) / profit_loss_ratio
        )
        
        kelly_fraction = max(0, min(kelly_fraction, 0.25))
        return capital * kelly_fraction
    
    def allocate_portfolio(self, stock_scores: List[Dict],
                          market_regime: MarketRegime = MarketRegime.SIDESWAY) -> List[PortfolioAllocation]:
        """分配组合仓位"""
        if not stock_scores:
            return []
        
        codes = [s.get('stock_code', '') for s in stock_scores]
        scores = np.array([s.get('combined_score', 50) for s in stock_scores])
        expected_returns = np.array([s.get('expected_return', 0.1) for s in stock_scores])
        volatilities = np.array([s.get('volatility', 0.2) for s in stock_scores])
        
        regime_multiplier = self.config.market_regimes.get(
            market_regime.value, {}
        ).get('weight', 1.0)
        expected_returns = expected_returns * regime_multiplier
        
        n = len(scores)
        covariance_matrix = np.eye(n) * np.array(volatilities) ** 2
        for i in range(n):
            for j in range(i+1, n):
                correlation = 0.3 if i // 2 != j // 2 else 0.6
                covariance_matrix[i, j] = correlation * volatilities[i] * volatilities[j]
                covariance_matrix[j, i] = covariance_matrix[i, j]
        
        weights = self.optimize_weights(expected_returns, covariance_matrix)
        
        allocations = []
        for i, code in enumerate(codes):
            allocation = PortfolioAllocation(
                stock_code=code,
                stock_name=stock_scores[i].get('stock_name', ''),
                weight=weights[i],
                expected_return=expected_returns[i],
                volatility=volatilities[i]
            )
            allocations.append(allocation)
        
        return allocations
    
    def equal_weight_portfolio(self, stock_scores: List[Dict]) -> List[PortfolioAllocation]:
        """等权重组合"""
        if not stock_scores:
            return []
        
        n = len(stock_scores)
        weight = 1.0 / n
        
        allocations = []
        for stock in stock_scores:
            allocation = PortfolioAllocation(
                stock_code=stock.get('stock_code', ''),
                stock_name=stock.get('stock_name', ''),
                weight=weight
            )
            allocations.append(allocation)
        
        return allocations


class RiskManager:
    """风险管理者"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.portfolio_config = self.config.portfolio
    
    def calculate_var(self, portfolio_returns: List[float],
                     confidence_level: float = 0.95) -> float:
        """计算VaR"""
        if not portfolio_returns:
            return 0.0
        
        sorted_returns = sorted(portfolio_returns)
        index = int((1 - confidence_level) * len(sorted_returns))
        return -sorted_returns[index]
    
    def calculate_max_drawdown(self, equity_curve: List[float]) -> float:
        """计算最大回撤"""
        if len(equity_curve) < 2:
            return 0.0
        
        max_drawdown = 0.0
        peak = equity_curve[0]
        
        for value in equity_curve:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        
        return max_drawdown
    
    def check_portfolio_risk(self, allocations: List[PortfolioAllocation],
                            total_value: float) -> Dict:
        """检查组合风险"""
        risk_issues = []
        
        for allocation in allocations:
            if allocation.weight > self.portfolio_config.max_position_pct:
                risk_issues.append(
                    f"股票 {allocation.stock_code} 仓位 {allocation.weight:.1%} 超过上限"
                )
        
        total_weight = sum(a.weight for a in allocations)
        if total_weight > 1.0 - self.portfolio_config.min_cash_pct:
            risk_issues.append(f"总仓位 {total_weight:.1%} 过高")
        
        if allocations:
            portfolio_volatility = np.sqrt(
                sum(a.weight ** 2 * a.volatility ** 2 for a in allocations)
            )
        else:
            portfolio_volatility = 0.0
        
        return {
            'risk_issues': risk_issues,
            'portfolio_volatility': portfolio_volatility,
            'total_weight': total_weight,
            'cash_ratio': 1.0 - total_weight
        }
    
    def calculate_risk_metrics(self, returns: List[float],
                               benchmark_returns: List[float] = None) -> RiskMetrics:
        """计算风险指标"""
        if not returns:
            return RiskMetrics()
        
        returns_array = np.array(returns)
        
        var_95 = self.calculate_var(returns, 0.95)
        var_99 = self.calculate_var(returns, 0.99)
        
        equity_curve = np.cumprod(1 + returns_array)
        max_drawdown = self.calculate_max_drawdown(equity_curve.tolist())
        
        volatility = float(np.std(returns_array))
        
        if volatility > 0:
            sharpe_ratio = float(np.mean(returns_array) / volatility) * np.sqrt(252)
        else:
            sharpe_ratio = 0.0
        
        negative_returns = returns_array[returns_array < 0]
        if len(negative_returns) > 0:
            downside_volatility = np.std(negative_returns)
            if downside_volatility > 0:
                sortino_ratio = float(np.mean(returns_array) / downside_volatility) * np.sqrt(252)
            else:
                sortino_ratio = 0.0
        else:
            sortino_ratio = 0.0
        
        beta = 1.0
        information_ratio = 0.0
        if benchmark_returns and len(benchmark_returns) == len(returns):
            benchmark_array = np.array(benchmark_returns)
            covariance = np.cov(returns_array, benchmark_array)[0, 1]
            benchmark_variance = np.var(benchmark_array)
            if benchmark_variance > 0:
                beta = covariance / benchmark_variance
            
            excess_returns = returns_array - benchmark_array
            if np.std(excess_returns) > 0:
                information_ratio = float(np.mean(excess_returns) / np.std(excess_returns)) * np.sqrt(252)
        
        if max_drawdown > 0:
            calmar_ratio = float(np.mean(returns_array) * 252) / max_drawdown
        else:
            calmar_ratio = 0.0
        
        return RiskMetrics(
            var_95=var_95,
            var_99=var_99,
            max_drawdown=max_drawdown,
            volatility=volatility,
            beta=beta,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            calmar_ratio=calmar_ratio,
            information_ratio=information_ratio
        )
    
    def apply_risk_limits(self, allocations: List[PortfolioAllocation],
                         market_regime: MarketRegime = MarketRegime.SIDESWAY) -> List[PortfolioAllocation]:
        """应用风险限制"""
        if not allocations:
            return allocations
        
        regime_config = self.config.market_regimes.get(market_regime.value, {})
        regime_weight = regime_config.get('weight', 1.0)
        
        adjusted = []
        for allocation in allocations:
            new_weight = allocation.weight * regime_weight
            new_weight = min(new_weight, self.portfolio_config.max_position_pct)
            
            adjusted_allocation = PortfolioAllocation(
                stock_code=allocation.stock_code,
                stock_name=allocation.stock_name,
                weight=new_weight,
                expected_return=allocation.expected_return,
                volatility=allocation.volatility
            )
            adjusted.append(adjusted_allocation)
        
        total_weight = sum(a.weight for a in adjusted)
        if total_weight > 1.0:
            scaling_factor = 1.0 / total_weight
            for allocation in adjusted:
                allocation.weight *= scaling_factor
        
        return adjusted
