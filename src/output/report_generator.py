"""
输出报告生成器
===============

生成股票推荐报告、回测报告、组合配置报告等。
"""

from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass
import os

from src.config import Config, get_config
from src.models import StockScore, BacktestResult, PortfolioAllocation
from src.core.quant_cube import CubeAnalysis


class ReportGenerator:
    """报告生成器"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.output_dir = self.config.output_path
    
    def generate_stock_recommendation_report(self, 
                                             stock_scores: List[StockScore],
                                             market_condition: Dict = None) -> str:
        """生成股票推荐报告"""
        if not stock_scores:
            return "# 无推荐股票\n\n当前没有符合条件的股票。"
        
        sorted_stocks = sorted(stock_scores, key=lambda x: x.total_score, reverse=True)
        
        report = "# 📈 股票智能推荐报告\n\n"
        report += f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        if market_condition:
            report += "## 📊 市场状况\n\n"
            report += f"- **市场状态**: {market_condition.get('regime', '未知')}\n"
            report += f"- **投资建议**: {market_condition.get('advice', '保持观望')}\n\n"
        
        report += "## 🏆 推荐股票榜单\n\n"
        report += f"共筛选出 **{len(sorted_stocks)}** 只股票\n\n"
        
        report += "| 排名 | 代码 | 名称 | 总分 | 推荐 | 信心度 | 止损价 | 止盈价 |\n"
        report += "|------|------|------|------|------|--------|--------|--------|\n"
        
        for i, stock in enumerate(sorted_stocks[:20], 1):
            report += f"| {i} | {stock.stock_code} | {stock.stock_name} | {stock.total_score:.1f} | {stock.get_recommendation()} | {stock.confidence:.0%} | ¥{stock.stop_loss_price:.2f} | ¥{stock.take_profit_price:.2f} |\n"
        
        report += "\n## 🔍 详细分析\n\n"
        
        for i, stock in enumerate(sorted_stocks[:10], 1):
            report += f"### {i}. {stock.stock_name} ({stock.stock_code})\n\n"
            report += f"**综合评分**: {stock.total_score:.1f}/100\n\n"
            report += "#### 评分详情\n\n"
            report += f"- **基本面评分**: {stock.fundamental_score:.1f}\n"
            report += f"- **技术面评分**: {stock.technical_score:.1f}\n"
            report += f"- **消息面评分**: {stock.news_score:.1f}\n"
            report += f"- **AI预测评分**: {stock.ai_prediction_score:.1f}\n\n"
            report += "#### 投资理由\n\n"
            report += f"{stock.investment_rationale}\n\n"
            report += "---\n\n"
        
        report += "## ⚠️ 风险提示\n\n"
        report += "1. 本报告仅供参考，不构成投资建议\n"
        report += "2. 股市有风险，投资需谨慎\n"
        report += "3. 历史表现不代表未来收益\n"
        report += "4. 建议根据自身风险承受能力决策\n"
        
        return report
    
    def generate_portfolio_allocation_report(self,
                                            allocations: List[PortfolioAllocation],
                                            cash_allocation: float = 0.1) -> str:
        """生成组合配置报告"""
        report = "# 📊 组合配置报告\n\n"
        report += f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        report += "## 🎯 总体配置\n\n"
        report += f"- **股票仓位**: {1.0 - cash_allocation:.1%}\n"
        report += f"- **现金仓位**: {cash_allocation:.1%}\n"
        
        if allocations:
            total_return = sum(a.weight * a.expected_return for a in allocations)
            report += f"- **预期收益率**: {total_return:.2%}\n"
        
        report += "\n## 📈 仓位分布\n\n"
        
        if allocations:
            sorted_allocations = sorted(allocations, key=lambda x: x.weight, reverse=True)
            
            report += "| 股票代码 | 股票名称 | 仓位 | 预期收益 | 波动率 |\n"
            report += "|----------|----------|------|----------|--------|\n"
            
            for allocation in sorted_allocations:
                report += f"| {allocation.stock_code} | {allocation.stock_name} | {allocation.weight:.1%} | {allocation.expected_return:.2%} | {allocation.volatility:.2%} |\n"
        
        return report
    
    def save_report(self, report: str, filename: str, 
                   format: str = 'md') -> str:
        """保存报告到文件"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filepath = self.output_dir / f"{filename}_{timestamp}.{format}"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)
        
        return str(filepath)
    
    def generate_quant_cube_report(self, cube_analysis: CubeAnalysis,
                                   fusion_alpha: float = 0.30) -> str:
        """生成量化魔方报告（v2.3，对标幻方AI量化方法论）"""
        if cube_analysis is None:
            return "# 🎲 量化魔方报告\n\n本次运行未启用量化魔方或数据不足。"

        report = "# 🎲 量化魔方报告\n\n"
        report += f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        report += "> 对标梁文锋（幻方量化）AI量化方法论：三层策略池架构\n"
        report += "> （因子库 → 策略工厂 → CVaR风险预算+熔断）\n\n"

        report += "## 🧊 分析概览\n\n"
        report += f"- **覆盖股票**: {cube_analysis.n_stocks}只\n"
        if cube_analysis.sample_window:
            report += f"- **IC评估窗口**: {cube_analysis.sample_window[0]} ~ {cube_analysis.sample_window[1]}\n"
        report += f"- **采样日期数**: {cube_analysis.n_sample_dates}\n"
        report += f"- **融合权重**: final = (1-{fusion_alpha:.0%})×基础分 + {fusion_alpha:.0%}×魔方分\n\n"

        # 因子IC表
        report += "## 📐 因子有效性（Rank IC / ICIR）\n\n"
        report += "| 因子 | IC均值 | ICIR | 连续负IC | 样本数 |\n"
        report += "|------|--------|------|----------|--------|\n"
        sorted_factors = sorted(cube_analysis.factor_ic.items(),
                                key=lambda x: abs(x[1].get('ic_ir', 0)),
                                reverse=True)
        for name, info in sorted_factors:
            report += (f"| {name} | {info['ic_mean']:.3f} | "
                       f"{info['ic_ir']:.3f} | {info['consec_neg']} | "
                       f"{info['n_samples']} |\n")

        # 策略权重表
        report += "\n## 🏭 策略工厂（ICIR驱动动态权重）\n\n"
        report += "| 策略 | 集成权重 | IC均值 | ICIR | 状态 |\n"
        report += "|------|----------|--------|------|------|\n"
        for name, weight in cube_analysis.strategy_weights.items():
            ic_info = cube_analysis.strategy_ic.get(name, {})
            status = '🔴 熔断' if name in cube_analysis.breakers_tripped else '✅ 正常'
            report += (f"| {name} | {weight:.1%} | "
                       f"{ic_info.get('ic_mean', 0):.3f} | "
                       f"{ic_info.get('ic_ir', 0):.3f} | {status} |\n")

        # 股票魔方评分表
        report += "\n## 🏆 魔方评分榜单\n\n"
        report += "| 排名 | 代码 | 名称 | 魔方分 | 价量 | 基本面 | 另类 | 聪明钱 | 风险预算 | CVaR95 |\n"
        report += "|------|------|------|--------|------|--------|------|--------|----------|--------|\n"
        ranked = sorted(cube_analysis.scores.values(),
                        key=lambda r: r.cube_rank)
        for r in ranked:
            dim = r.dimension_scores
            report += (f"| {r.cube_rank} | {r.stock_code} | {r.stock_name} | "
                       f"{r.ensemble_score:.1f} | "
                       f"{dim.get('price_volume', 0):.1f} | "
                       f"{dim.get('fundamental', 0):.1f} | "
                       f"{dim.get('alternative', 0):.1f} | "
                       f"{dim.get('smart_money', 0):.1f} | "
                       f"{r.risk_budget:.1%} | {r.cvar_95:.2%} |\n")

        # 策略分明细（Top5）
        report += "\n## 🔍 Top5 策略分明细\n\n"
        for r in ranked[:5]:
            report += f"### {r.cube_rank}. {r.stock_name} ({r.stock_code})\n\n"
            report += "| 策略 | 得分 |\n|------|------|\n"
            for sname, sscore in sorted(r.strategy_scores.items(),
                                        key=lambda x: x[1], reverse=True):
                report += f"| {sname} | {sscore:.1f} |\n"
            if r.notes:
                report += f"\n> ⚠️ {'; '.join(r.notes)}\n"
            report += "\n"

        report += "## ⚠️ 方法论说明与风险提示\n\n"
        report += "1. 因子构成对标幻方公开资料：价量40%/基本面30%/另类20%/聪明钱10%\n"
        report += "2. IC评估基于历史截面秩相关，样本内有效≠样本外有效\n"
        report += "3. 熔断机制：策略连续负IC达阈值自动剔除（权重归零）\n"
        report += "4. 本报告仅供研究参考，不构成投资建议\n"

        return report

    def generate_all_reports(self, stock_scores: List[StockScore],
                            allocations: List[PortfolioAllocation],
                            market_condition: Dict = None,
                            cube_analysis: CubeAnalysis = None) -> Dict[str, str]:
        """生成所有报告"""
        reports = {}
        
        stock_report = self.generate_stock_recommendation_report(
            stock_scores, market_condition
        )
        reports['stock_recommendation'] = self.save_report(
            stock_report, 'stock_recommendation'
        )
        
        portfolio_report = self.generate_portfolio_allocation_report(
            allocations
        )
        reports['portfolio_allocation'] = self.save_report(
            portfolio_report, 'portfolio_allocation'
        )

        # v2.3 量化魔方报告
        if cube_analysis is not None:
            cube_report = self.generate_quant_cube_report(cube_analysis)
            reports['quant_cube'] = self.save_report(
                cube_report, 'quant_cube'
            )
        
        return reports
