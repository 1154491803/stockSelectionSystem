"""
股票智能选择系统主程序
======================

系统入口点，整合所有模块进行股票筛选和推荐。
"""

import sys
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import argparse
import numpy as np

# 添加src目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config, get_config, set_config
from src.models import StockInfo, FinancialMetrics, TechnicalIndicators, MarketRegime
from src.core.macro_analyzer import MacroAnalyzer, MacroDataLoader, EconomicRegime
from src.core.industry_rotator import IndustryRotator, IndustryDataLoader
from src.core.multi_factor_scorer import MultiFactorScorer, StockPoolFilter, AlphaZoo
from src.core.ai_analyzer import AIAnalyzer
from src.core.portfolio_optimizer import PortfolioOptimizer, RiskManager
from src.output.report_generator import ReportGenerator


class StockSelectionSystem:
    """股票选择系统主类"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        
        self.macro_analyzer = MacroAnalyzer(config)
        self.industry_rotator = IndustryRotator(config)
        self.multi_factor_scorer = MultiFactorScorer(config)
        self.ai_analyzer = AIAnalyzer(config)
        self.portfolio_optimizer = PortfolioOptimizer(config)
        self.risk_manager = RiskManager(config)
        self.report_generator = ReportGenerator(config)
        self.stock_pool_filter = StockPoolFilter(config)
    
    def load_market_data(self, days: int = 250) -> Dict:
        """加载市场数据"""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        macro_loader = MacroDataLoader(self.config)
        macro_indicators = macro_loader.get_macro_indicators(start_date, end_date)
        
        industry_loader = IndustryDataLoader(self.config)
        industries = ['电子', '计算机', '通信', '机械', '汽车', '家电', '商贸零售', '非银金融',
                     '煤炭', '石油石化', '基础化工', '钢铁', '有色金属', '建筑材料', '工业金属',
                     '公用事业', '食品饮料', '医药生物', '电力设备', '环保', '银行', '公路']
        
        industry_returns = {}
        for industry in industries:
            industry_returns[industry] = [np.random.uniform(-0.05, 0.10) for _ in range(12)]
        
        stocks = self._load_sample_stocks()
        
        return {
            'macro_indicators': macro_indicators,
            'industry_returns': industry_returns,
            'industry_names': industries,
            'stocks': stocks,
            'start_date': start_date,
            'end_date': end_date
        }
    
    def _load_sample_stocks(self) -> List[Dict]:
        """加载示例股票数据"""
        return [
            {'code': '600519', 'name': '贵州茅台', 'industry': '食品饮料', 'market_cap': 25000, 'north_money': 500, 'fund_holdings': 12, 'roe': 30, 'pe': 35, 'pb': 8, 'dividend_yield': 1.8, 'revenue_growth_yoy': 20, 'profit_growth_yoy': 18, 'debt_to_asset': 20, 'current_ratio': 5, 'technical': {'rsi_12': 60, 'macd': 0.25, 'sma_5': 1800, 'sma_20': 1750, 'volume_ratio': 0.9}},
            {'code': '000858', 'name': '五粮液', 'industry': '食品饮料', 'market_cap': 5000, 'north_money': 120, 'fund_holdings': 6.5, 'roe': 25, 'pe': 28, 'pb': 6, 'dividend_yield': 2.0, 'revenue_growth_yoy': 16, 'profit_growth_yoy': 14, 'debt_to_asset': 25, 'current_ratio': 4, 'technical': {'rsi_12': 58, 'macd': 0.20, 'sma_5': 150, 'sma_20': 145, 'volume_ratio': 1.0}},
            {'code': '601318', 'name': '中国平安', 'industry': '非银金融', 'market_cap': 6000, 'north_money': 180, 'fund_holdings': 9, 'roe': 18, 'pe': 12, 'pb': 1.8, 'dividend_yield': 2.3, 'revenue_growth_yoy': 14, 'profit_growth_yoy': 12, 'debt_to_asset': 88, 'current_ratio': 1.4, 'technical': {'rsi_12': 54, 'macd': 0.12, 'sma_5': 50, 'sma_20': 49, 'volume_ratio': 1.0}},
            {'code': '600036', 'name': '招商银行', 'industry': '银行', 'market_cap': 7000, 'north_money': 200, 'fund_holdings': 7.5, 'roe': 15, 'pe': 10, 'pb': 1.5, 'dividend_yield': 2.5, 'revenue_growth_yoy': 12, 'profit_growth_yoy': 11, 'debt_to_asset': 92, 'current_ratio': 1.3, 'technical': {'rsi_12': 52, 'macd': 0.10, 'sma_5': 35, 'sma_20': 34, 'volume_ratio': 1.1}},
            {'code': '600276', 'name': '恒瑞医药', 'industry': '医药生物', 'market_cap': 3500, 'north_money': 100, 'fund_holdings': 8, 'roe': 17, 'pe': 60, 'pb': 9, 'dividend_yield': 1.2, 'revenue_growth_yoy': 15, 'profit_growth_yoy': 13, 'debt_to_asset': 15, 'current_ratio': 6, 'technical': {'rsi_12': 56, 'macd': 0.18, 'sma_5': 45, 'sma_20': 44, 'volume_ratio': 1.2}},
            {'code': '600085', 'name': '同仁堂', 'industry': '医药生物', 'market_cap': 1000, 'north_money': 50, 'fund_holdings': 6, 'roe': 14, 'pe': 30, 'pb': 5, 'dividend_yield': 2.0, 'revenue_growth_yoy': 10, 'profit_growth_yoy': 9, 'debt_to_asset': 20, 'current_ratio': 5, 'technical': {'rsi_12': 50, 'macd': 0.05, 'sma_5': 20, 'sma_20': 19, 'volume_ratio': 0.9}},
            {'code': '600887', 'name': '伊利股份', 'industry': '食品饮料', 'market_cap': 2200, 'north_money': 80, 'fund_holdings': 7, 'roe': 16, 'pe': 22, 'pb': 4, 'dividend_yield': 2.2, 'revenue_growth_yoy': 11, 'profit_growth_yoy': 10, 'debt_to_asset': 45, 'current_ratio': 3, 'technical': {'rsi_12': 55, 'macd': 0.15, 'sma_5': 30, 'sma_20': 29, 'volume_ratio': 1.0}},
            {'code': '000651', 'name': '格力电器', 'industry': '家电', 'market_cap': 2000, 'north_money': 60, 'fund_holdings': 5.5, 'roe': 18, 'pe': 9, 'pb': 1.2, 'dividend_yield': 5.0, 'revenue_growth_yoy': 8, 'profit_growth_yoy': 7, 'debt_to_asset': 40, 'current_ratio': 2.5, 'technical': {'rsi_12': 48, 'macd': 0.02, 'sma_5': 35, 'sma_20': 36, 'volume_ratio': 0.8}},
            {'code': '601857', 'name': '中国石油', 'industry': '石油石化', 'market_cap': 12000, 'north_money': 150, 'fund_holdings': 6, 'roe': 8, 'pe': 9, 'pb': 1.1, 'dividend_yield': 6.5, 'revenue_growth_yoy': 5, 'profit_growth_yoy': 4, 'debt_to_asset': 55, 'current_ratio': 1.2, 'technical': {'rsi_12': 45, 'macd': -0.02, 'sma_5': 10, 'sma_20': 11, 'volume_ratio': 0.7}},
            {'code': '601398', 'name': '工商银行', 'industry': '银行', 'market_cap': 16000, 'north_money': 300, 'fund_holdings': 10, 'roe': 11, 'pe': 5, 'pb': 0.6, 'dividend_yield': 6.0, 'revenue_growth_yoy': 3, 'profit_growth_yoy': 2, 'debt_to_asset': 92, 'current_ratio': 1.1, 'technical': {'rsi_12': 42, 'macd': -0.05, 'sma_5': 5.5, 'sma_20': 5.6, 'volume_ratio': 0.6}},
        ]
    
    def run_analysis(self, days: int = 250) -> Dict:
        """运行完整分析流程"""
        print("正在加载市场数据...")
        data = self.load_market_data(days)
        
        print("正在分析市场宏观状况...")
        market_analysis = self._analyze_market(data)
        
        print("正在筛选股票池...")
        stock_pool = self._filter_stock_pool(data['stocks'])
        
        print("正在评分股票...")
        stock_scores = self._score_stocks(stock_pool, market_analysis)
        
        print("正在优化组合配置...")
        allocations = self._optimize_portfolio(stock_scores, market_analysis)
        
        print("正在生成报告...")
        reports = self.report_generator.generate_all_reports(
            stock_scores, allocations, market_analysis
        )
        
        return {
            'stock_scores': stock_scores,
            'allocations': allocations,
            'market_analysis': market_analysis,
            'reports': reports
        }
    
    def _analyze_market(self, data: Dict) -> Dict:
        """分析市场状况"""
        macro_result = self.macro_analyzer.analyze_market_condition(
            data['macro_indicators'],
            data['industry_returns']
        )
        
        industry_cycles = self.industry_rotator.analyze_industry_cycle(
            data['industry_returns'],
            [0.05] * len(data['macro_indicators'])
        )
        
        macro_weights = {k: v for k, v in macro_result.get('industry_weights', {}).items()}
        
        final_industry_weights = self.industry_rotator.optimize_industry_weights(
            {k: v.score for k, v in industry_cycles.items()},
            macro_weights
        )
        
        regime = macro_result['regime'].regime
        market_regime = self.macro_analyzer.get_market_regime(regime)
        
        regime_config = self.config.market_regimes.get(market_regime.value, {})
        
        return {
            'regime': regime.value,
            'market_regime': market_regime.value,
            'industry_weights': final_industry_weights,
            'industry_cycles': industry_cycles,
            'latest_indicator': macro_result['latest_indicator'],
            'advice': regime_config.get('advice', '保持观望')
        }
    
    def _filter_stock_pool(self, stocks: List[Dict]) -> List[Dict]:
        """过滤股票池"""
        return self.stock_pool_filter.filter_institutional_stocks(stocks)
    
    def _score_stocks(self, stocks: List[Dict], market_analysis: Dict) -> List:
        """评分股票"""
        stock_scores = []
        
        for stock in stocks:
            financial = FinancialMetrics(
                roe=stock.get('roe', 0),
                pe=stock.get('pe', 0),
                pb=stock.get('pb', 0),
                dividend_yield=stock.get('dividend_yield', 0),
                revenue_growth_yoy=stock.get('revenue_growth_yoy', 0),
                profit_growth_yoy=stock.get('profit_growth_yoy', 0),
                debt_to_asset=stock.get('debt_to_asset', 0),
                current_ratio=stock.get('current_ratio', 0)
            )
            
            technical_data = stock.get('technical', {})
            technical = TechnicalIndicators(
                rsi_12=technical_data.get('rsi_12', 50),
                macd=technical_data.get('macd', 0),
                sma_5=technical_data.get('sma_5', 0),
                sma_20=technical_data.get('sma_20', 0),
                volume_ratio=technical_data.get('volume_ratio', 1.0)
            )
            
            score = self.multi_factor_scorer.score_stock(
                stock_code=stock['code'],
                stock_name=stock['name'],
                financial=financial,
                technical=technical,
                market_score=70.0,
                ai_score=75.0
            )
            
            stock_scores.append(score)
        
        return stock_scores
    
    def _optimize_portfolio(self, stock_scores: List, market_analysis: Dict) -> List:
        """优化组合配置"""
        stock_dicts = []
        for score in stock_scores:
            stock_dicts.append({
                'stock_code': score.stock_code,
                'stock_name': score.stock_name,
                'combined_score': score.total_score,
                'expected_return': 0.1,
                'volatility': 0.2
            })
        
        market_regime = MarketRegime(market_analysis['market_regime'])
        
        allocations = self.portfolio_optimizer.allocate_portfolio(
            stock_dicts, market_regime
        )
        
        allocations = self.risk_manager.apply_risk_limits(
            allocations, market_regime
        )
        
        return allocations


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='股票智能选择系统')
    parser.add_argument('--days', type=int, default=250, help='分析天数')
    parser.add_argument('--config', type=str, help='配置文件路径')
    args = parser.parse_args()
    
    config = Config.load(args.config) if args.config else Config()
    
    system = StockSelectionSystem(config)
    
    print("=" * 60)
    print("股票智能选择系统")
    print("=" * 60)
    print()
    
    result = system.run_analysis(args.days)
    
    print()
    print("=" * 60)
    print("分析完成！")
    print("=" * 60)
    print()
    
    print("生成的报告:")
    for name, path in result['reports'].items():
        print(f"  - {name}: {path}")
    
    print()
    print("推荐股票 (Top 5):")
    sorted_scores = sorted(result['stock_scores'], key=lambda x: x.total_score, reverse=True)[:5]
    
    for i, score in enumerate(sorted_scores, 1):
        print(f"  {i}. {score.stock_name} ({score.stock_code}): {score.total_score:.1f}分")
        print(f"     {score.get_recommendation()} | 信心度: {score.confidence:.0%}")
    
    print()
    print("组合配置:")
    for allocation in result['allocations'][:5]:
        print(f"  {allocation.stock_name}: {allocation.weight:.1%}")


if __name__ == '__main__':
    main()
