"""
股票智能选择系统主程序
======================

系统入口点，整合所有模块进行股票筛选和推荐。

v2.1 优化:
- 使用logging替换print
- 集成数据源模块（akshare/simulated）
- 集成回测模块
- news_score正确传入评分器
- 新增 --source / --backtest / --top-k 命令行参数
"""

import sys
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import argparse
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config, get_config, set_config
from src.models import StockInfo, FinancialMetrics, TechnicalIndicators, MarketRegime
from src.core.macro_analyzer import MacroAnalyzer, MacroDataLoader, EconomicRegime
from src.core.industry_rotator import IndustryRotator, IndustryDataLoader
from src.core.multi_factor_scorer import MultiFactorScorer, StockPoolFilter, AlphaZoo
from src.core.ai_analyzer import AIAnalyzer
from src.core.portfolio_optimizer import PortfolioOptimizer, RiskManager
from src.core.backtest import BacktestEngine, BacktestConfig
from src.core.china_analyzer import ChinaMarketAdjuster
from src.core.china_rules import ChinaTradingRules
from src.core.quant_cube import QuantCubeEngine, CubeAnalysis
from src.data.source import create_data_source, DataSourceBase
from src.output.report_generator import ReportGenerator
from src.utils.logger import setup_logger, init_logging

logger = setup_logger('stock_system')


class StockSelectionSystem:
    """股票选择系统主类"""

    def __init__(self, config: Optional[Config] = None,
                 data_source: Optional[DataSourceBase] = None):
        self.config = config or get_config()
        self.data_source = data_source or create_data_source('simulated')

        self.macro_analyzer = MacroAnalyzer(config)
        self.industry_rotator = IndustryRotator(config)
        self.multi_factor_scorer = MultiFactorScorer(config)
        self.ai_analyzer = AIAnalyzer(config)
        self.portfolio_optimizer = PortfolioOptimizer(config)
        self.risk_manager = RiskManager(config)
        self.report_generator = ReportGenerator(config)
        self.stock_pool_filter = StockPoolFilter(config)
        # v2.2 中国国情模块
        self.china_adjuster = ChinaMarketAdjuster(config)
        self.china_rules = ChinaTradingRules()
        # v2.3 量化魔方模块（对标幻方AI量化方法论）
        self.quant_cube_engine = QuantCubeEngine(config)

    def load_market_data(self, days: int = 250) -> Dict:
        """加载市场数据"""
        logger.info("正在加载市场数据...")
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)

        macro_loader = MacroDataLoader(self.config)
        macro_indicators = macro_loader.get_macro_indicators(start_date, end_date)

        industries = ['电子', '计算机', '通信', '机械', '汽车', '家电', '商贸零售', '非银金融',
                      '煤炭', '石油石化', '基础化工', '钢铁', '有色金属', '建筑材料', '工业金属',
                      '公用事业', '食品饮料', '医药生物', '电力设备', '环保', '银行', '公路']

        # 使用确定性随机数生成行业收益（可复现）
        rng = np.random.default_rng(42)
        industry_returns = {}
        for industry in industries:
            industry_returns[industry] = list(rng.uniform(-0.05, 0.10, 12))

        # 从数据源获取股票列表
        stocks = self.data_source.get_stock_list()
        logger.info(f"股票池: {len(stocks)}只")

        # 为每只股票附加技术数据（从价格数据计算）
        for stock in stocks:
            code = stock.get('code', '')
            if not code:
                continue
            df = self.data_source.get_daily_data(code, start_date, end_date)
            if df.empty or len(df) < 20:
                stock['technical'] = {'rsi_12': 50, 'macd': 0, 'sma_5': 0,
                                      'sma_20': 0, 'volume_ratio': 1.0}
                continue

            close = df['close']
            # RSI(12)
            delta = close.diff()
            gain = delta.where(delta > 0, 0).rolling(12).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(12).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - (100 / (1 + rs))
            rsi_12 = float(rsi.iloc[-1]) if not np.isnan(rsi.iloc[-1]) else 50.0

            # MACD
            ema12 = close.ewm(span=12).mean()
            ema26 = close.ewm(span=26).mean()
            macd_line = ema12 - ema26
            signal_line = macd_line.ewm(span=9).mean()
            macd_val = float((macd_line.iloc[-1] - signal_line.iloc[-1]) / close.iloc[-1] * 100)

            # 均线
            sma_5 = float(close.rolling(5).mean().iloc[-1])
            sma_20 = float(close.rolling(20).mean().iloc[-1])

            # 量比
            vol_ma5 = df['volume'].rolling(5).mean().iloc[-1]
            vol_ratio = float(df['volume'].iloc[-1] / vol_ma5) if vol_ma5 > 0 else 1.0

            stock['technical'] = {
                'rsi_12': rsi_12,
                'macd': macd_val,
                'sma_5': sma_5,
                'sma_20': sma_20,
                'volume_ratio': vol_ratio,
            }
            stock['current_price'] = float(close.iloc[-1])

        return {
            'macro_indicators': macro_indicators,
            'industry_returns': industry_returns,
            'industry_names': industries,
            'stocks': stocks,
            'start_date': start_date,
            'end_date': end_date
        }

    def run_analysis(self, days: int = 250, run_backtest: bool = False,
                     top_k: int = 5) -> Dict:
        """运行完整分析流程"""
        logger.info("=" * 50)
        logger.info("股票智能选择系统 v2.3（量化魔方版）")
        logger.info("=" * 50)

        # 1. 加载数据
        data = self.load_market_data(days)

        # 2. 宏观分析
        logger.info("正在分析市场宏观状况...")
        market_analysis = self._analyze_market(data)

        # 3. 筛选股票池
        logger.info("正在筛选股票池...")
        stock_pool = self._filter_stock_pool(data['stocks'])
        logger.info(f"筛选后股票池: {len(stock_pool)}只")

        # 4. 评分
        logger.info("正在评分股票...")
        stock_scores = self._score_stocks(stock_pool, market_analysis)

        # 4.5 量化魔方分析 + 评分融合（v2.3，对标幻方AI量化方法论）
        cube_analysis = self._run_quant_cube(stock_pool, data, stock_scores)

        # 5. 组合优化
        logger.info("正在优化组合配置...")
        allocations = self._optimize_portfolio(stock_scores, market_analysis)

        # 6. 回测（可选）
        backtest_result = None
        if run_backtest:
            logger.info("正在运行回测...")
            backtest_result = self._run_backtest(stock_scores, data, top_k)

        # 7. 生成报告
        logger.info("正在生成报告...")
        reports = self.report_generator.generate_all_reports(
            stock_scores, allocations, market_analysis,
            cube_analysis=cube_analysis
        )

        return {
            'stock_scores': stock_scores,
            'allocations': allocations,
            'market_analysis': market_analysis,
            'cube_analysis': cube_analysis,
            'reports': reports,
            'backtest_result': backtest_result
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

        logger.info(f"经济周期: {regime.value}, 市场状态: {market_regime.value}")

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
            try:
                financial = FinancialMetrics(
                    roe=float(stock.get('roe', 0)),
                    pe=float(stock.get('pe', 0)),
                    pb=float(stock.get('pb', 0)),
                    dividend_yield=float(stock.get('dividend_yield', 0)),
                    revenue_growth_yoy=float(stock.get('revenue_growth_yoy', 0)),
                    profit_growth_yoy=float(stock.get('profit_growth_yoy', 0)),
                    debt_to_asset=float(stock.get('debt_to_asset', 0)),
                    current_ratio=float(stock.get('current_ratio', 0))
                )

                technical_data = stock.get('technical', {})
                technical = TechnicalIndicators(
                    rsi_12=float(technical_data.get('rsi_12', 50)),
                    macd=float(technical_data.get('macd', 0)),
                    sma_5=float(technical_data.get('sma_5', 0)),
                    sma_20=float(technical_data.get('sma_20', 0)),
                    volume_ratio=float(technical_data.get('volume_ratio', 1.0))
                )

                score = self.multi_factor_scorer.score_stock(
                    stock_code=stock['code'],
                    stock_name=stock.get('name', stock['code']),
                    financial=financial,
                    technical=technical,
                    market_score=50.0,
                    ai_score=50.0,
                    news_score=50.0,
                    current_price=float(stock.get('current_price', 20.0))
                )

                # v2.2 中国国情调整（政策/日历/资金信号/风险）
                base_score = score.total_score
                china_result = self.china_adjuster.adjust_score(
                    base_score=base_score,
                    stock_code=stock['code'],
                    industry=stock.get('industry', ''),
                    stock_data=stock
                )
                score.total_score = china_result.adjusted_score

                # 记录调整明细（供报告使用）
                if not hasattr(score, 'china_notes'):
                    score.china_notes = []
                score.china_notes = china_result.notes
                score.china_adjustment = china_result.total_adjustment

                stock_scores.append(score)
            except (KeyError, ValueError, TypeError) as e:
                logger.warning(f"股票 {stock.get('code', '?')} 评分失败: {e}")
                continue

        return stock_scores

    def _run_quant_cube(self, stock_pool: List[Dict], data: Dict,
                        stock_scores: List) -> Optional[CubeAnalysis]:
        """
        运行量化魔方并融合评分（v2.3）

        流程：
        1. 获取股票池行情数据
        2. 运行魔方引擎（因子库→IC评估→策略工厂→风险预算）
        3. 按 fusion_alpha 融合到现有评分
        """
        if not self.config.quant_cube.enable:
            return None

        logger.info("正在运行量化魔方分析...")

        # 获取行情数据
        price_data = {}
        for stock in stock_pool:
            code = stock.get('code', '')
            if not code:
                continue
            df = self.data_source.get_daily_data(
                code, data['start_date'], data['end_date']
            )
            if not df.empty:
                price_data[code] = df

        if not price_data:
            logger.warning("量化魔方：无行情数据，跳过")
            return None

        try:
            cube_analysis = self.quant_cube_engine.analyze(stock_pool, price_data)
        except Exception as e:
            logger.warning(f"量化魔方运行失败（不影响主流程）: {e}")
            return None

        if cube_analysis is None:
            return None

        # 融合评分
        alpha = self.config.quant_cube.fusion_alpha
        score_map = {s.stock_code: s for s in stock_scores}
        fused_count = 0
        for code, cube_result in cube_analysis.scores.items():
            score = score_map.get(code)
            if score is None:
                continue
            score.cube_score = cube_result.ensemble_score
            score.cube_rank = cube_result.cube_rank
            score.cube_risk_budget = cube_result.risk_budget
            score.cube_notes = cube_result.notes
            score.total_score = QuantCubeEngine.fuse_scores(
                score.total_score, cube_result.ensemble_score, alpha)
            fused_count += 1

        logger.info(f"量化魔方融合完成: {fused_count}只股票, "
                    f"融合权重α={alpha:.0%}, "
                    f"熔断策略{len(cube_analysis.breakers_tripped)}个")
        return cube_analysis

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

    def _run_backtest(self, stock_scores: List, data: Dict, top_k: int = 5):
        """运行回测"""
        # 构建价格数据
        price_data = {}
        for stock in data['stocks']:
            code = stock.get('code', '')
            if not code:
                continue
            df = self.data_source.get_daily_data(
                code, data['start_date'], data['end_date']
            )
            if not df.empty:
                price_data[code] = df

        # 构建评分字典
        scores_dict = {s.stock_code: s.total_score for s in stock_scores}

        # 运行回测
        bt_config = BacktestConfig(
            initial_capital=1_000_000,
            stop_loss_pct=self.config.scoring.stop_loss_pct,
            take_profit_pct=self.config.scoring.take_profit_pct,
        )
        engine = BacktestEngine(self.config, bt_config)
        result = engine.run(price_data, scores_dict, top_k=top_k)

        return result


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='股票智能选择系统 v2.1')
    parser.add_argument('--days', type=int, default=250, help='分析天数')
    parser.add_argument('--config', type=str, help='配置文件路径（支持JSON/YAML）')
    parser.add_argument('--source', type=str, default='simulated',
                        choices=['simulated', 'akshare'],
                        help='数据源类型')
    parser.add_argument('--backtest', action='store_true', help='是否运行回测')
    parser.add_argument('--top-k', type=int, default=5, help='回测持有股票数')
    parser.add_argument('--verbose', action='store_true', help='详细日志输出')
    args = parser.parse_args()

    # 初始化日志
    import logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    init_logging(level=log_level)

    # 加载配置
    config = Config.load(args.config) if args.config else Config()
    set_config(config)

    # 创建数据源
    data_source = create_data_source(args.source)

    # 创建系统
    system = StockSelectionSystem(config, data_source)

    logger.info("=" * 60)
    logger.info("股票智能选择系统 v2.3（量化魔方版）")
    logger.info("=" * 60)

    # 运行分析
    result = system.run_analysis(
        days=args.days,
        run_backtest=args.backtest,
        top_k=args.top_k
    )

    logger.info("")
    logger.info("=" * 60)
    logger.info("分析完成！")
    logger.info("=" * 60)

    # 输出报告路径
    logger.info("生成的报告:")
    for name, path in result['reports'].items():
        logger.info(f"  - {name}: {path}")

    # 输出推荐股票
    logger.info("")
    logger.info("推荐股票 (Top 5):")
    sorted_scores = sorted(result['stock_scores'],
                           key=lambda x: x.total_score, reverse=True)[:5]

    for i, score in enumerate(sorted_scores, 1):
        logger.info(f"  {i}. {score.stock_name} ({score.stock_code}): "
                    f"{score.total_score:.1f}分 | {score.get_recommendation()} | "
                    f"信心度: {score.confidence:.0%}")
        # 显示量化魔方评分（v2.3）
        if getattr(score, 'cube_score', 0):
            logger.info(f"     魔方分: {score.cube_score:.1f} "
                        f"(排名#{score.cube_rank}, "
                        f"风险预算{score.cube_risk_budget:.1%})")
        # 显示中国国情调整明细
        china_adj = getattr(score, 'china_adjustment', 0)
        if china_adj and abs(china_adj) > 0.5:
            logger.info(f"     国情调整: {china_adj:+.1f}分")
        for note in getattr(score, 'china_notes', []):
            logger.info(f"     - {note}")

    # 输出量化魔方摘要（v2.3）
    cube = result.get('cube_analysis')
    if cube is not None:
        logger.info("")
        logger.info("量化魔方 (对标幻方AI量化方法论):")
        logger.info(f"  覆盖{cube.n_stocks}只股票, "
                    f"IC评估{cube.n_sample_dates}个采样日")
        # Top3有效因子
        top_factors = sorted(cube.factor_ic.items(),
                             key=lambda x: abs(x[1].get('ic_ir', 0)),
                             reverse=True)[:3]
        for name, info in top_factors:
            logger.info(f"  有效因子: {name} IC={info['ic_mean']:.3f} "
                        f"ICIR={info['ic_ir']:.3f}")
        # 策略权重
        weight_str = ', '.join(f"{k}{v:.0%}"
                               for k, v in cube.strategy_weights.items())
        logger.info(f"  策略权重: {weight_str}")
        if cube.breakers_tripped:
            logger.info(f"  ⚠️ 熔断策略: {', '.join(cube.breakers_tripped)}")

    # 输出A股市场特征提示
    logger.info("")
    logger.info("A股市场特征提示:")
    from datetime import date as _date
    today = _date.today()
    calendar_effects = system.china_adjuster.calendar_analyzer.analyze(today)
    if calendar_effects:
        for effect in calendar_effects:
            logger.info(f"  [{effect.name}] {effect.description} "
                        f"({effect.score_adjustment:+.1f}分)")
    else:
        logger.info("  当前无特殊日历效应")

    # 输出组合配置
    logger.info("")
    logger.info("组合配置:")
    for allocation in result['allocations'][:5]:
        logger.info(f"  {allocation.stock_name}: {allocation.weight:.1%}")

    # 输出回测结果
    if result.get('backtest_result'):
        bt = result['backtest_result']
        logger.info("")
        logger.info("回测结果:")
        logger.info(f"  总收益率: {bt.total_return:.2%}")
        logger.info(f"  年化收益: {bt.annual_return:.2%}")
        logger.info(f"  夏普比率: {bt.sharpe_ratio:.2f}")
        logger.info(f"  最大回撤: {bt.max_drawdown:.2%}")
        logger.info(f"  交易次数: {bt.total_trades}")
        logger.info(f"  胜率: {bt.win_rate:.1%}")


if __name__ == '__main__':
    main()
