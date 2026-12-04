"""
AI驱动分析引擎
===============

实现多LLM Agent协作的股票分析系统。
整合3S-Trader框架的多维度分析能力。
"""

from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass

from src.config import Config, get_config
from src.models import StockInfo, FinancialMetrics, TechnicalIndicators, StockScore, SignalType


@dataclass
class StockAnalysisReport:
    """股票分析报告"""
    stock_code: str
    stock_name: str
    report_type: str
    content: str
    score: float = 0.0
    confidence: float = 0.0
    timestamp: datetime = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()


@dataclass
class MultiDimensionalScore:
    """多维度评分"""
    stock_code: str
    stock_name: str
    fundamental_score: float = 0.0
    technical_score: float = 0.0
    news_score: float = 0.0
    report_score: float = 0.0
    combined_score: float = 0.0


class LLMNewsAgent:
    """新闻分析Agent"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
    
    def analyze_news(self, stock_code: str, stock_name: str,
                     news_items: List[Dict]) -> StockAnalysisReport:
        """分析新闻情绪"""
        if not news_items:
            return StockAnalysisReport(
                stock_code=stock_code,
                stock_name=stock_name,
                report_type='news',
                content="无相关新闻数据",
                score=50.0,
                confidence=0.0
            )
        
        positive_count = sum(1 for n in news_items if n.get('sentiment', 'neutral') == 'positive')
        negative_count = sum(1 for n in news_items if n.get('sentiment', 'neutral') == 'negative')
        neutral_count = len(news_items) - positive_count - negative_count
        
        total = len(news_items)
        sentiment_score = (positive_count * 100 + neutral_count * 50 - negative_count * 50) / total
        
        content = f"分析 period：最近{total}条新闻"
        if positive_count > negative_count:
            content += f"，情绪偏向积极（积极: {positive_count}，消极: {negative_count}）"
        elif negative_count > positive_count:
            content += f"，情绪偏向消极（积极: {positive_count}，消极: {negative_count}）"
        else:
            content += f"，情绪中性（积极: {positive_count}，消极: {negative_count}）"
        
        return StockAnalysisReport(
            stock_code=stock_code,
            stock_name=stock_name,
            report_type='news',
            content=content,
            score=sentiment_score,
            confidence=0.7
        )


class LLMFundamentalAgent:
    """基本面分析Agent"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
    
    def analyze_fundamentals(self, stock_info: StockInfo,
                             financial: FinancialMetrics) -> StockAnalysisReport:
        """分析基本面"""
        scores = []
        
        if financial.roe > 15:
            scores.append(100)
        elif financial.roe > 10:
            scores.append(80)
        elif financial.roe > 5:
            scores.append(60)
        else:
            scores.append(40)
        
        if financial.revenue_growth_yoy > 20:
            scores.append(100)
        elif financial.revenue_growth_yoy > 10:
            scores.append(80)
        elif financial.revenue_growth_yoy > 0:
            scores.append(60)
        else:
            scores.append(40)
        
        if 10 < financial.pe < 30:
            scores.append(80)
        elif financial.pe <= 10:
            scores.append(90)
        elif financial.pe < 50:
            scores.append(60)
        else:
            scores.append(40)
        
        if financial.debt_to_asset < 50:
            scores.append(90)
        elif financial.debt_to_asset < 70:
            scores.append(70)
        else:
            scores.append(50)
        
        average_score = sum(scores) / len(scores) if scores else 50.0
        
        content = f"""
公司基本面分析报告

【公司概况】
- 股票名称: {stock_info.name}
- 所属行业: {stock_info.industry}
- 市值规模: {stock_info.market_cap:.2f}亿元

【盈利能力】
- ROE: {financial.roe:.1f}%
- 净利润率: {financial.net_profit_margin:.1f}%
- 股息率: {financial.dividend_yield:.2f}%

【增长能力】
- 营收同比增长: {financial.revenue_growth_yoy:.1f}%
- 利润同比增长: {financial.profit_growth_yoy:.1f}%

【估值水平】
- 市盈率(PE): {financial.pe:.1f}
- 市净率(PB): {financial.pb:.1f}

【财务健康度】
- 资产负债率: {financial.debt_to_asset:.1f}%

【综合评价】
"""
        
        if average_score >= 80:
            content += "公司基本面优秀，具备长期投资价值。"
        elif average_score >= 60:
            content += "公司基本面良好，具备一定投资价值。"
        elif average_score >= 40:
            content += "公司基本面一般，需谨慎对待。"
        else:
            content += "公司基本面较弱，建议回避。"
        
        return StockAnalysisReport(
            stock_code=stock_info.code,
            stock_name=stock_info.name,
            report_type='fundamental',
            content=content.strip(),
            score=average_score,
            confidence=0.8
        )


class LLMTechnicalAgent:
    """技术面分析Agent"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
    
    def analyze_technicals(self, stock_code: str, stock_name: str,
                           technical: TechnicalIndicators) -> StockAnalysisReport:
        """分析技术面"""
        scores = []
        
        rsi = technical.rsi_12
        if 40 < rsi < 60:
            scores.append(70)
        elif 30 < rsi < 70:
            scores.append(60)
        elif rsi < 30:
            scores.append(80)
        else:
            scores.append(50)
        
        if technical.macd > technical.macd_signal and technical.macd_hist > 0:
            scores.append(75)
        elif technical.macd > technical.macd_signal:
            scores.append(65)
        elif technical.macd > 0:
            scores.append(55)
        else:
            scores.append(45)
        
        if technical.sma_5 > technical.sma_20 > technical.sma_60:
            scores.append(85)
        elif technical.sma_5 > technical.sma_20:
            scores.append(70)
        elif technical.sma_20 > technical.sma_60:
            scores.append(60)
        else:
            scores.append(40)
        
        if technical.volume_ratio > 1.5:
            scores.append(80)
        elif technical.volume_ratio > 1.0:
            scores.append(60)
        elif technical.volume_ratio > 0.8:
            scores.append(40)
        else:
            scores.append(20)
        
        average_score = sum(scores) / len(scores) if scores else 50.0
        
        content = f"""
技术面分析报告

【关键指标】
- RSI(12): {technical.rsi_12:.1f}
- MACD: {technical.macd:.4f}
- MACD信号线: {technical.macd_signal:.4f}
- MACD柱: {technical.macd_hist:.4f}

【均线系统】
- 5日均线: {technical.sma_5:.2f}
- 20日均线: {technical.sma_20:.2f}
- 60日均线: {technical.sma_60:.2f}

【量能指标】
- 量比: {technical.volume_ratio:.2f}

【技术形态】
"""
        
        if average_score >= 70:
            content += "技术形态向好，显示上升趋势。"
        elif average_score >= 50:
            content += "技术形态中性，建议观望。"
        else:
            content += "技术形态疲软，需谨慎对待。"
        
        return StockAnalysisReport(
            stock_code=stock_code,
            stock_name=stock_name,
            report_type='technical',
            content=content.strip(),
            score=average_score,
            confidence=0.75
        )


class LLMScoreAgent:
    """综合评分Agent"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.scoring_config = self.config.scoring
    
    def score_stock(self, stock_code: str, stock_name: str,
                   fundamental_report: StockAnalysisReport,
                   technical_report: StockAnalysisReport,
                   news_report: StockAnalysisReport) -> MultiDimensionalScore:
        """综合评分"""
        fundamental_score = fundamental_report.score
        technical_score = technical_report.score
        news_score = news_report.score
        report_score = (fundamental_score + technical_score) / 2
        
        combined_score = (
            self.scoring_config.fundamental_weight * fundamental_score +
            self.scoring_config.technical_weight * technical_score +
            self.scoring_config.news_weight * news_score +
            0.10 * report_score
        )
        
        return MultiDimensionalScore(
            stock_code=stock_code,
            stock_name=stock_name,
            fundamental_score=fundamental_score,
            technical_score=technical_score,
            news_score=news_score,
            report_score=report_score,
            combined_score=combined_score
        )


class AIAnalyzer:
    """AI分析引擎主类"""
    
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.news_agent = LLMNewsAgent(config)
        self.fundamental_agent = LLMFundamentalAgent(config)
        self.technical_agent = LLMTechnicalAgent(config)
        self.score_agent = LLMScoreAgent(config)
    
    def analyze_stock(self, stock_info: StockInfo, financial: FinancialMetrics,
                      technical: TechnicalIndicators, news_items: List[Dict]) -> StockScore:
        """分析单只股票"""
        fundamental_report = self.fundamental_agent.analyze_fundamentals(stock_info, financial)
        technical_report = self.technical_agent.analyze_technicals(stock_info.code, stock_info.name, technical)
        news_report = self.news_agent.analyze_news(stock_info.code, stock_info.name, news_items)
        
        multi_score = self.score_agent.score_stock(
            stock_info.code, stock_info.name,
            fundamental_report, technical_report, news_report
        )
        
        return StockScore(
            stock_code=stock_info.code,
            stock_name=stock_info.name,
            fundamental_score=multi_score.fundamental_score,
            technical_score=multi_score.technical_score,
            news_score=multi_score.news_score,
            market_score=70.0,
            ai_prediction_score=multi_score.combined_score,
            total_score=multi_score.combined_score,
            rank=0,
            percentile=0.0,
            signal=SignalType.BUY if multi_score.combined_score >= 60 else SignalType.HOLD,
            confidence=0.8,
            entry_price=0.0,
            stop_loss_price=0.0,
            take_profit_price=0.0,
            analysis_summary=fundamental_report.content[:200],
            investment_rationale=fundamental_report.content
        )
