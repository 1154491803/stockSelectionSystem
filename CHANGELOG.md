# 股票智能选择系统 - 完整项目

## 📦 项目信息

- **项目名称**: 股票智能选择系统
- **版本**: 2.0.0
- **文件大小**: 37KB
- **最后更新**: 2026-12-04

## ✨ 系统特点

### 多层次分析架构
- **宏观层**: 市场周期识别（复苏、过热、滞胀、衰退）
- **行业层**: 行业生命周期分析和配置优化
- **个股层**: 多因子综合评分

### 先进的技术支持
- **3S-Trader框架**: 多LLM驱动的股票评分、策略和选择
- **Hierarchical AI Multi-Agent**: 宏观-行业-个股三层分析
- **QuantConnect Algorithm Framework**: 模块化、可插拔的设计
- **aimoon量化系统**: XGBoost/LightGBM集成学习 + Alpha Zoo因子库

## 📊 系统架构

```
stock-selection-system/
├── src/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── models.py
│   ├── core/
│   │   ├── macro_analyzer.py      # 宏观分析模块
│   │   ├── industry_rotator.py    # 行业轮动模块
│   │   ├── multi_factor_scorer.py # 多因子评分模块
│   │   ├── ai_analyzer.py         # AI分析模块
│   │   └── portfolio_optimizer.py # 组合优化模块
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py              # 数据加载模块
│   ├── services/
│   │   ├── __init__.py
│   │   └── scheduler.py           # 定时任务调度
│   ├── utils/
│   │   ├── __init__.py
│   │   └── helpers.py             # 工具函数
│   ├── output/
│   │   ├── __init__.py
│   │   └── report_generator.py    # 报告生成模块
│   └── config/
│       └── __init__.py
├── output/
├── cache/
├── tests/
├── requirements.txt
├── README.md
└── ARCHITECTURE.md
```

## 🚀 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 运行系统

```bash
# 运行完整分析
python3 src/__main__.py --days 250

# 指定分析天数
python3 src/__main__.py --days 365
```

## 📈 评分系统

### 综合评分公式

```
Total Score = 
    0.30 × Fundamental_Score +
    0.25 × Technical_Score +
    0.20 × News_Score +
    0.15 × Market_Score +
    0.10 × AI_Prediction_Score
```

### Alpha Zoo因子库

系统集成了452个经典因子，分为以下几类：
- **基本面因子**: ROE、ROA、毛利率、净利润率、PE、PB、PS等
- **技术因子**: RSI、MACD、KDJ、CCI、布林带等
- **量价因子**: 量比、换手率、成交额
- **资金流因子**: 净流入、大单净流入、主力净流入
- **动量因子**: 相对强度、1个月/3个月/6个月动量

## 📊 报告输出

系统生成以下报告：

### 1. 股票推荐报告 (stock_recommendation_*.md)
- 推荐股票榜单
- 评分详情
- 详细分析
- 交易建议（买入价/止损价/止盈价）

### 2. 组合配置报告 (portfolio_allocation_*.md)
- 总体配置（股票仓位/现金仓位）
- 仓位分布表
- 预期收益率

## 🎯 示例输出

### 推荐股票 (Top 5)

| 排名 | 代码 | 名称 | 总分 | 推荐 | 信心度 |
|------|------|------|------|------|--------|
| 1 | 600887 | 伊利股份 | 53.5 | 持有观望 | 54% |
| 2 | 000651 | 格力电器 | 53.2 | 持有观望 | 54% |
| 3 | 601318 | 中国平安 | 51.6 | 持有观望 | 53% |
| 4 | 600036 | 招商银行 | 49.0 | 持有观望 | 51% |
| 5 | 601398 | 工商银行 | 47.8 | 持有观望 | 50% |

### 组合配置

- **股票仓位**: 90.0%
- **现金仓位**: 10.0%
- **预期收益率**: 0.90%

## 📚 核心模块说明

### MacroAnalyzer (宏观分析器)
- 市场周期分类（Merrill Lynch投资时钟）
- 行业配置权重计算
- 经济周期判断

### IndustryRotator (行业轮动分析器)
- 行业生命周期分析
- 行业相对强度计算
- 行业配置优化

### MultiFactorScorer (多因子评分器)
- Alpha Zoo因子库
- 基本面评分
- 技术面评分
- 综合评分计算

### AIAnalyzer (AI分析引擎)
- Fundamental Agent (基本面分析)
- Technical Agent (技术面分析)
- News Agent (新闻情绪分析)
- Score Agent (综合评分)

### PortfolioOptimizer (组合优化器)
- 均值方差优化
- Kelly准则计算
- 风险控制

### ReportGenerator (报告生成器)
- 股票推荐报告
- 组合配置报告
- 回测报告

## 🔧 配置选项

系统提供丰富的配置选项，包括：

- **宏观配置**: PMI阈值、M1/M2差异阈值、周期权重等
- **评分配置**: 评分维度权重、筛选条件、技术指标参数等
- **组合配置**: 最大仓位、最小现金、目标波动率等
- **数据配置**: 数据根目录、缓存目录、输出目录等
- **模型配置**: XGBoost/LightGBM参数、IC阈值等

## 📝 许可证

MIT License

---

**版本**: 2.0.0  
**最后更新**: 2026-12-04
