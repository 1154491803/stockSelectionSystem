# 股票智能选择系统 - 使用文档

## 🚀 快速开始

### 安装步骤

1. 克隆项目或解压项目文件
2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 运行系统：
```bash
python3 src/__main__.py --days 250
```

## 📖 详细说明

### 1. 系统组成

股票智能选择系统由以下核心模块组成：

#### 1.1 宏观分析模块 (MacroAnalyzer)
分析宏观经济指标，判断经济周期阶段：
- CPI、PMI、M1/M2增速分析
- 经济周期分类（复苏、过热、滞胀、衰退）
- 行业配置权重计算

#### 1.2 行业轮动模块 (IndustryRotator)
分析行业生命周期和相对强度：
- 行业生命周期阶段判断
- 行业动量和相对强度计算
- 行业权重优化

#### 1.3 多因子评分模块 (MultiFactorScorer)
个股多维度评分系统：
- Alpha Zoo 452因子库
- 基本面、技术面、消息面评分
- 综合评分计算

#### 1.4 AI分析模块 (AIAnalyzer)
多LLM Agent协作分析：
- Fundamental Agent：基本面分析
- Technical Agent：技术面分析
- News Agent：新闻情绪分析
- Score Agent：综合评分

#### 1.5 组合优化模块 (PortfolioOptimizer)
仓位优化和风险控制：
- 均值方差优化
- Kelly准则计算
- 风险指标计算（VaR、最大回撤等）

#### 1.6 报告生成模块 (ReportGenerator)
生成投资报告：
- 股票推荐报告
- 组合配置报告
- 回测报告

### 2. 评分系统

#### 2.1 综合评分公式

```
Total Score = 
    0.30 × Fundamental_Score +
    0.25 × Technical_Score +
    0.20 × News_Score +
    0.15 × Market_Score +
    0.10 × AI_Prediction_Score
```

#### 2.2 Alpha Zoo因子库

系统集成了452个经典因子，分为5大类：

**基本面因子** (150+):
- 盈利能力: ROE、ROA、毛利率、净利润率
- 增长能力: 营收同比增长、利润同比增长
- 估值水平: PE、PB、PS、股息率
- 财务健康: 资产负债率、流动比率

**技术面因子** (120+):
- 动量指标: RSI、MACD、KDJ、CCI
- 均线系统: SMA、EMA
- 波动指标: ATR、布林带
- 量能指标: 量比、换手率

**资金流因子** (80+):
- 净流入
- 大单净流入
- 主力净流入

**动量因子** (50+):
- 相对强度
- 1个月/3个月/6个月动量

**其他因子** (52+):
- 市场结构因子
- 行业轮动因子
- 量化因子

### 3. 配置说明

#### 3.1 宏观配置
```python
pmi_threshold: 50.0           # PMI阈值
m1_m2_diff_threshold: 0.02    # M1/M2差异阈值
macro_weight: 0.6             # 宏观权重
momentum_weight: 0.4          # 动量权重
```

#### 3.2 评分配置
```python
fundamental_weight: 0.30      # 基本面权重
technical_weight: 0.25        # 技术面权重
news_weight: 0.20             # 消息面权重
min_roe: 10.0                 # 最小ROE
max_pe: 26.0                  # 最大PE
stop_loss_pct: 0.04           # 止损比例
take_profit_pct: 0.15         # 止盈比例
```

#### 3.3 组合配置
```python
max_position_pct: 0.15        # 最大仓位
max_positions: 10             # 最大持仓数
min_cash_pct: 0.0             # 最小现金
max_cash_pct: 0.3             # 最大现金
target_volatility: 0.20       # 目标波动率
kelly_fraction: 0.5           # Kelly比例
```

### 4. 运行示例

#### 4.1 基本运行
```bash
python3 src/__main__.py --days 250
```

#### 4.2 使用自定义配置
```python
from src.config import Config

config = Config()
config.scoring.max_pe = 30.0
config.scoring.min_roe = 12.0

system = StockSelectionSystem(config)
result = system.run_analysis(days=365)
```

#### 4.3 单独使用模块
```python
from src.macro_analyzer import MacroAnalyzer
from src.industry_rotator import IndustryRotator
from src.multi_factor_scorer import MultiFactorScorer

# 宏观分析
analyzer = MacroAnalyzer()
regime = analyzer.classify_regime(cpi_yoy=2.5, pmi=52, m1_growth=8, m2_growth=10)

# 行业轮动
rotator = IndustryRotator()
phases = rotator.analyze_industry_cycle(industry_returns, market_returns)

# 个股评分
scorer = MultiFactorScorer()
score = scorer.score_stock(stock_code, stock_name, financial, technical)
```

### 5. 输出说明

#### 5.1 股票推荐报告
包含以下内容：
- 推荐股票榜单 (Top 20)
- 评分详情 (各维度得分)
- 投资理由
- 交易建议 (买入价/止损价/止盈价)

#### 5.2 组合配置报告
包含以下内容：
- 总体配置 (股票/现金比例)
- 仓位分布 (各股票仓位)
- 预期收益
- 风险指标

### 6. 风险提示

1. **数据风险**: 历史数据不代表未来表现
2. **模型风险**: 模型假设可能不成立
3. **市场风险**: 市场波动可能导致亏损
4. **操作风险**: 手动干预可能影响结果

### 7. 常见问题

**Q: 如何添加自定义股票池？**
A: 修改 `src/__main__.py` 中的 `_load_sample_stocks` 方法

**Q: 如何调整评分权重？**
A: 修改 `src/config.py` 中的 `StockScoringConfig` 配置

**Q: 如何添加自定义因子？**
A: 在 `AlphaZoo` 类中添加因子定义，并在 `FactorScorer` 中添加评分逻辑

**Q: 系统支持哪些数据源？**
A: 当前使用模拟数据，可扩展接入akshare、tushare等数据源

---

**版本**: 2.0.0  
**最后更新**: 2026-12-04
