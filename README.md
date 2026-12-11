# 股票智能选择系统

基于多层次分析架构的智能股票筛选系统，整合了宏观分析、行业轮动、多因子评分和AI驱动分析，针对中国A股市场特色深度定制，并引入对标幻方量化的量化魔方引擎。

## ✨ 系统特点

### 多层次分析架构
- **宏观层**: 市场周期识别（复苏、过热、滞胀、衰退）
- **行业层**: 行业生命周期分析和配置优化
- **个股层**: 多因子综合评分 + 中国国情调整 + 量化魔方融合

### 先进的技术支持
- **3S-Trader框架**: 多LLM驱动的股票评分、策略和选择
- **Hierarchical AI Multi-Agent**: 宏观-行业-个股三层分析
- **QuantConnect Algorithm Framework**: 模块化、可插拔的设计
- **aimoon量化系统**: XGBoost/LightGBM集成学习 + Alpha Zoo因子库

### v2.3 新增特性 — 量化魔方引擎 🎲（对标梁文锋/幻方量化AI量化方法论）
- ✅ **三层策略池架构**: 因子库（底层）→ 策略工厂（中层）→ CVaR风险预算+熔断（顶层）
- ✅ **17因子四维立方体**: 价量40% / 基本面30% / 另类数据20% / 聪明钱10%（对标幻方因子构成）
- ✅ **6子策略工厂**: 动量/反转/价值/质量/成长/聪明钱，ICIR驱动动态集成权重
- ✅ **因子有效性评估**: 滚动截面Rank IC（Spearman）+ ICIR信息比率
- ✅ **策略熔断机制**: 连续负IC达阈值自动剔除（权重归零）
- ✅ **集中度风控**: 单策略权重上限50%，water-filling再分配（多策略有机组合）
- ✅ **CVaR风险预算**: 年化波动率+95%CVaR，目标波动率倒数加权
- ✅ **评分融合**: final = (1-α)×基础分 + α×魔方分（α可配置，默认0.30）
- ✅ **聪明钱维度**: 对接v2.2中国国情模块（北向资金/两融/增减持/产业政策）
- ✅ **完全确定性**: 无随机数，相同输入→相同输出
- ✅ **141个单元测试**: 覆盖因子提取/IC评估/策略工厂/熔断/风险预算/融合

### v2.2 特性 — 中国国情定制算法 🇨🇳
- ✅ **A股交易规则引擎**: 板块识别（主板/创业板/科创板/北交所）、差异化涨跌停幅度（±10%/±20%/±30%）、ST股±5%、T+1约束
- ✅ **回测执行约束**: 涨停无法买入、跌停无法卖出（止损失效模拟）、T+1显式校验
- ✅ **产业政策因子**: 22个行业的政策支持度映射（半导体国产替代/双碳/信创/中特估等）
- ✅ **政策事件日历**: 两会、中央经济工作会议、政治局会议等政策窗口期识别
- ✅ **A股日历效应**: 春节红包行情、年末商誉暴雷、财报季风险、季末资金面紧张
- ✅ **中国资金信号**: 北向资金、两融余额、重要股东增减持、龙虎榜、大宗交易
- ✅ **中国特有风险标记**: 商誉减值、股票质押、减持计划、ST退市、立案调查
- ✅ **评分调整器**: 政策/日历/资金/风险四维度调整（上限±10分，防止喧宾夺主）
- ✅ **89个单元测试**: 覆盖交易规则、政策因子、日历效应、资金信号、风险识别、回测约束

### v2.1 特性
- ✅ **确定性评分**: 修复随机评分问题，相同输入产生相同输出
- ✅ **回测引擎**: 支持止损/止盈/再平衡的完整回测
- ✅ **真实数据源**: 支持akshare A股实时数据
- ✅ **YAML配置**: 支持JSON/YAML双格式配置文件
- ✅ **日志系统**: 结构化日志替代print

## 🇨🇳 中国国情定制模块

A股市场有独特的制度环境和运行规律，通用量化模型直接套用会失效。本系统针对性定制：

| A股特色 | 定制算法 | 模块 |
|---------|---------|------|
| 涨跌停板制度 | 板块差异化幅度计算+涨停拒买/跌停拒卖 | `china_rules.py` |
| T+1交易 | 当日买入次日才能卖出（回测显式校验） | `china_rules.py` |
| 政策市 | 22行业政策支持度+政策事件日历 | `china_analyzer.py` |
| 日历效应 | 春节红包/年末暴雷/财报季/季末资金面 | `china_analyzer.py` |
| 资金行为 | 北向资金/两融/增减持/龙虎榜/大宗交易 | `china_analyzer.py` |
| 特有风险 | 商誉/质押/减持/ST/立案调查五类标记 | `china_analyzer.py` |

### 评分调整公式

```
adjusted_score = base_score
               + policy_adjustment    (±3分, 产业政策)
               + calendar_adjustment  (±4分, 日历效应)
               + signal_adjustment    (±5分, 资金信号)
               + risk_penalties       (≤0分, 风险扣分)

总调整幅度限制: ±10分（防止国情因子主导评分）
```

### 配置示例（config.yaml）

```yaml
china_market:
  enable_policy_factor: true      # 产业政策因子
  enable_calendar_effect: true    # 日历效应
  enable_capital_signal: true     # 资金行为信号
  enable_risk_flag: true          # 特有风险标记
  enable_price_limit: true        # 涨跌停约束（回测）
  policy_max_adjust: 3.0
  calendar_max_adjust: 4.0
  signal_max_adjust: 5.0
  total_max_adjust: 10.0
```

## 📦 安装依赖

```bash
pip install -r requirements.txt

# 如需真实数据源（可选）
pip install akshare
```

## 🚀 使用方法

### 基本用法

```bash
# 运行完整分析（模拟数据）
python -m src

# 使用akshare真实数据
python -m src --source akshare

# 运行回测
python -m src --backtest --top-k 5

# 指定分析天数
python -m src --days 365

# 使用自定义配置（支持JSON/YAML）
python -m src --config config.yaml

# 详细日志
python -m src --verbose
```

### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--days` | 分析天数 | 250 |
| `--config` | 配置文件路径 | 无 |
| `--source` | 数据源（simulated/akshare） | simulated |
| `--backtest` | 是否运行回测 | False |
| `--top-k` | 回测持有股票数 | 5 |
| `--verbose` | 详细日志 | False |

### Python API

```python
from src import StockSelectionSystem, Config
from src.data.source import create_data_source

# 创建配置
config = Config.load('config.yaml')

# 创建数据源
data_source = create_data_source('akshare')  # 或 'simulated'

# 创建系统
system = StockSelectionSystem(config, data_source)

# 运行分析（含回测）
result = system.run_analysis(days=250, run_backtest=True, top_k=5)

# 查看结果
print(f"推荐股票: {len(result['stock_scores'])}只")
print(f"组合配置: {len(result['allocations'])}个仓位")
if result['backtest_result']:
    bt = result['backtest_result']
    print(f"回测收益: {bt.total_return:.2%}")
```

### 运行测试

```bash
# 全部测试（89个用例）
python -m unittest discover tests -v

# 仅核心模块
python -m unittest tests.test_core -v

# 仅中国国情模块
python -m unittest tests.test_china_market -v
```

## 📊 输出报告

系统生成以下报告：

1. **stock_recommendation_*.md** - 股票推荐报告
2. **portfolio_allocation_*.md** - 组合配置报告
3. **quant_cube_*.md** - 量化魔方报告 ⭐NEW v2.3（因子IC表/策略权重/熔断状态/魔方评分榜单）

## 📈 算法说明

### 综合评分公式

```
Total Score = 
    0.30 × Fundamental_Score +
    0.25 × Technical_Score +
    0.20 × News_Score +
    0.15 × Market_Score +
    0.10 × AI_Prediction_Score
```

### 因子评分（确定性）

每个因子定义四档阈值（excellent/good/average/poor），
通过线性插值得到0-100分。正向因子值越大分越高，
反向因子（PE/PB等）值越小分越高。

### Kelly准则仓位计算

```
Kelly Fraction = W - [(1-W) / R]
```

Where:
- W = 胜率
- R = 盈亏比

### 量化魔方融合评分（v2.3）

```
Cube_Score = Σ (Strategy_Weight_s × Strategy_Score_s)
    策略权重 ∝ max(0, ICIR_s)，单策略上限50%，熔断策略归零

Final_Score = (1 - α) × Base_Score + α × Cube_Score
    α = fusion_alpha（默认0.30）
    Base_Score = 多因子评分 + 中国国情调整
```

因子维度权重对标幻方公开构成：价量40% / 基本面30% / 另类20% / 聪明钱10%。
IC评估采用滚动截面Spearman秩相关，ICIR=IC均值/IC标准差。

## 📁 项目结构

```
stock-selection-system/
├── src/
│   ├── __init__.py
│   ├── __main__.py          # 主程序入口
│   ├── config.py            # 配置管理（JSON/YAML）
│   ├── models.py            # 数据模型
│   ├── core/
│   │   ├── macro_analyzer.py      # 宏观分析
│   │   ├── industry_rotator.py    # 行业轮动
│   │   ├── multi_factor_scorer.py # 多因子评分
│   │   ├── ai_analyzer.py         # AI分析
│   │   ├── portfolio_optimizer.py # 组合优化
│   │   ├── backtest.py            # 回测引擎（含涨跌停约束）
│   │   ├── china_rules.py         # A股交易规则 ⭐NEW v2.2
│   │   ├── china_analyzer.py      # 中国国情分析 ⭐NEW v2.2
│   │   └── quant_cube.py          # 量化魔方引擎 ⭐NEW v2.3
│   ├── data/
│   │   ├── loader.py
│   │   └── source.py              # 数据源抽象
│   ├── services/
│   │   └── scheduler.py
│   ├── utils/
│   │   ├── helpers.py
│   │   └── logger.py              # 日志模块
│   └── output/
│       └── report_generator.py
├── tests/
│   ├── test_core.py               # 核心模块测试（27个）
│   ├── test_china_market.py       # 中国国情测试（62个）⭐NEW v2.2
│   └── test_quant_cube.py         # 量化魔方测试（52个）⭐NEW v2.3
├── output/
├── cache/
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
├── USAGE.md
└── CHANGELOG.md
```

## 📝 许可证

MIT License

---

**版本**: 2.2.0（中国国情定制版）  
**最后更新**: 2026-12-10
