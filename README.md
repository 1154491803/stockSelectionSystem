# 股票智能选择系统

基于多层次分析架构的智能股票筛选系统，整合了宏观分析、行业轮动、多因子评分和AI驱动分析。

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

### v2.1 新增特性
- ✅ **确定性评分**: 修复随机评分问题，相同输入产生相同输出
- ✅ **回测引擎**: 支持止损/止盈/再平衡的完整回测
- ✅ **真实数据源**: 支持akshare A股实时数据
- ✅ **YAML配置**: 支持JSON/YAML双格式配置文件
- ✅ **单元测试**: 27个测试用例覆盖核心模块
- ✅ **日志系统**: 结构化日志替代print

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
python -m unittest tests.test_core -v
```

## 📊 输出报告

系统生成以下报告：

1. **stock_recommendation_*.md** - 股票推荐报告
2. **portfolio_allocation_*.md** - 组合配置报告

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
│   │   └── backtest.py            # 回测引擎 ⭐NEW
│   ├── data/
│   │   ├── loader.py
│   │   └── source.py              # 数据源抽象 ⭐NEW
│   ├── services/
│   │   └── scheduler.py
│   ├── utils/
│   │   ├── helpers.py
│   │   └── logger.py              # 日志模块 ⭐NEW
│   └── output/
│       └── report_generator.py
├── tests/
│   └── test_core.py               # 单元测试 ⭐NEW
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

**版本**: 2.1.0  
**最后更新**: 2026-12-09
