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

## 📦 安装依赖

```bash
pip install -r requirements.txt
```

## 🚀 使用方法

### 基本用法

```bash
# 运行完整分析
python -m src

# 指定分析天数
python -m src --days 365

# 使用自定义配置
python -m src --config config.yaml
```

### Python API

```python
from src.stock_selection_system import StockSelectionSystem
from src.config import Config

# 创建配置
config = Config()

# 创建系统
system = StockSelectionSystem(config)

# 运行分析
result = system.run_analysis(days=250)

# 查看结果
print(f"推荐股票: {len(result['stock_scores'])}只")
print(f"组合配置: {len(result['allocations'])}个仓位")
```

## 📊 输出报告

系统生成以下报告：

1. **stock_recommendation_*.md** - 股票推荐报告
2. **portfolio_allocation_*.md** - 组合配置报告
3. **backtest_report_*.md** - 回测报告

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
│   ├── __main__.py
│   ├── config.py
│   ├── models.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── macro_analyzer.py
│   │   ├── industry_rotator.py
│   │   ├── multi_factor_scorer.py
│   │   ├── ai_analyzer.py
│   │   └── portfolio_optimizer.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── services/
│   │   ├── __init__.py
│   │   └── scheduler.py
│   └── utils/
│       ├── __init__.py
│       └── helpers.py
├── tests/
├── output/
├── cache/
├── requirements.txt
├── README.md
└── ARCHITECTURE.md
```

## 📝 许可证

MIT License

---

**版本**: 2.0.0  
**最后更新**: 2026-12-03
