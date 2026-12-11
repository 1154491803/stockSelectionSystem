"""
配置管理模块
=============

提供系统配置的加载、管理和验证功能。
"""

import os
import json
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MacroConfig:
    """宏观分析配置"""
    pmi_threshold: float = 50.0
    m1_m2_diff_threshold: float = 0.02
    macro_weight: float = 0.6
    momentum_weight: float = 0.4
    
    # 经济周期行业分类
    recovery_sectors: list = field(default_factory=lambda: [
        '电子', '计算机', '通信', '机械', '汽车', '家电', '商贸零售', '非银金融'
    ])
    overheating_sectors: list = field(default_factory=lambda: [
        '煤炭', '石油石化', '基础化工', '钢铁', '有色金属', '建筑材料', '工业金属'
    ])
    stagflation_sectors: list = field(default_factory=lambda: [
        '公用事业', '食品饮料', '医药生物', '电力设备', '环保'
    ])
    recession_sectors: list = field(default_factory=lambda: [
        '公用事业', '食品饮料', '医药生物', '银行', '公路'
    ])


@dataclass
class StockScoringConfig:
    """个股评分配置"""
    # 评分维度权重
    fundamental_weight: float = 0.30
    technical_weight: float = 0.25
    news_weight: float = 0.20
    market_weight: float = 0.15
    ai_prediction_weight: float = 0.10
    
    # 基本面筛选条件
    min_roe: float = 10.0
    max_pe: float = 26.0
    min_dividend_yield: float = 1.5
    min_market_cap: float = 10.0
    max_market_cap: float = 10000.0
    
    # 技术指标参数
    rsi_overbought: int = 70
    rsi_oversold: int = 30
    
    # 交易参数
    entry_threshold: int = 55
    stop_loss_pct: float = 0.04
    take_profit_pct: float = 0.15


@dataclass
class PortfolioConfig:
    """组合配置"""
    max_position_pct: float = 0.15
    max_positions: int = 10
    min_cash_pct: float = 0.0
    max_cash_pct: float = 0.3
    target_volatility: float = 0.20
    max_drawdown_pct: float = 0.15
    kelly_fraction: float = 0.5


@dataclass
class ChinaMarketConfig:
    """
    中国国情市场配置（v2.2新增）

    针对A股市场特色的定制参数：
    - 政策因子开关与权重
    - 日历效应开关
    - 资金信号权重
    - 风险惩罚系数
    """
    # 开关
    enable_policy_factor: bool = True       # 产业政策因子
    enable_calendar_effect: bool = True     # 日历效应
    enable_capital_signal: bool = True      # 资金行为信号
    enable_risk_flag: bool = True           # 特有风险标记
    enable_price_limit: bool = True         # 涨跌停约束（回测）

    # 评分调整上限（防止国情因子喧宾夺主）
    policy_max_adjust: float = 3.0
    calendar_max_adjust: float = 4.0
    signal_max_adjust: float = 5.0
    total_max_adjust: float = 10.0

    # 风险惩罚系数
    goodwill_penalty: float = 1.0           # 商誉风险惩罚系数
    pledge_penalty: float = 1.0             # 质押风险惩罚系数
    st_penalty: float = 10.0                # ST惩罚
    investigation_penalty: float = 12.0     # 立案调查惩罚

    # 风险阈值
    goodwill_warning_ratio: float = 15.0    # 商誉/净资产警告阈值（%）
    pledge_warning_ratio: float = 50.0      # 质押比例警告阈值（%）


@dataclass
class QuantCubeConfig:
    """
    量化魔方配置（v2.3新增）

    对标梁文锋（幻方量化）AI量化方法论：
    - 因子维度权重对标其公开因子构成（价量40/基本面30/另类20）
    - 三层策略池：因子库 → 策略工厂（ICIR动态权重）→ CVaR风险预算+熔断
    """
    # 开关与融合
    enable: bool = True
    fusion_alpha: float = 0.30           # 魔方分融合权重 final=(1-α)×基础分+α×魔方分

    # 因子维度权重（对标幻方因子构成，总和=1.0）
    weight_price_volume: float = 0.40    # 价量因子
    weight_fundamental: float = 0.30     # 基本面因子
    weight_alternative: float = 0.20     # 另类数据因子
    weight_smart_money: float = 0.10     # 聪明钱因子（北向/两融/增减持）

    # IC评估参数
    ic_horizon_days: int = 20            # 前向收益窗口（交易日）
    ic_sample_interval: int = 10         # 采样间隔（交易日）
    min_sample_dates: int = 5            # 最少采样日期数（不足则跳过魔方）

    # 策略工厂
    breaker_consecutive_loss: int = 3    # 连续负IC期数≥此值 → 策略熔断
    max_strategy_weight: float = 0.50    # 单策略权重上限（集中度风控，对标多策略有机组合）

    # CVaR风险预算
    risk_target_vol: float = 0.20        # 目标年化波动率
    risk_base_budget: float = 0.10       # 基础风险预算
    risk_min_budget: float = 0.02        # 预算下限
    risk_max_budget: float = 0.25        # 预算上限


@dataclass
class DataConfig:
    """数据配置"""
    data_root: str = "data"
    cache_dir: str = "cache"
    output_dir: str = "output"
    kline_cache_ttl: int = 24
    factor_cache_ttl: int = 7 * 24
    history_days: int = 250
    forward_days: int = 20


@dataclass
class ModelConfig:
    """模型配置"""
    xgb_max_depth: int = 3
    xgb_min_child_weight: int = 50
    xgb_learning_rate: float = 0.01
    xgb_gamma: float = 1.0
    lgbm_max_depth: int = 3
    lgbm_learning_rate: float = 0.01
    min_ic: float = 0.01
    top_k_factors: int = 40
    overfitting_ratio_threshold: float = 5.0


@dataclass
class Config:
    """系统配置主类"""
    system_name: str = "股票智能选择系统"
    version: str = "2.3.0"
    
    macro: MacroConfig = field(default_factory=MacroConfig)
    scoring: StockScoringConfig = field(default_factory=StockScoringConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    china_market: ChinaMarketConfig = field(default_factory=ChinaMarketConfig)
    quant_cube: QuantCubeConfig = field(default_factory=QuantCubeConfig)
    
    # 市场状态配置
    market_regimes: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        'bull': {'weight': 1.0, 'advice': '积极建仓'},
        'bear': {'weight': 0.3, 'advice': '保持低仓位'},
        'sideways': {'weight': 0.7, 'advice': '谨慎操作'},
        'high_volatility': {'weight': 0.4, 'advice': '控制仓位'},
        'crisis': {'weight': 0.1, 'advice': '空仓观望'}
    })
    
    @classmethod
    def load(cls, config_path: Optional[str] = None) -> 'Config':
        """从配置文件加载配置（支持JSON和YAML）"""
        config = cls()
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 根据文件扩展名选择解析器
            if config_path.endswith(('.yaml', '.yml')):
                try:
                    import yaml
                    data = yaml.safe_load(content)
                except ImportError:
                    raise ImportError("YAML配置需要安装pyyaml: pip install pyyaml")
            else:
                data = json.loads(content)
            
            if data:
                config._load_from_dict(data)
        
        config._load_from_env()
        return config
    
    def _load_from_dict(self, data: Dict[str, Any]) -> None:
        """从字典加载配置（支持嵌套dataclass）"""
        from dataclasses import fields, is_dataclass

        for key, value in data.items():
            if hasattr(self, key):
                attr = getattr(self, key)
                if is_dataclass(attr) and isinstance(value, dict):
                    # 嵌套dataclass：逐字段加载，保留默认值
                    valid_names = {f.name for f in fields(attr)}
                    for field_name, field_value in value.items():
                        if field_name in valid_names:
                            setattr(attr, field_name, field_value)
                elif hasattr(attr, '_load_from_dict'):
                    attr._load_from_dict(value)
                else:
                    setattr(self, key, value)
    
    def _load_from_env(self) -> None:
        """从环境变量加载配置"""
        if os.getenv('SYSTEM_NAME'):
            self.system_name = os.getenv('SYSTEM_NAME')
        if os.getenv('DATA_ROOT'):
            self.data.data_root = os.getenv('DATA_ROOT')
    
    def save(self, config_path: str) -> None:
        """保存配置到文件（支持JSON和YAML）"""
        data = self._to_dict()
        
        if config_path.endswith(('.yaml', '.yml')):
            try:
                import yaml
                with open(config_path, 'w', encoding='utf-8') as f:
                    yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
            except ImportError:
                raise ImportError("YAML配置需要安装pyyaml: pip install pyyaml")
        else:
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _to_dict(self) -> Dict[str, Any]:
        """转换为字典（支持嵌套dataclass）"""
        from dataclasses import is_dataclass, asdict

        data = {}
        for key in dir(self):
            if not key.startswith('_'):
                attr = getattr(self, key)
                if is_dataclass(attr) and not isinstance(attr, type):
                    data[key] = asdict(attr)
                elif hasattr(attr, '_to_dict'):
                    data[key] = attr._to_dict()
                elif isinstance(attr, (str, int, float, bool, list, dict)):
                    data[key] = attr
        return data
    
    @property
    def cache_path(self) -> Path:
        """缓存目录路径"""
        return Path(self.data.cache_dir)
    
    @property
    def output_path(self) -> Path:
        """输出目录路径"""
        return Path(self.data.output_dir)


# 全局配置实例
_config: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """获取全局配置实例"""
    global _config
    if _config is None:
        _config = Config.load(config_path)
    return _config


def set_config(config: Config) -> None:
    """设置全局配置实例"""
    global _config
    _config = config
