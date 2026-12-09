"""
中国国情分析模块
================

针对中国A股市场特色的分析算法，补充通用量化模型对中国市场的适配不足。

v2.2 新增 — 中国国情定制：
- 产业政策因子（政策市适配）
- 政策事件日历（两会/中央经济工作会议/政治局会议）
- A股日历效应（春节红包/年末商誉暴雷/财报季/季末资金面）
- 中国资金行为信号（北向资金/两融/增减持/龙虎榜/大宗交易）
- 企业性质因子（中特估/国资背景）
- 中国特有风险标记（商誉/质押/减持/退市风险）
- 综合评分调整器（将上述信号融入最终评分）

设计原则：
- 所有调整幅度有上限（±10分），避免国情因子喧宾夺主
- 确定性计算（无随机数），保证可复现
- 信号数据缺失时返回中性值（不惩罚不奖励）
"""

from datetime import datetime, date
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from src.config import Config, get_config
from src.utils.logger import get_logger
from src.core.china_rules import ChinaTradingRules, detect_board

logger = get_logger(__name__)


# ============================================================
# 1. 产业政策映射（政策市适配）
# ============================================================

# 行业政策支持度评分（0-100）
# 依据：国家"十四五"规划、产业政策目录、近期政策导向
# 注意：此为框架性映射，实际使用应接入实时政策数据库
POLICY_SECTOR_SUPPORT: Dict[str, Dict[str, Any]] = {
    # === 高支持度（国家战略重点）===
    '半导体': {'score': 95, 'policy': '国产替代/大基金', 'tag': '卡脖子攻关'},
    '电子': {'score': 85, 'policy': '电子信息制造业', 'tag': '数字经济'},
    '计算机': {'score': 85, 'policy': '信创/数字经济', 'tag': '自主可控'},
    '通信': {'score': 80, 'policy': '5G/6G/新基建', 'tag': '数字基建'},
    '电力设备': {'score': 90, 'policy': '双碳/新型电力系统', 'tag': '新能源'},
    '国防军工': {'score': 85, 'policy': '建军百年目标', 'tag': '军工'},
    '医药生物': {'score': 75, 'policy': '创新药/集采常态', 'tag': '大健康'},
    '机械设备': {'score': 80, 'policy': '工业母机/高端制造', 'tag': '制造升级'},
    # === 中等支持度 ===
    '汽车': {'score': 75, 'policy': '新能源汽车下乡/以旧换新', 'tag': '汽车消费'},
    '家用电器': {'score': 70, 'policy': '以旧换新/绿色智能', 'tag': '家电消费'},
    '有色金属': {'score': 70, 'policy': '战略资源保障', 'tag': '资源安全'},
    '基础化工': {'score': 60, 'policy': '高端化工材料', 'tag': '材料升级'},
    '食品饮料': {'score': 60, 'policy': '内需促进/消费复苏', 'tag': '大消费'},
    '商贸零售': {'score': 60, 'policy': '促进消费/即时零售', 'tag': '消费'},
    # === 稳定/中性 ===
    '银行': {'score': 55, 'policy': '金融服务实体/中特估', 'tag': '金融稳定'},
    '非银金融': {'score': 60, 'policy': '活跃资本市场', 'tag': '资本市场'},
    '公用事业': {'score': 55, 'policy': '电力改革/公用事业的价格机制', 'tag': '公用'},
    # === 限制/转型 ===
    '煤炭': {'score': 45, 'policy': '能源兜底但双碳约束', 'tag': '传统能源'},
    '石油石化': {'score': 50, 'policy': '能源安全', 'tag': '传统能源'},
    '钢铁': {'score': 45, 'policy': '产能调控/超低排放', 'tag': '传统制造'},
    '建筑材料': {'score': 40, 'policy': '地产链承压', 'tag': '地产链'},
    '房地产': {'score': 40, 'policy': '房住不炒/因城施策', 'tag': '地产'},
    '环保': {'score': 65, 'policy': '双碳/生态修复', 'tag': '绿色'},
    '农业': {'score': 60, 'policy': '种业振兴/粮食安全', 'tag': '粮食安全'},
}

# 概念主题政策支持（A股特有的概念炒作维度）
POLICY_CONCEPTS: Dict[str, Dict[str, Any]] = {
    '人工智能': {'score': 95, 'status': 'active', 'policy': 'AI+行动'},
    '芯片': {'score': 95, 'status': 'active', 'policy': '大基金/国产替代'},
    '新能源': {'score': 85, 'status': 'active', 'policy': '双碳目标'},
    '中特估': {'score': 80, 'status': 'active', 'policy': '中国特色估值体系'},
    '数字经济': {'score': 85, 'status': 'active', 'policy': '数字中国'},
    '军工': {'score': 80, 'status': 'active', 'policy': '百年军工'},
    '医药创新': {'score': 75, 'status': 'active', 'policy': '创新药支持'},
    '乡村振兴': {'score': 65, 'status': 'ongoing', 'policy': '乡村振兴规划'},
    '地产链': {'score': 35, 'status': 'weak', 'policy': '地产调控'},
}


# ============================================================
# 2. 政策事件日历
# ============================================================

# 中国特有政策事件（月份 → 事件列表）
POLICY_EVENTS_CALENDAR: Dict[int, List[Dict[str, str]]] = {
    1: [
        {'event': '地方两会密集召开', 'impact': '地方政策预期', 'direction': 'positive'},
        {'event': '证监会年度工作会议', 'impact': '资本市场政策基调', 'direction': 'neutral'},
    ],
    2: [
        {'event': '春节消费旺季', 'impact': '消费板块催化', 'direction': 'positive'},
        {'event': '中央一号文件发布', 'impact': '农业/乡村振兴', 'direction': 'positive'},
    ],
    3: [
        {'event': '全国两会', 'impact': '年度政策定调/GDP目标', 'direction': 'positive'},
        {'event': '政府工作报告', 'impact': '产业政策发布窗口', 'direction': 'positive'},
    ],
    4: [
        {'event': '中央政治局会议', 'impact': '经济政策微调', 'direction': 'neutral'},
        {'event': '一季报披露', 'impact': '业绩验证期', 'direction': 'neutral'},
    ],
    5: [
        {'event': 'Build China/科技展会密集', 'impact': '科技主题催化', 'direction': 'positive'},
    ],
    6: [
        {'event': '年中资金面趋紧', 'impact': '流动性压力', 'direction': 'negative'},
        {'event': '618消费节', 'impact': '电商/消费催化', 'direction': 'positive'},
    ],
    7: [
        {'event': '中央政治局会议（下半年定调）', 'impact': '下半年政策方向', 'direction': 'positive'},
        {'event': '中报预告季', 'impact': '业绩验证', 'direction': 'neutral'},
    ],
    8: [
        {'event': '暑期消费电子旺季', 'impact': '电子/消费催化', 'direction': 'positive'},
    ],
    9: [
        {'event': '国庆消费预期', 'impact': '消费/旅游催化', 'direction': 'positive'},
        {'event': '秋季开学季', 'impact': '教育/电子催化', 'direction': 'positive'},
    ],
    10: [
        {'event': '国庆黄金周消费', 'impact': '消费数据验证', 'direction': 'neutral'},
        {'event': '四中全会窗口', 'impact': '中长期改革议题', 'direction': 'neutral'},
    ],
    11: [
        {'event': '进博会', 'impact': '开放/消费主题', 'direction': 'positive'},
        {'event': '供暖季启动', 'impact': '煤炭/天然气/环保', 'direction': 'positive'},
    ],
    12: [
        {'event': '中央经济工作会议', 'impact': '次年经济政策定调（年度最重要会议）', 'direction': 'positive'},
        {'event': '岁末行情启动', 'direction': 'positive', 'impact': '春季行情预热'},
    ],
}


# ============================================================
# 3. A股日历效应
# ============================================================

@dataclass
class CalendarEffect:
    """日历效应"""
    name: str
    active: bool
    score_adjustment: float      # 评分调整（-5 ~ +5）
    description: str
    risk_level: str = 'normal'   # normal / warning / danger


class ChinaCalendarAnalyzer:
    """
    A股日历效应分析器

    中国A股特有的时间规律：
    1. 春节红包效应：岁末年初上涨概率高（流动性宽松+风险偏好回升）
    2. 年末暴雷：1-4月财报季，商誉减值/业绩地雷集中爆发
    3. 季末资金面：季度末资金紧张（MPA考核/跨季需求）
    4. 假期效应：长假前后消费/旅游板块活跃
    """

    def analyze(self, current_date: Optional[date] = None) -> List[CalendarEffect]:
        """分析当前日期的日历效应"""
        if current_date is None:
            current_date = date.today()

        month = current_date.month
        effects = []

        # 春节红包效应（12月下旬-2月中旬，农历春节前后）
        if month in (12, 1, 2):
            effects.append(CalendarEffect(
                name='春节红包效应',
                active=True,
                score_adjustment=2.0,
                description='岁末年初流动性宽松，历史上涨概率较高',
                risk_level='normal'
            ))

        # 年末暴雷风险（1月-4月财报季）
        if month in (1, 2, 3, 4):
            effects.append(CalendarEffect(
                name='财报季暴雷风险',
                active=True,
                score_adjustment=-2.0,
                description='年报/一季报披露期，商誉减值和业绩地雷高发',
                risk_level='warning'
            ))

        # 1月特别风险：商誉减值高峰（年报预告集中在1月）
        if month == 1:
            effects.append(CalendarEffect(
                name='商誉减值高峰',
                active=True,
                score_adjustment=-1.5,
                description='1月为商誉减值预告集中期，高商誉个股风险大',
                risk_level='warning'
            ))

        # 季末资金面紧张（3/6/9/12月最后5个交易日）
        if month in (3, 6, 9, 12) and current_date.day >= 25:
            effects.append(CalendarEffect(
                name='季末资金面紧张',
                active=True,
                score_adjustment=-1.5,
                description='季末MPA考核+跨季资金需求，流动性边际收紧',
                risk_level='warning'
            ))

        # 政策窗口期（两会3月、政治局会议4/7/12月）
        policy_boost = self._get_policy_window_boost(month)
        if policy_boost != 0:
            effects.append(CalendarEffect(
                name='政策窗口期',
                active=True,
                score_adjustment=policy_boost,
                description=f'{month}月为重要政策窗口，政策预期升温',
                risk_level='normal'
            ))

        # 长假前消费催化（春节前/国庆前）
        if (month == 1 or month == 2) and current_date.day >= 20:
            effects.append(CalendarEffect(
                name='长假消费预期',
                active=True,
                score_adjustment=1.0,
                description='春节长假前消费/旅游板块预期活跃',
                risk_level='normal'
            ))

        return effects

    def _get_policy_window_boost(self, month: int) -> float:
        """获取政策窗口加分"""
        # 两会月（3月）和中央经济工作会议月（12月）政策催化最强
        boost_map = {3: 2.0, 12: 2.0, 4: 1.0, 7: 1.5}
        return boost_map.get(month, 0.0)

    def get_policy_events(self, month: int) -> List[Dict[str, str]]:
        """获取指定月份的政策事件"""
        return POLICY_EVENTS_CALENDAR.get(month, [])


# ============================================================
# 4. 中国资金行为信号
# ============================================================

@dataclass
class ChinaSignal:
    """中国资金行为信号"""
    name: str
    value: float           # 信号值（标准化到 -1 ~ 1）
    weight: float          # 信号权重
    description: str
    source: str = 'unknown'  # north_money / margin / insider / lhb / block


class ChinaSignalAnalyzer:
    """
    中国资金行为信号分析器

    A股市场特有的资金行为信号：
    1. 北向资金（沪深港通）：外资风向标，"聪明资金"
    2. 两融余额变化：杠杆资金情绪
    3. 重要股东增减持：内部人信号
    4. 龙虎榜：游资/机构席位动向
    5. 大宗交易：折溢价反映机构态度
    """

    def __init__(self):
        # 信号权重配置
        self.signal_weights = {
            'north_money': 0.30,    # 北向资金权重最高（共识度最高）
            'margin': 0.20,         # 两融
            'insider': 0.25,        # 增减持（内部人信息优势）
            'lhb': 0.15,            # 龙虎榜
            'block_trade': 0.10,    # 大宗交易
        }

    def analyze_north_money(self, net_inflow_5d: Optional[float] = None,
                            net_inflow_20d: Optional[float] = None) -> Optional[ChinaSignal]:
        """
        北向资金信号

        Args:
            net_inflow_5d: 近5日净流入（亿元）
            net_inflow_20d: 近20日净流入（亿元）

        Returns:
            ChinaSignal 或 None（数据缺失）
        """
        if net_inflow_5d is None and net_inflow_20d is None:
            return None

        # 标准化：±200亿为极端值
        inflow_5 = (net_inflow_5d or 0) / 200.0
        inflow_20 = (net_inflow_20d or 0) / 500.0
        value = max(-1.0, min(1.0, 0.6 * inflow_5 + 0.4 * inflow_20))

        desc = f'北向资金5日净流入{net_inflow_5d or 0:.1f}亿'
        if value > 0.3:
            desc += '，外资积极加仓'
        elif value < -0.3:
            desc += '，外资明显减持'

        return ChinaSignal(
            name='north_money',
            value=value,
            weight=self.signal_weights['north_money'],
            description=desc,
            source='north_money'
        )

    def analyze_margin(self, margin_change_5d: Optional[float] = None,
                       margin_balance: Optional[float] = None) -> Optional[ChinaSignal]:
        """
        两融信号

        Args:
            margin_change_5d: 近5日两融余额变化（亿元）
            margin_balance: 当前两融余额（亿元）

        Returns:
            ChinaSignal 或 None
        """
        if margin_change_5d is None:
            return None

        # 融资增加=杠杆情绪升温（但过热也是风险）
        change_norm = margin_change_5d / 100.0  # ±100亿为标准
        value = max(-1.0, min(1.0, change_norm))

        # 过热惩罚：融资余额增速过快时信号转弱
        if margin_balance and margin_balance > 15000:
            value *= 0.7  # 高杠杆水平打折

        desc = f'两融5日变化{margin_change_5d:+.1f}亿'
        if value > 0.5:
            desc += '，杠杆情绪升温（注意过热风险）'
        elif value < -0.5:
            desc += '，杠杆资金撤离'

        return ChinaSignal(
            name='margin',
            value=value,
            weight=self.signal_weights['margin'],
            description=desc,
            source='margin'
        )

    def analyze_insider(self, net_buy_amount: Optional[float] = None,
                        sell_plan_exists: bool = False) -> Optional[ChinaSignal]:
        """
        重要股东增减持信号

        Args:
            net_buy_amount: 净增持金额（亿元，正=增持，负=减持）
            sell_plan_exists: 是否存在减持计划

        Returns:
            ChinaSignal 或 None
        """
        if net_buy_amount is None and not sell_plan_exists:
            return None

        value = 0.0
        desc_parts = []

        if net_buy_amount is not None:
            # ±10亿为标准
            value = max(-1.0, min(1.0, net_buy_amount / 10.0))
            if value > 0:
                desc_parts.append(f'重要股东净增持{net_buy_amount:.1f}亿')
            else:
                desc_parts.append(f'重要股东净减持{abs(net_buy_amount):.1f}亿')

        if sell_plan_exists:
            value -= 0.5  # 减持计划是明确利空
            desc_parts.append('存在减持计划（利空）')

        if not desc_parts:
            return None

        return ChinaSignal(
            name='insider',
            value=max(-1.0, min(1.0, value)),
            weight=self.signal_weights['insider'],
            description='，'.join(desc_parts),
            source='insider'
        )

    def analyze_lhb(self, institutional_net_buy: Optional[float] = None,
                    hot_money_dominant: bool = False) -> Optional[ChinaSignal]:
        """
        龙虎榜信号

        Args:
            institutional_net_buy: 机构席位净买入（万元）
            hot_money_dominant: 是否游资主导

        Returns:
            ChinaSignal 或 None
        """
        if institutional_net_buy is None and not hot_money_dominant:
            return None

        value = 0.0
        desc_parts = []

        if institutional_net_buy is not None:
            # ±5000万为标准
            value = max(-1.0, min(1.0, institutional_net_buy / 5000.0))
            if value > 0.2:
                desc_parts.append('机构席位净买入')
            elif value < -0.2:
                desc_parts.append('机构席位净卖出')

        if hot_money_dominant:
            # 游资主导：短期波动大，中性偏谨慎
            value -= 0.2
            desc_parts.append('游资主导（波动加大）')

        if not desc_parts:
            return None

        return ChinaSignal(
            name='lhb',
            value=max(-1.0, min(1.0, value)),
            weight=self.signal_weights['lhb'],
            description='，'.join(desc_parts),
            source='lhb'
        )

    def analyze_block_trade(self, premium_rate: Optional[float] = None) -> Optional[ChinaSignal]:
        """
        大宗交易信号

        Args:
            premium_rate: 大宗交易折溢价率（正=溢价成交）

        Returns:
            ChinaSignal 或 None
        """
        if premium_rate is None:
            return None

        # 溢价成交=机构抢筹（利好），折价=机构抛售（利空）
        # ±5%为标准
        value = max(-1.0, min(1.0, premium_rate / 0.05))

        desc = '大宗交易溢价成交' if premium_rate > 0 else '大宗交易折价成交'

        return ChinaSignal(
            name='block_trade',
            value=value,
            weight=self.signal_weights['block_trade'],
            description=desc,
            source='block_trade'
        )

    def compute_combined_signal(self, signals: List[ChinaSignal]) -> float:
        """
        计算综合资金信号（加权平均，返回 -1 ~ 1）

        仅对存在的信号加权，缺失信号不计入分母。
        """
        if not signals:
            return 0.0

        total_weight = sum(s.weight for s in signals)
        if total_weight == 0:
            return 0.0

        weighted_sum = sum(s.value * s.weight for s in signals)
        return weighted_sum / total_weight


# ============================================================
# 5. 中国特有风险标记
# ============================================================

@dataclass
class ChinaRiskFlag:
    """中国特有风险标记"""
    risk_type: str
    severity: str          # low / medium / high / critical
    score_penalty: float   # 评分扣分
    description: str


class ChinaRiskAnalyzer:
    """
    中国特有风险识别

    A股市场特有的风险类型：
    1. 商誉减值风险（高商誉占比）
    2. 股票质押风险（高质押比例）
    3. 大股东减持风险
    4. 退市风险（ST/*ST/面值退市）
    5. 立案调查风险
    """

    def analyze(self, stock_data: Dict[str, Any]) -> List[ChinaRiskFlag]:
        """
        分析个股的中国特有风险

        Args:
            stock_data: 股票数据字典，可包含:
                - goodwill_ratio: 商誉/净资产比例（%）
                - pledge_ratio: 质押占总股本比例（%）
                - sell_plan: 减持计划（bool）
                - is_st: 是否ST
                - is_delisting_risk: 是否有退市风险
                - investigation: 是否被立案调查

        Returns:
            风险标记列表
        """
        flags = []

        # 商誉减值风险
        goodwill_ratio = stock_data.get('goodwill_ratio')
        if goodwill_ratio is not None:
            if goodwill_ratio > 50:
                flags.append(ChinaRiskFlag(
                    risk_type='goodwill_impairment',
                    severity='critical',
                    score_penalty=-8.0,
                    description=f'商誉占净资产{goodwill_ratio:.0f}%，减值风险极高'
                ))
            elif goodwill_ratio > 30:
                flags.append(ChinaRiskFlag(
                    risk_type='goodwill_impairment',
                    severity='high',
                    score_penalty=-5.0,
                    description=f'商誉占净资产{goodwill_ratio:.0f}%，需警惕减值'
                ))
            elif goodwill_ratio > 15:
                flags.append(ChinaRiskFlag(
                    risk_type='goodwill_impairment',
                    severity='medium',
                    score_penalty=-2.5,
                    description=f'商誉占净资产{goodwill_ratio:.0f}%，存在减值可能'
                ))

        # 股票质押风险
        pledge_ratio = stock_data.get('pledge_ratio')
        if pledge_ratio is not None:
            if pledge_ratio > 70:
                flags.append(ChinaRiskFlag(
                    risk_type='share_pledge',
                    severity='critical',
                    score_penalty=-7.0,
                    description=f'质押比例{pledge_ratio:.0f}%，存在平仓风险'
                ))
            elif pledge_ratio > 50:
                flags.append(ChinaRiskFlag(
                    risk_type='share_pledge',
                    severity='high',
                    score_penalty=-4.0,
                    description=f'质押比例{pledge_ratio:.0f}%，偏高'
                ))

        # 减持计划
        if stock_data.get('sell_plan'):
            flags.append(ChinaRiskFlag(
                risk_type='insider_selling',
                severity='high',
                score_penalty=-5.0,
                description='存在重要股东减持计划'
            ))

        # ST风险
        if stock_data.get('is_st'):
            flags.append(ChinaRiskFlag(
                risk_type='st_risk',
                severity='critical',
                score_penalty=-10.0,
                description='ST股票，存在退市风险'
            ))

        # 立案调查
        if stock_data.get('investigation'):
            flags.append(ChinaRiskFlag(
                risk_type='investigation',
                severity='critical',
                score_penalty=-12.0,
                description='被证监会立案调查，重大不确定性'
            ))

        return flags


# ============================================================
# 6. 综合评分调整器
# ============================================================

@dataclass
class ChinaAdjustmentResult:
    """中国国情评分调整结果"""
    base_score: float           # 原始评分
    adjusted_score: float       # 调整后评分
    total_adjustment: float     # 总调整幅度
    policy_adjustment: float    # 政策调整
    calendar_adjustment: float  # 日历调整
    signal_adjustment: float    # 资金信号调整
    risk_penalties: float       # 风险扣分合计
    flags: List[ChinaRiskFlag] = field(default_factory=list)
    signals: List[ChinaSignal] = field(default_factory=list)
    calendar_effects: List[CalendarEffect] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


class ChinaMarketAdjuster:
    """
    中国国情评分调整器

    将中国特有的政策、日历、资金信号、风险因素融入综合评分。

    调整公式：
        adjusted = base
                 + policy_adj (±3)
                 + calendar_adj (±4)
                 + signal_adj (±5)
                 + risk_penalties (≤0)

    总调整幅度限制在 ±10 分以内，避免国情因子主导评分。
    """

    # 各维度调整上限
    POLICY_MAX = 3.0
    CALENDAR_MAX = 4.0
    SIGNAL_MAX = 5.0
    TOTAL_MAX = 10.0

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.calendar_analyzer = ChinaCalendarAnalyzer()
        self.signal_analyzer = ChinaSignalAnalyzer()
        self.risk_analyzer = ChinaRiskAnalyzer()
        self.trading_rules = ChinaTradingRules()

    def adjust_score(self, base_score: float, stock_code: str,
                     industry: str = '', stock_data: Optional[Dict[str, Any]] = None,
                     signals: Optional[List[ChinaSignal]] = None,
                     current_date: Optional[date] = None) -> ChinaAdjustmentResult:
        """
        对个股评分进行中国国情调整

        Args:
            base_score: 原始综合评分（0-100）
            stock_code: 股票代码
            industry: 行业名称
            stock_data: 股票附加数据（商誉/质押/减持等）
            signals: 已收集的中国资金信号（可选，不提供则自动分析）
            current_date: 当前日期（默认今天）

        Returns:
            ChinaAdjustmentResult 调整结果
        """
        if stock_data is None:
            stock_data = {}
        if current_date is None:
            current_date = date.today()

        notes = []

        # --- 1. 政策调整 ---
        policy_adj = self._compute_policy_adjustment(industry, stock_code)
        if policy_adj != 0:
            sector_info = POLICY_SECTOR_SUPPORT.get(industry, {})
            policy_name = sector_info.get('policy', '常规行业')
            notes.append(f'政策面: {policy_name}（{policy_adj:+.1f}分）')

        # --- 2. 日历效应调整 ---
        calendar_effects = self.calendar_analyzer.analyze(current_date)
        calendar_adj = sum(e.score_adjustment for e in calendar_effects)
        calendar_adj = max(-self.CALENDAR_MAX, min(self.CALENDAR_MAX, calendar_adj))
        for effect in calendar_effects:
            if abs(effect.score_adjustment) > 0.5:
                notes.append(f'日历: {effect.name}（{effect.score_adjustment:+.1f}分）')

        # --- 3. 资金信号调整 ---
        if signals is None:
            signals = self._auto_collect_signals(stock_data)
        combined_signal = self.signal_analyzer.compute_combined_signal(signals)
        # 信号值(-1~1)映射到评分调整(-5~+5)
        signal_adj = combined_signal * self.SIGNAL_MAX
        for sig in signals:
            if abs(sig.value) > 0.3:
                notes.append(f'资金: {sig.description}')

        # --- 4. 风险扣分 ---
        risk_flags = self.risk_analyzer.analyze(stock_data)
        risk_penalties = sum(f.score_penalty for f in risk_flags)
        for flag in risk_flags:
            notes.append(f'风险: {flag.description}（{flag.score_penalty:.1f}分）')

        # --- 5. 汇总调整（限制总幅度）---
        total_adj = policy_adj + calendar_adj + signal_adj + risk_penalties
        total_adj = max(-self.TOTAL_MAX, min(self.TOTAL_MAX, total_adj))

        adjusted_score = base_score + total_adj
        adjusted_score = max(0.0, min(100.0, adjusted_score))

        return ChinaAdjustmentResult(
            base_score=base_score,
            adjusted_score=adjusted_score,
            total_adjustment=total_adj,
            policy_adjustment=policy_adj,
            calendar_adjustment=calendar_adj,
            signal_adjustment=signal_adj,
            risk_penalties=risk_penalties,
            flags=risk_flags,
            signals=signals,
            calendar_effects=calendar_effects,
            notes=notes
        )

    def _compute_policy_adjustment(self, industry: str, stock_code: str) -> float:
        """计算政策调整分"""
        sector_info = POLICY_SECTOR_SUPPORT.get(industry)
        if sector_info is None:
            return 0.0

        # 政策评分50为中性，映射到 ±3 分调整
        raw = sector_info['score']
        adjustment = (raw - 50) / 50.0 * self.POLICY_MAX
        return max(-self.POLICY_MAX, min(self.POLICY_MAX, adjustment))

    def _auto_collect_signals(self, stock_data: Dict[str, Any]) -> List[ChinaSignal]:
        """从股票数据自动收集资金信号"""
        signals = []

        # 北向资金
        north = self.signal_analyzer.analyze_north_money(
            net_inflow_5d=stock_data.get('north_inflow_5d'),
            net_inflow_20d=stock_data.get('north_inflow_20d')
        )
        if north:
            signals.append(north)

        # 两融
        margin = self.signal_analyzer.analyze_margin(
            margin_change_5d=stock_data.get('margin_change_5d'),
            margin_balance=stock_data.get('margin_balance')
        )
        if margin:
            signals.append(margin)

        # 增减持
        insider = self.signal_analyzer.analyze_insider(
            net_buy_amount=stock_data.get('insider_net_buy'),
            sell_plan_exists=stock_data.get('sell_plan', False)
        )
        if insider:
            signals.append(insider)

        # 龙虎榜
        lhb = self.signal_analyzer.analyze_lhb(
            institutional_net_buy=stock_data.get('lhb_institutional_net'),
            hot_money_dominant=stock_data.get('lhb_hot_money', False)
        )
        if lhb:
            signals.append(lhb)

        # 大宗交易
        block = self.signal_analyzer.analyze_block_trade(
            premium_rate=stock_data.get('block_trade_premium')
        )
        if block:
            signals.append(block)

        return signals

    def get_execution_constraints(self, stock_code: str, current_price: float,
                                  prev_close: float, is_st: bool = False) -> Dict[str, Any]:
        """
        获取交易执行约束（供回测引擎使用）

        Returns:
            {
                'can_buy': bool,       # 当前能否买入
                'can_sell': bool,      # 当前能否卖出
                'is_limit_up': bool,
                'is_limit_down': bool,
                'limit_up_price': float,
                'limit_down_price': float,
                'risk_level': str,
            }
        """
        from src.core.china_rules import (
            calculate_limit_prices, is_limit_up, is_limit_down
        )

        limit_up, limit_down = calculate_limit_prices(prev_close, stock_code, is_st)
        limit_up_hit = is_limit_up(current_price, prev_close, stock_code, is_st)
        limit_down_hit = is_limit_down(current_price, prev_close, stock_code, is_st)

        return {
            'can_buy': not limit_up_hit,       # 涨停无法买入
            'can_sell': not limit_down_hit,    # 跌停无法卖出
            'is_limit_up': limit_up_hit,
            'is_limit_down': limit_down_hit,
            'limit_up_price': limit_up,
            'limit_down_price': limit_down,
            'risk_level': self.trading_rules.get_risk_level(stock_code, is_st),
        }
