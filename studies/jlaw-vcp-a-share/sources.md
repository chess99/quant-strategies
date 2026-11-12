# 来源与交易方法

## 赛事战绩

| 事实 | 原始依据 |
| --- | --- |
| 2024 年百万美元以上股票组冠军，+353.9% | [主办方最终榜](https://financial-competitions.com/previousstandings/2025/2/12/december-final-standings-2024) |
| 2025 年同组冠军，+252.3% | [主办方最终榜](https://financial-competitions.com/previousstandings/2026/1/24/december-standings-2025) |
| 两年复利约 +1499% | [主办方新闻稿](https://www.businesswire.com/news/home/20260202090143/en/Multiple-World-Records-Set-in-International-Investing-Competition)；两年收益相乘后期末约为本金 15.99 倍，不能据此认定同一笔本金期间没有进出。 |
| 妻子 Judy Lai 在 2024 年同组获亚军，+273.8% | [主办方 2024 年新闻稿](https://www.businesswire.com/news/home/20250127956815/en/2024-United-States-Investing-Championship-Final-Results) |

准确组别是百万美元以上账户的 Money Manager Verified Ratings。其他账户规模和增强组另行排名，不能将分组冠军解释成全部参赛者收益最高。

[主办方规则](https://financial-competitions.com/rules)要求指定参赛账户，上榜时提交券商结单并处理资金进出。公开材料未提供完整逐笔交易、每日净值、杠杆轨迹和独立会计审计意见，无法独立重算回撤、Sharpe 或胜率。当前规则页已更新到 2027 年，不直接充当 2024—2025 的历史规则原件。

教师经历和十五年以上交易经验来自 [当事方公司介绍](https://www.prnewswire.com/apac/news-releases/first-hong-kong-trader-wins-the-us-investing-championship-from-teacher-to-trading-proj-law-achieves-over-353-annual-return-breaking-global-records-302372094.html)。两年高收益指比赛区间，不能解释成入行仅两年。新闻稿被多家网站转载也不等于多次独立验证。

## 视频公开规则

来源：[投机实验室的 J Law 视频](https://www.douyin.com/video/7707119060776946944)。以下为公开视频内容，胜率、杠杆和案例盈亏仍属于转述，未取得完整账户资料核验。

| 环节与时间 | 视频介绍的主要规则 |
| --- | --- |
| 选股，01:35—02:21 | 价格高于 MA50，MA50 高于 MA200，两线均上行；接近年高、强相对涨幅；营收增长加速，以及财报预期差、上调指引和板块共振。 |
| 形态，02:22—02:59 | 人工量取连续摆点回调，逐次变浅，最后一段约 10% 以内并缩量；深回调要求更长整理。 |
| 入场，03:01—03:41 | 突破须放量，超过理想价约 2% 不追；后来更偏好首次缩量回踩枢轴，并与 MA10/20、趋势线等支撑重合。普通突破与回踩分别对应约两成、四至五成的胜率说法。 |
| 风险，03:43—04:41 | 止损位于形态支撑下方，理想距离 3%—5%、上限约 7%—8%；日常单笔风险约账户 0.3%，示例为 0.35%。比赛账户更激进并使用杠杆，顺逆境动态调整风险。 |
| 卖出，04:43—05:45 | 盈利后上移止损；按阻力、风险倍数分批卖出或跟踪 MA10/20；近期交易不顺时减少交易，并观察指数放量下跌。 |
| 案例，05:46—07:12 | 药明生物突破、超微电脑回踩两类事后案例，使用不同卖出方法会得到不同收益。 |

## 实验范围

本仓库的 VCP 实验采用固定三个 10 日量价收缩窗口、收盘突破、次日开盘执行、固定风险退出与 MA50 退出。它不含完整人工摆点、回踩、营收加速、催化或动态风险系统，具体参数见 [protocol.json](protocol.json)。不能据其结果判断 J Law 完整系统的真实收益或胜率。

Clenow 实验使用可明确编码的另一套趋势系统，来源和版本差异见 [相关研究索引](related/source-review.md)。它同样不构成 J Law 账户复现。
