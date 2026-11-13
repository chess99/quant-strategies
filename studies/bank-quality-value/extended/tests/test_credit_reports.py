import importlib.util
from pathlib import Path

import pandas as pd


def module():
    path=Path(__file__).parents[1]/"credit_reports.py"
    spec=importlib.util.spec_from_file_location("credit_reports",path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_classification_table_uses_current_date_and_percentage():
    m=module()
    html='''<div id="content"><p>本集团贷款五级分类</p><table>
    <tr><td>项目</td><td colspan="2">2024年12月31日</td><td colspan="2">2023年12月31日</td></tr>
    <tr><td>正常</td><td>970</td><td>97.0</td><td>950</td><td>95.0</td></tr>
    <tr><td>关注</td><td>20</td><td>2.0</td><td>30</td><td>3.0</td></tr>
    <tr><td>不良贷款</td><td>10</td><td>1.0</td><td>20</td><td>2.0</td></tr>
    <tr><td>小计</td><td>1000</td><td>100.0</td><td>1000</td><td>100.0</td></tr></table></div>'''
    r=m.extract_attention(html,"2024-12-31")
    assert r["attention_ratio"]==2.
    assert r["attention_amount"]==20.
    assert r["loan_total"]==1000.


def test_migration_and_retail_attention_are_not_global_rate():
    m=module()
    text='<div id="content"><p>关注类贷款迁徙率35.06%。个人住房关注类贷款占比4.17%。</p></div>'
    assert m.extract_attention(text,"2024-12-31") is None


def test_direct_global_prose_rate():
    m=module()
    html='<div id="content"><p>截至2024年末，本行关注类贷款余额3,476.87亿元；关注类贷款占比1.40%，较上年末下降0.02个百分点。</p></div>'
    r=m.extract_attention(html,"2024-12-31")
    assert r["attention_ratio"]==1.40
    assert r["method"]=="prose_ratio"


def test_comparative_period_cannot_be_assigned_earlier_notice():
    m=module()
    html='<div id="content"><table><tr><td>项目</td><td colspan="2">2024年12月31日</td><td colspan="2">2023年12月31日</td></tr><tr><td>正常</td><td>970</td><td>97</td><td>960</td><td>96</td></tr><tr><td>关注</td><td>20</td><td>2</td><td>30</td><td>3</td></tr><tr><td>次级</td><td>10</td><td>1</td><td>10</td><td>1</td></tr></table></div>'
    r=m.make_record(html,{"symbol":"SH601288","report_date":"2024-12-31","notice_date":"2025-03-29","url":"https://example.org/annual","title":"2024年度报告"})
    assert r["report_date"]=="2024-12-31"
    assert r["notice_date"]=="2025-03-29"
    assert r["attention_ratio"]==2.


def test_report_directory_extracts_date_before_link():
    m=module()
    html='<ul>2025-03-29 <a href="/corp/view/vCB_AllBulletinDetail.php?stockid=601288&id=1">农业银行：2024年度报告</a><br/>2024-08-31 <a href="/corp/view/vCB_AllBulletinDetail.php?stockid=601288&id=2">农业银行2024年半年度报告</a></ul>'
    rows=m.parse_directory(html,"SH601288")
    assert [r["report_date"] for r in rows]==["2024-12-31","2024-06-30"]
    assert rows[0]["notice_date"]=="2025-03-29"


def test_amount_only_table_can_compute_rate():
    m=module()
    html='<div id="content"><p>本行贷款五级分类</p><table><tr><td>2024年12月31日</td><td>2023年12月31日</td></tr><tr><td>正常</td><td>970</td><td>960</td></tr><tr><td>关注</td><td>20</td><td>30</td></tr><tr><td>次级</td><td>10</td><td>10</td></tr><tr><td>合计</td><td>1000</td><td>1000</td></tr></table></div>'
    r=m.extract_attention(html,pd.Timestamp("2024-12-31"))
    assert r["attention_ratio"]==2.
    assert r["method"]=="table_amount_ratio"


def test_pdf_full_classification_page_and_derived_npl():
    m=module()
    text='''本集团贷款五级分类\n2024年12月31日 2023年12月31日\n金额 占比% 金额 占比%\n正常类贷款 6,733,625 97.76 6,375,958 97.95\n关注类贷款 89,080 1.29 71,328 1.10\n次级类贷款 16,872 0.25 16,576 0.26\n可疑类贷款 23,054 0.33 21,554 0.33\n损失类贷款 25,684 0.37 23,449 0.36\n贷款和垫款总额 6,888,315 100.00 6,508,865 100.00'''
    r=m.extract_pdf_page(text,"2024-12-31",31)
    assert r["attention_ratio"]==1.29
    assert r["npl_ratio_reported"] is None
    assert r["npl_ratio_derived"]==.95
    assert abs(r["classification_sum"]-100)<1e-12
    assert r["physical_page"]==31


def test_credit_card_long_paragraph_cannot_escape_context_filter():
    m=module()
    text='<div id="content"><p>本行信用卡贷款不良率2.95%，较上年上升。'+('其他说明。'*15)+'关注类贷款率1.92%。非按揭消费不良贷款率0.94%。</p></div>'
    assert m.extract_attention(text,"2021-12-31") is None


def test_combined_nonperforming_and_attention_is_not_attention_only():
    m=module()
    assert m.extract_attention('<p>本行不良和关注类贷款占比1.42%。</p>',"2020-12-31") is None


def test_plain_text_classification_beats_bank_only_prose():
    m=module()
    text='''<div id="content"><p>本公司关注类贷款率1.79%。</p><pre>下表列出本集团贷款五级分类。
2017年6月30日 2016年12月31日
金额 百分比% 金额 百分比%
正常类贷款 3,418,740 96.57 3,132,460 96.04
关注类贷款 60,739 1.72 68,100 2.09
次级类贷款 21,544 0.62 24,309 0.74
可疑类贷款 23,531 0.66 22,296 0.68
损失类贷款 15,384 0.43 14,516 0.45
客户贷款总额 3,539,938 100.00 3,261,681 100.00
不良贷款 60,459 1.71 61,121 1.87</pre></div>'''
    r=m.extract_attention(text,"2017-06-30")
    assert r["attention_ratio"]==1.72
    assert r["scope"]=="group"


def test_pdf_extra_change_columns_and_parenthesized_negative_are_ignored():
    m=module()
    text='''本行贷款五级分类（单位：人民币千元）
2018年12月31日 2017年12月31日 本期变动
正常类 163,591,243 96.06 119,830,756 95.47 43,760,487 上升0.59个百分点
关注类 4,407,505 2.59 4,001,878 3.19 405,627 下降0.60个百分点
次级类 722,462 0.42 449,372 0.36 273,090 上升0.06个百分点
可疑类 527,593 0.31 473,519 0.38 54,074 下降0.07个百分点
损失类 1,055,863 0.62 758,728 0.60 297,135 上升0.02个百分点
贷款总额 170,304,666 100.00 125,514,253 100.00 44,790,413'''
    r=m.extract_pdf_page(text,"2018-12-31",34)
    assert r["attention_ratio"]==2.59
    assert r["loan_total"]==170304666
    assert r["npl_ratio_reported"] is None
    assert r["npl_ratio_derived"]==1.35


def test_single_current_period_with_change_column_ignores_unrelated_dates():
    m=module()
    text='''同业存放 2026年6月30日 2025年12月31日
五、贷款质量分析
1.贷款五级分类
单位：千元 币种：人民币
五级分类 金额 占比（%） 与上年末相比
正常贷款 2,715,822,805 98.04 上升0.20个百分点
关注贷款 31,994,741 1.15 下降0.17个百分点
次级贷款 8,730,855 0.32 下降0.02个百分点
可疑贷款 4,818,343 0.17 下降0.02个百分点
损失贷款 8,891,185 0.32 上升0.01个百分点
合计 2,770,257,929 100.00
注：本集团不良贷款包括后三类。'''
    r=m.extract_pdf_page(text,"2026-06-30",33)
    assert r["attention_ratio"]==1.15
    assert r["loan_total"]==2770257929
    assert not r["date_header_explicit"]


def test_provision_table_skips_regulatory_minimum():
    m=module()
    html='''<p>本集团主要监管指标</p><table><tr><td>项目</td><td>标准值</td><td>2024年12月31日</td><td>2023年12月31日</td></tr><tr><td>拨备覆盖率</td><td>≥150</td><td>411.98</td><td>437.70</td></tr><tr><td>贷款拨备率</td><td>≥2.5</td><td>3.92</td><td>4.14</td></tr></table>'''
    r=m.extract_provision(html,"2024-12-31")
    assert r["reported_provision_coverage"]==411.98
    assert r["reported_loan_provision_ratio"]==3.92
    assert r["reported_provision_coverage_scope"]=="group"


def test_provision_industry_average_is_not_bank_observation():
    m=module()
    html='<p>2026年我国商业银行不良贷款率1.52%，拨备覆盖率为202.87%，较年初下降。</p>'
    assert m.extract_provision(html,"2026-06-30")=={}


def test_parent_company_provision_is_labelled_separately():
    m=module()
    html='<p>截至报告期末，本公司拨备覆盖率425.23%，贷款拨备率3.97%，风险抵补充分。</p>'
    r=m.extract_provision(html,"2024-12-31")
    assert r["reported_provision_coverage"]==425.23
    assert r["reported_provision_coverage_scope"]=="bank"


def test_post_table_parent_company_footnote_overrides_earlier_group_discussion():
    m=module()
    html='''<p>本集团整体风险抵补情况。</p><table><tr><td>项目</td><td>监管标准值</td><td>2021年12月31日</td><td>2020年12月31日</td></tr><tr><td>拨备覆盖率</td><td>≥130</td><td>140.66</td><td>150.74</td></tr></table><p>注：本表上报监管机构数据，数据口径为母公司口径。</p>'''
    r=m.extract_provision(html,"2021-12-31")
    assert r["reported_provision_coverage"]==140.66
    assert r["reported_provision_coverage_scope"]=="bank"
