from pathlib import Path
import csv
import json
import re
import subprocess
import sys
from copy import deepcopy

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path('/Users/yuan/Desktop/论文/esg-divergence-a-share')
OUT = ROOT / '中期答辩报告_初稿.docx'
MD = ROOT / '中期答辩报告_初稿.md'
CHECK = ROOT / '.scratch/midterm/report/source_check.json'

used = []
def one(path, **criteria):
    rows = list(csv.DictReader((ROOT / path).open()))
    matches = [r for r in rows if all(r[k] == v for k, v in criteria.items())]
    assert len(matches) == 1, (path, criteria, len(matches))
    used.append({'source': path, 'criteria': criteria, 'row': matches[0]})
    return matches[0]

ic = one('results/esg_signals/main/exp2_romano_wolf.csv', 统计量='秩IC', 版本='行业规模中性', 序列='评级分歧（主口径）')
qg = one('results/esg_signals/main/exp2_quintiles.csv', 信号='评级分歧（主口径），行业规模中性')
spread = one('results/esg_signals/main/exp2_romano_wolf.csv', 统计量='高减低', 版本='行业规模中性', 序列='评级分歧（主口径）')
qic = one('results/infoset/ic_diff.csv', 检验='主检验设定', 模型='Ridge', 比较='分歧信息集减评分信息集')
mic = one('results/monthly_infoset/ic_diff.csv', 模型='Ridge', 比较='分歧信息集减评分信息集')
monthly = one('results/monthly_infoset/performance.csv', 检验='主口径', 模型='Ridge', 信息集='分歧信息集')
global_q = one('results/infoset/performance.csv', 检验='主口径', 模型='Ridge', 信息集='分歧信息集')
perf = {}
for info in ['基准信息集', '评分信息集', '分歧信息集']:
    perf[info] = one('results/industry_infosets/performance.csv', 样本='自身样本', 数据口径='主口径', 成本='原成本', 构建方式='行业内市值加权', 信息集=info)
diff = one('results/industry_infosets/increment.csv', 样本='自身样本', 数据口径='主口径', 成本='原成本', 构建方式='行业内市值加权')
B, C = perf['评分信息集'], perf['分歧信息集']

def pct(v, n=2): return f'{float(v)*100:.{n}f}%'
def num(v, n=4): return f'{float(v):.{n}f}'

blocks = []
def h1(s): blocks.append(('h1', s))
def h2(s): blocks.append(('h2', s))
def p(s): blocks.append(('p', s))
def note(s): blocks.append(('note', s))
def page(): blocks.append(('page', ''))
def table(caption, headers, rows, widths): blocks.append(('table', (caption, headers, rows, widths)))

h1('一、研究内容与总体思路')
p('本研究考察评级分歧在传统因子和ESG评分水平之外的补充选股价值，依次评价收益排序信息、模型预测增量和组合投资表现。开题以来已完成主要数据整理和核心实验，形成三组核心实验及六章论文结构，后续重点是实证章节重写与全文整合。')
p('相关研究已将ESG评级信息及评级分歧用于多因子选股，为本研究提供了方法与应用参照。[[LIT]]本文分别纳入ESG评分水平与评级分歧，在相同样本和评价条件下比较其作用，形成“收益信息检验、信息集比较、组合投资评价”的研究思路。')

h1('二、开题以来已完成的工作')
p('第一，完成文献梳理与方案细化。围绕ESG投资、评级分歧和多因子选股梳理相关研究，明确研究对象与比较逻辑，实证收敛为收益信息、模型增量和组合表现三组，来源、时点和成本敏感性集中评价。')
p('第二，完成新数据整理和指标构造。行情、财务、行业及历史成分数据主要来自BaoStock，ESG评级采用购入的多机构整理数据。主机构组合为华证、Wind、商道融绿、盟浪、彭博和富时；每月要求至少三家有可得评级。将各机构评级转换为截面排名百分位，以均值衡量ESG评分水平，以标准差衡量评级分歧，并构造行业和规模中性化版本。')
p('第三，完成模型、回测及主要对照。传统因子共11个，覆盖价值、盈利成长、杠杆、规模、动量反转、波动和流动性。已建立Ridge、等权打分与XGBoost模型，完成季度主实验、月度辅助实验、行业内组合构建，以及数据来源、信息时点和成本对照。模型按时间顺序训练与评价，超参数在首次训练窗口内选定，各信息集保持相同候选网格和调参预算。')
p('相较开题阶段，样本期根据评级可得性和后续收益数据，由原拟2018年至2024年调整为2019年至2025年；评级数据方案拓展为多机构组合，并区分各机构的起用规则。研究重点进一步明确为评分水平之外的分歧增量，按收益信息、预测增量和投资表现三个层次分别作答。')

page()
h1('三、阶段性研究结果')
h2('（一）评级分歧具有一定的收益排序信息')
p(f'单因子主样本覆盖2019年1月至2025年12月，共{ic["期数"]}个月末、57,364个股票月份，每月有效股票数为589至710只。行业和规模中性化后，主口径评级分歧与下月收益的平均秩IC为{num(ic["均值"]) }，Newey–West t值为{num(ic["NW_t值"],2)}，在三种分歧度量内进行多重检验校正后的p值为{num(ic["RW_p值"])}。秩IC用于衡量信号排序与随后收益排序之间的关系，负值表示分歧较低的股票随后收益相对较高。')
p(f'按评级分歧从低到高分成五组，各组相对当月样本平均收益的下月收益呈递减特征。最低分歧组的月均相对收益为{float(qg["第1组(%)"]):.3f}%，最高分歧组为{float(qg["第5组(%)"]):.3f}%，低减高约为{-float(spread["均值"])*100:.3f}个百分点，对应多重检验校正后p值为{num(spread["RW_p值"])}。这些结果支持将低分歧信息纳入后续选股研究；加入传统因子控制后，关联证据有所减弱。')

h2('（二）分歧信息在月度Ridge模型中表现出预测增量')
p('模型采用三类嵌套信息集：基准信息集包含11个传统因子，评分信息集进一步加入ESG评分水平，分歧信息集再加入评级分歧及评分乘分歧。三类信息集使用相同共同有效样本、样本外区间和组合规则，以分歧信息集减评分信息集的秩IC差衡量新增信息的预测作用。')
table('表1  Ridge分歧信息集相对评分信息集的样本外秩IC增量',
      ['检验安排', '样本外期数', '秩IC差均值', 'NW t值', '双侧p值'],
      [['季度主检验', qic['期数'], num(qic['IC差均值'],6), num(qic['NW_t值'],4), num(qic['p值_t分布'])],
       ['月度辅助检验', mic['期数'], num(mic['IC差均值'],6), num(mic['NW_t值'],4), num(mic['p值_t分布'])]],
      [3.9,2.7,3.2,2.8,3.4])
note('注：季度样本外建仓为2021年1月至2025年10月，月度为2021年1月至2025年12月。p值采用自由度T−1的t分布近似，属于各自的单独检验；季度NW滞后2阶，月度滞后3阶。资料来源：作者计算。')
p('季度主检验的增量为正，但未达到5%的统计标准；月度Ridge的预测增量达到单独检验的5%标准。两种频率的预测收益期限不同，研究分别评价各自内部的信息增量，并保留季度主检验与月度辅助分析的原有地位。')
p(f'预测排序的改善还需要结合交易结果评价。月度Ridge分歧信息集的年化净收益为{pct(monthly["年化收益"]) }，原等权季度版本为{pct(global_q["年化收益"])}。因此，后续投资应用仍以季度组合为主，月度结果用于说明分歧信息在较短预测期限上的补充作用。')

page()
h2('（三）行业内市值加权设定下的多因子组合表现改善')
p('在保留Ridge预测、训练窗口和参数的基础上，进一步比较原等权组合与行业内市值加权组合。行业内构建按预测得分选择前20%的股票，并匹配对应股票池的行业市值权重。佣金和冲击成本按单边0.15%计入，卖出另计相应时期印花税。该项为看过前期结果后的补充投资应用分析。')
table('表2  主口径行业内市值加权Ridge组合的样本外表现',
      ['信息集', '年化净收益', '最大回撤', '夏普比率', '年化单边换手'],
      [[info, pct(row['年化收益']), pct(row['最大回撤']), num(row['夏普比率']), pct(row['年化单边换手率'])] for info,row in perf.items()],
      [3.6,3.1,3.1,2.8,3.4])
note('注：共20次季度样本外建仓。年化净收益已扣交易成本，最大回撤按季度净值计算，年化单边换手为季度平均单边换手乘4。资料来源：作者计算。')
p(f'相对评分信息集，加入评级分歧及交互项后，年化净收益由{pct(B["年化收益"])}提高至{pct(C["年化收益"])}，增加{(float(C["年化收益"])-float(B["年化收益"]))*100:.2f}个百分点；最大回撤由{pct(B["最大回撤"])}降至{pct(C["最大回撤"])}，年化单边换手率也有所下降。这表明，在该设定下融入分歧信息改善了样本期内多因子组合的净收益和部分风险、交易指标。')
p(f'对应季度配对收益差的均值为{float(diff["季度收益差均值"])*100:.4f}个百分点，组内多重检验校正后p值为{num(diff["RW_p值"])}。同期对应股票池的年化净收益约为{pct(float(C["年化收益"])-float(C["相对股票池年化超额"]))}。因此，第三项发现定位为加入信息前后的回测改善，并结合配对检验和来源敏感性评价其适用范围。')

h1('四、研究特色与可能创新')
p('一是区分ESG评分水平与评级分歧的作用。通过三类嵌套信息集，把“企业获得怎样的平均评价”和“机构之间有多大分歧”分别纳入模型，围绕已有传统信息之外的补充价值开展对照。')
p('二是衔接因子信息、模型预测与投资应用。将单因子收益排序、样本外预测增量和扣费组合表现放在统一框架中评价，并比较调仓频率与组合构建方式，使研究结论直接对应选股策略的具体环节。')
p('三是重视评级数据使用条件。针对机构刻度、历史覆盖和低频更新的特点，统一刻度并设置可得日规则，结合来源、时点和共同股票样本对照，分析评级信息在A股策略中的使用条件。')

page()
h1('五、当前问题与改进安排')
p('当前需要重点处理两方面问题。数据方面，部分机构早期评级是否实时公开及具体发布时间仍未完全核实，部分结果对华证评级来源敏感；研究已经完成相关对照，正式稿将明确主数据口径及关键差异。实证方面，季度样本外只有20次建仓，现有回测还采用收盘价卖出及退市后收益为零等近似处理，因此会将样本期表现与可推广的投资判断区分开。现有2026年1月行情用于实现2025年末信号收益，尚不能构成独立的新时期验证。')
p('写作方面，现有第3至5章初稿形成于旧数据阶段，需要按当前数据和研究主线整体重写。下一步将把已经完成的实验整理为统一的结果表和图形，明确各表的样本、成本与统计口径，补充经济解释及与相关文献的对照。论文围绕三组核心实验展开，其他探索留作研究记录。')

h1('六、下一阶段计划与论文结构')
p('第一阶段，完成第3章和第4章重写。统一新数据样本、变量定义、评级可得日、信息集和时间验证方案，更新描述统计与因子检验图表，使数据处理和策略设计能够相互衔接。')
p('第二阶段，完成第5章及结论整合。以多因子信息集比较和季度组合评价为重点，整理三项必要稳健性结果；据此完善绪论、文献评述和结论，使每一项结论都有直接对应的实验依据。')
p('第三阶段，完成全文核对与修改。逐项核对表格、正文数字和参考文献，按学校要求统一格式，并根据导师及中期考核意见修订，形成完整论文稿。')
p('论文拟采用六章结构：第1章绪论，第2章文献综述与理论基础，第3章ESG评级分歧因子构建与有效性分析，第4章多因子选股模型与策略设计，第5章实证结果与策略评价，第6章结论与展望。第3至第5章构成实证主体。')
p('截至本次中期考核，已形成多机构评级指标与研究数据、可重复计算的实证程序、主要实验结果及新版论文大纲。总体上，主要实证工作已经完成，后续工作将集中于章节重写、结果解释和全文完善。')

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(2.5)
sec.header_distance = sec.footer_distance = Cm(1.2)

def set_font(style, east, size, bold=False):
    style.font.name = 'Times New Roman'
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = False
    style.font.color.rgb = RGBColor(0,0,0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn('w:rFonts'))
    if fonts is None:
        fonts = OxmlElement('w:rFonts');rpr.insert(0,fonts)
    for k,v in [('ascii','Times New Roman'),('hAnsi','Times New Roman'),('eastAsia',east),('cs','Times New Roman')]:fonts.set(qn('w:'+k),v)
    for k in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        fonts.attrib.pop(qn('w:'+k),None)

for name in ['Normal','Body Text']:
    set_font(doc.styles[name], 'Songti SC', 12)
    pf=doc.styles[name].paragraph_format
    pf.line_spacing=Pt(18);pf.space_after=Pt(4);pf.first_line_indent=Pt(24)
    pf.widow_control=True
for name,size in [('Title',18),('Subtitle',16),('Heading 1',14),('Heading 2',12)]:
    set_font(doc.styles[name], 'Heiti SC' if name.startswith('Heading') or name=='Title' else 'Songti SC',size,True)
    pf=doc.styles[name].paragraph_format
    pf.space_before=Pt(8);pf.space_after=Pt(6);pf.first_line_indent=Pt(0);pf.line_spacing=Pt(24 if name in ['Title','Subtitle'] else 20)
    pf.keep_with_next=True
for b in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):b.set(qn('w:val'),'nil')
for name in ['Caption','Footnote Text']:
    if name not in doc.styles:
        from docx.enum.style import WD_STYLE_TYPE
        doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
    set_font(doc.styles[name],'Songti SC',9.5)
    pf=doc.styles[name].paragraph_format
    pf.first_line_indent=Pt(0);pf.space_after=Pt(4);pf.line_spacing=Pt(13)

hp=sec.header.paragraphs[0]
hp.text='华南理工大学经济与金融学院'
hp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
hp.paragraph_format.first_line_indent=Pt(0)
for r in hp.runs:r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string('666666')
fp=sec.footer.paragraphs[0]
fp.alignment=WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.first_line_indent=Pt(0)
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');fp._p.append(fld)

title=doc.add_paragraph('硕士学位论文中期答辩报告','Title');title.alignment=WD_ALIGN_PARAGRAPH.CENTER
subtitle=doc.add_paragraph('融合ESG评级分歧的A股多因子选股策略研究','Subtitle');subtitle.alignment=WD_ALIGN_PARAGRAPH.CENTER
for text in ['研究生：黄媛媛    学号：202521049949    指导教师：徐枫','专业：金融硕士    报告时间：2026年12月']:
    pp=doc.add_paragraph(text)
    pp.alignment=WD_ALIGN_PARAGRAPH.CENTER;pp.paragraph_format.first_line_indent=Pt(0)
    pp.paragraph_format.line_spacing=Pt(16);pp.paragraph_format.space_after=Pt(4)
    for r in pp.runs:r.font.size=Pt(10.5)

md=['# 硕士学位论文中期答辩报告','','**论文题目：融合ESG评级分歧的A股多因子选股策略研究**','','研究生：黄媛媛；学号：202521049949；指导教师：徐枫；专业：金融硕士；报告时间：2026年12月。','']

for kind, value in blocks:
    if kind=='page':
        doc.add_page_break();continue
    if kind in ['h1','h2']:
        doc.add_paragraph(value,'Heading 1' if kind=='h1' else 'Heading 2')
        md.extend([('## ' if kind=='h1' else '### ')+value,'']);continue
    if kind in ['p','note']:
        pp=doc.add_paragraph(style='Caption' if kind=='note' else 'Normal')
        if kind=='note':pp.paragraph_format.keep_with_next=True
        parts=value.split('[[LIT]]')
        pp.add_run(parts[0])
        if len(parts)==2:
            pp.add_run('[[LIT]]');pp.add_run(parts[1])
        pp.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        md.extend([value.replace('[[LIT]]','[^1]'),'']);continue
    if kind=='table':
        caption,headers,rows,widths=value
        cap=doc.add_paragraph(caption,'Caption');cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next=True
        tbl=doc.add_table(rows=1,cols=len(headers))
        tbl.alignment=WD_TABLE_ALIGNMENT.CENTER;tbl.autofit=False
        for c,w in zip(tbl.columns,widths):c.width=Cm(w)
        borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
        tbl._tbl.tblPr.append(borders)
        trpr=tbl.rows[0]._tr.get_or_add_trPr();repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        for i,h in enumerate(headers):tbl.rows[0].cells[i].text=h
        for row in rows:
            cells=tbl.add_row().cells
            for cell,txt in zip(cells,row):cell.text=str(txt)
        for j,row in enumerate(tbl.rows):
            trpr=row._tr.get_or_add_trPr();ns=OxmlElement('w:cantSplit');trpr.append(ns)
            for i,cell in enumerate(row.cells):
                cell.width=Cm(widths[i]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                tcpr=cell._tc.get_or_add_tcPr()
                margins=OxmlElement('w:tcMar')
                for edge in ['top','bottom','left','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:w'),'75');e.set(qn('w:type'),'dxa');margins.append(e)
                tcpr.append(margins)
                if j==0:
                    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F2F2F2');tcpr.append(sh)
                for pp in cell.paragraphs:
                    pp.paragraph_format.first_line_indent=Pt(0);pp.paragraph_format.space_after=Pt(0)
                    pp.paragraph_format.line_spacing=Pt(16)
                    pp.paragraph_format.keep_with_next=(j==0)
                    pp.alignment=WD_ALIGN_PARAGRAPH.LEFT if i==0 else WD_ALIGN_PARAGRAPH.RIGHT
                    for r in pp.runs:r.font.size=Pt(10.5);r.bold=(j==0)
        md.extend([caption,'','| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |'])
        md.extend('| '+' | '.join(str(x) for x in row)+' |' for row in rows)
        md.append('')

footnote='崔誉洪，《基于ESG分歧的多因子投资模型研究》（硕士学位论文，哈尔滨工业大学，2024），第42页；王嘉伟，《基于ESG因子的多因子选股模型研究》（硕士学位论文，吉林财经大学，2024），第33—38页。'
md.extend(['[^1]: '+footnote,''])
doc.core_properties.title='融合ESG评级分歧的A股多因子选股策略研究：中期答辩报告'
doc.core_properties.subject='中期研究进展、阶段性结果与后续安排'
doc.core_properties.author='黄媛媛'
doc.core_properties.keywords='ESG评级分歧；多因子选股；中期考核'
doc.save(OUT)
note_output = ROOT / '.scratch/midterm/report/with_footnote.docx'
subprocess.run([sys.executable,
    '/Users/yuan/.codex/plugins/cache/openai-primary-runtime/documents/26.1130.11929/skills/documents/scripts/insert_note.py',
    str(OUT),'--kind','footnote','--marker','[[LIT]]','--text',footnote,'--out',str(note_output)],check=True)
note_output.replace(OUT)
MD.write_text('\n'.join(md))
CHECK.write_text(json.dumps({'sources':used,'body_characters':len(''.join(str(b[1]) for b in blocks)),'footnote':footnote},ensure_ascii=False,indent=2))
print('Saved',OUT)
print('Saved',MD)
print('Body characters:',len(''.join(str(b[1]) for b in blocks)))
