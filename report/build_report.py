# -*- coding: utf-8 -*-
"""Build the 6-page final report (.docx) from experiment artifacts.

Layout follows the course baseline used in labs 1-3: US Letter, 1.25in left/right
and 1.0in top/bottom margins, 10.5pt body text with 13pt exact line spacing,
SimSun + Times New Roman, three-line tables, captions below figures, page numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
RES = ROOT / "results"
OUT = ROOT / "report" / "潘佳威_121052024042_期末小组报告.docx"

SONG = "宋体"
HEI = "黑体"
TNR = "Times New Roman"

REPO_URL = "https://github.com/G4v1nP/movielens-sequential-recommendation"


# ---------------------------------------------------------------------------
# Load experiment artifacts
# ---------------------------------------------------------------------------

def load_metrics(tag: str) -> dict:
    return json.loads((RES / f"metrics_{tag}.json").read_text())


def r4(x):
    return f"{x:.4f}"


M = {m: load_metrics(m) for m in ["MLP", "CNN1D", "LSTM", "SASRec"]}
FUS = load_metrics("FusionLSTM") if (RES / "metrics_FusionLSTM.json").exists() else None
BASE = pd.read_csv(RES / "baseline_metrics.csv")
POP = BASE[(BASE["model"] == "MostPop") & (BASE["split"] == "test")].iloc[0]
BOOT = json.loads((RES / "bootstrap.json").read_text())
GAN = json.loads((RES / "gan_summary.json").read_text())
AUG_PATH = RES / "gan_aug_LSTM.csv"
AUG = pd.read_csv(AUG_PATH) if AUG_PATH.exists() else None
EXTRA = json.loads((RES / "bootstrap_extra.json").read_text()) if (RES / "bootstrap_extra.json").exists() else {}
FT_GAN = load_metrics("LSTM+GAN+FT") if (RES / "metrics_LSTM+GAN+FT.json").exists() else None
FT_RAND = load_metrics("LSTM+Rand+FT") if (RES / "metrics_LSTM+Rand+FT.json").exists() else None
EDA = json.loads((RES / "eda_stats.json").read_text())
SLICES = pd.read_csv(RES / "slice_metrics.csv")
FULL = pd.read_csv(RES / "full_catalog_metrics.csv").set_index("model") if (RES / "full_catalog_metrics.csv").exists() else None
EQC = json.loads((RES / "gan_equal_count.json").read_text()) if (RES / "gan_equal_count.json").exists() else None


# ---------------------------------------------------------------------------
# docx helpers (same conventions as the lab reports)
# ---------------------------------------------------------------------------

def set_run_font(run, eastasia=SONG, ascii_font=TNR, size=10.5, bold=False, underline=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.underline = underline
    run.font.color.rgb = RGBColor(0, 0, 0)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:cs"), ascii_font)
    rFonts.set(qn("w:eastAsia"), eastasia)
    rFonts.set(qn("w:hint"), "eastAsia")


def no_auto_space(p):
    pPr = p._p.get_or_add_pPr()
    for tag in ("w:autoSpaceDE", "w:autoSpaceDN"):
        el = OxmlElement(tag)
        el.set(qn("w:val"), "0")
        pPr.insert_element_before(el, "w:bidi", "w:adjustRightInd", "w:snapToGrid",
                                  "w:spacing", "w:ind", "w:contextualSpacing",
                                  "w:mirrorIndents", "w:suppressOverlap", "w:jc",
                                  "w:textDirection", "w:textAlignment",
                                  "w:textboxTightWrap", "w:outlineLvl", "w:divId",
                                  "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange")


def add_para(doc, text, indent=True, bold=False, align="both", size=10.5,
             keep_next=False, space_line=13):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = Pt(space_line)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    if indent:
        pf.first_line_indent = Pt(21.0 if size == 10.5 else 19.0)
    pf.alignment = {"both": WD_ALIGN_PARAGRAPH.JUSTIFY,
                    "center": WD_ALIGN_PARAGRAPH.CENTER,
                    "left": WD_ALIGN_PARAGRAPH.LEFT,
                    "right": WD_ALIGN_PARAGRAPH.RIGHT}[align]
    pf.keep_with_next = keep_next
    no_auto_space(p)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold)
    return p


def add_h1(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(3)
    pf.space_after = Pt(0)
    pf.line_spacing = Pt(18)
    pf.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
    pf.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, eastasia=HEI, ascii_font=HEI, size=14)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.line_spacing = Pt(13)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.keep_with_next = True
    no_auto_space(p)
    r = p.add_run(text)
    set_run_font(r, size=10.5, bold=True)
    return p


def add_fig(doc, name, width, caption):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Pt(0)
    pf.line_spacing = Pt(1)
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Inches(width))
    cp = add_para(doc, caption, indent=False, align="center", keep_next=False)
    return p, cp


def style_table_props(tbl, width_in, left=40, right=40):
    tblPr = tbl._tbl.tblPr
    for child in list(tblPr):
        tblPr.remove(child)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(width_in * 1440)))
    tblW.set(qn("w:type"), "dxa")
    tblPr.append(tblW)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tblPr.append(jc)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "auto")
        borders.append(el)
    tblPr.append(borders)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    mar = OxmlElement("w:tblCellMar")
    for side, w in (("top", 0), ("left", left), ("bottom", 0), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(w))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def cell_border(cell, edge, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        v = tcPr.find(qn("w:vAlign"))
        if v is not None:
            v.addprevious(tcBorders)
        else:
            tcPr.append(tcBorders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    tcBorders.append(el)


def add_table(doc, caption, data, widths, font_size=10.0, header_bold=True):
    cap = add_para(doc, caption, indent=False, align="center", keep_next=True, size=10.5)
    rows, cols = len(data), len(data[0])
    tbl = doc.add_table(rows=rows, cols=cols)
    tbl.autofit = False
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    style_table_props(tbl, sum(widths))
    # LibreOffice honours the table grid, Word honours cell widths: set both.
    for grid_col, w in zip(tbl._tbl.tblGrid.gridCol_lst, widths):
        grid_col.set(qn("w:w"), str(int(w * 1440)))
    for row in tbl.rows:
        for cell, w in zip(row.cells, widths):
            cell.width = Inches(w)
    for i, row_data in enumerate(data):
        tr = tbl.rows[i]
        trPr = tr._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        h = OxmlElement("w:trHeight")
        h.set(qn("w:val"), "205" if i == 0 else "190")
        h.set(qn("w:hRule"), "atLeast")
        trPr.append(h)
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for j, txt in enumerate(row_data):
            cell = tr.cells[j]
            cell.vertical_alignment = 1
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = Pt(1)
            pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            # Keep short tables on one page: chain rows with keep-with-next.
            pf.keep_with_next = (i < rows - 1)
            no_auto_space(p)
            r = p.add_run(str(txt))
            set_run_font(r, size=font_size, bold=(i == 0 and header_bold))
            if i == 0:
                cell_border(cell, "top", 12)
                cell_border(cell, "bottom", 6)
            if i == rows - 1:
                cell_border(cell, "bottom", 12)
    return tbl


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

def blocks():
    mlp, cnn, lstm, sas = M["MLP"], M["CNN1D"], M["LSTM"], M["SASRec"]
    B = []
    B.append(("title", "基于用户评分序列的电影个性化推荐预测"))
    B.append(("info", "课程 深度学习　　专业 软件工程　　班级 软工2班　　组长 潘佳威（121052024042）"))
    B.append(("info", "组员 吴香炬 周志泽 陈龙坤 陈孝游 刘广　　日期 2026年12月20日"))
    B.append(("info_link", "开源地址 " + REPO_URL))

    # ---------------- 1 ----------------
    B.append(("h1", "一、任务定义与相关工作"))
    B.append(("p", "本文的任务是给定用户按时间排序的历史评分序列，预测其下一部最可能评分的电影，并为每位用户输出长度为10的推荐列表。实验在MovieLens-Small上进行，先比较多层感知机（MLP）、一维卷积网络（1D-CNN）、长短期记忆网络（LSTM）和轻量自注意力模型（SASRec）四种课程范围内的模型，再在同一协议下检验侧信息融合与GAN序列增强的增益。"))
    B.append(("p", "评价指标沿用作业要求的三项。AUC对每位用户的100个候选计算ROC-AUC，再对610位用户取平均，另给出把61,000行合并计算的global AUC作参照；MAP@10与NDCG@10先把候选按打分降序排列并截取前10，在每位用户只有一个正样本时，若正样本排在第r位（r≤10），AP=1/r，NDCG=1/log2(r+1)，否则为0，最后对用户取平均；同时报告命中率HR@10。"))
    B.append(("p", "相关工作可分三支。NCF把用户与物品嵌入拼接后送入MLP，用非线性交互替代内积[2]，但每条评分是独立样本，无法利用先后顺序。序列推荐中，FPMC用马尔可夫链刻画相邻物品转移[3]，GRU4Rec用循环网络建模会话点击[4]，Caser用水平与垂直卷积提取最近物品嵌入的局部模式[5]，SASRec用因果自注意力直接建模长程依赖[6]。题材与流行度等侧信息对长尾物品有价值，本文的统计量只在训练集计算以避免泄漏。SeqGAN与IRGAN把对抗训练用于离散序列和检索排序[7,8]，离散词元不可导，常用Gumbel-Softmax松弛[9]。本文把9,724部电影聚成64簇，把一次评分表示为“簇编号×10+评分等级”的词元，用条件GAN生成合成评分序列再回译成真实电影与评分。"))
    # ---------------- 2 ----------------
    B.append(("h1", "二、数据探索与实验设计"))
    B.append(("p", f"数据来自MovieLens-Small[1]，含{EDA['n_ratings']:,}条评分、{EDA['n_users']}位用户、{EDA['n_items_rated']:,}部有评分的电影（片库9,742部），时间跨度1996至2018年。评分均值3.50、标准差1.04，矩阵密度1.70%。每用户评分中位数70.5（20至2,698），每部电影中位数3（最多329），有{EDA['items_with_lt5_ratings']:,}部（{EDA['items_with_lt5_share']:.1f}%）电影评分不足5条。图1给出两项分布的双对数曲线，物品侧尾部更平，热门片吸收了大部分评分。"))
    B.append(("fig", "eda_activity_longtail.png", 3.85, "图1用户活跃度与物品流行度的双对数分布"))
    B.append(("p", f"按用户时间顺序留一划分：最后一条评分作测试，倒数第二条作验证，其余训练，得到{EDA['split_train']:,}／{EDA['split_val']}／{EDA['split_test']}条，并可构造{EDA['train_samples_next_item']:,}个下一项预测样本。时间戳精确到秒，610位用户中{EDA['tied_last_two_users']}位（{EDA['tied_last_two_share']:.1f}%）最后两条评分同秒；同一时间戳内按原始CSV行序确定先后并固定随机种子。测试目标中有24部电影未在训练集出现，65部只有1至4条训练评分，这组冷启动与长尾样本在4.4节分桶分析。"))
    B.append(("table", "表1数据集统计与时间留一划分",
              [["项目", "数值", "项目", "数值"],
               ["评分记录", f"{EDA['n_ratings']:,}", "用户／有评分电影", f"{EDA['n_users']}／{EDA['n_items_rated']:,}"],
               ["评分均值±标准差", "3.50±1.04", "用户-电影矩阵密度", f"{EDA['matrix_density']:.2f}%"],
               ["每用户评分中位数", f"{EDA['ratings_per_user_median']}（20–2,698）", "每电影评分中位数", "3（329）"],
               ["评分不足5条的电影", f"{EDA['items_with_lt5_ratings']:,}（{EDA['items_with_lt5_share']:.1f}%）", "时间跨度", "1996–2018"],
               ["训练／验证／测试", "99,616／610／610", "下一项训练样本", f"{EDA['train_samples_next_item']:,}"]],
              [1.55, 1.55, 1.45, 1.40], 9.5))
    B.append(("p", "验证与测试各构造一份固定候选表，每位用户1个正样本加99个均匀抽样负样本，负样本排除该用户在训练、验证、测试中全部互动；所有模型共用同一候选表，测试指标只在验证集选定最佳轮次后计算一次。训练统一用Adam[10]，学习率1e-3，权重衰减1e-5，batch为256（MLP为1024），每正样本配4个负样本，最大序列长度50，验证集NDCG@10早停（耐心5轮；MLP的验证曲线前9轮处于平台，同样早停会在第8轮被终止，故MLP固定训练30轮取验证最优），随机种子42，在Apple M3的MPS上训练。"))
    # ---------------- 3 ----------------
    B.append(("h1", "三、模型方法"))
    B.append(("p", "图2把四个模型放在同一视图中。序列模型把电影编号和评分等级分别嵌入为64维和8维，拼成72维的事件向量；编码器输出64维用户表示h，再与候选电影的64维输出嵌入做点积得到打分。输出嵌入与输入嵌入共享权重，训练目标是1正4负的二元交叉熵，负样本从该用户训练集未出现的电影中均匀抽取。"))
    B.append(("fig", "architecture.png", 4.75, "图2四种模型的结构对照"))
    B.append(("p", "MLP是不看序列的基线：用户与电影编号各用32维嵌入，拼接后过64–128–64–1的两层感知机输出logit，共347,329个参数，只能记住用户偏好而忽略评分顺序。"))
    B.append(("p", "1D-CNN把最近50次评分的事件嵌入送入卷积核为2、3、5的三个分支（各32通道），ReLU后做掩码均值池化，经线性层得到h（651,832个参数）。不同卷积核覆盖相邻2至5次评分的局部组合，平移不变性使模式不依赖具体位置，均值池化兼容变长历史。"))
    B.append(("p", "LSTM把事件序列送入单层64维循环网络，取最后一个有效位置的隐状态，经LayerNorm、GELU与dropout(0.2)得到h（662,104个参数）。门控状态能保留很久以前的偏好，也会随最近评分改写。"))
    B.append(("p", "SASRec-lite用线性层把事件压到64维，加位置嵌入与LayerNorm，经过2层因果自注意力（2头，前馈128维，pre-LN，dropout 0.2），取最后有效位置得到h（697,560个参数）。自注意力让任意位置一步看到全部历史，但参数最多、对稀疏数据更敏感。"))
    if FUS is not None:
        fuz_extra = FUS["params"] - lstm["params"]
        B.append(("p", f"侧信息融合以LSTM为骨干（融合后{FUS['params']:,}个参数，多{fuz_extra:,}个）。物品侧特征24维（20个题材多热、log(1+训练集评分数)归一化、训练集平均分、标准差、年份归一化）经24–64–64的MLP后与电影ID嵌入相加；用户侧把历史题材向量按评分加权平均，经20–64–64的MLP后加到h。两个投影层末层零初始化，模型从LSTM的解出发只学侧信息修正。"))
    B.append(("p", "GAN模块不直接生成9,724维电影词表。在训练集上对评分矩阵做24维SVD，物品因子与20维题材、归一化流行度拼接后K-Means聚成64簇（每簇53至365部电影），一次评分表示为640个词元之一。生成器把32维噪声与位置嵌入相加送入64维LSTM，输出经Gumbel-Softmax直通采样；判别器用词元与位置嵌入接64维GRU，掩码均值池化与末状态拼接后过谱归一化线性层，采用二元交叉熵对抗损失。生成器输出层偏置用真实词元对数频率初始化，并加权重0.5的可微边际项以抑制词频漂移。每步更新5次判别器、1次生成器，共1500步。解码时按训练集流行度在簇内加权抽取电影，评分还原为0.5至5.0；共生成2000条，增强实验取前1000条作为额外训练序列加入序列模型。"))
    # ---------------- 4 ----------------
    def tm(m, split="test"):
        return M[m][split]

    def sl(model, bucket, col="ndcg@10"):
        return float(SLICES[(SLICES["model"] == model) & (SLICES["bucket"] == bucket)][col].iloc[0])

    B.append(("h1", "四、实验结果与分析"))
    B.append(("h2", "4.1四种模型的整体对比"))
    B.append(("table", "表2四种模型与流行度基线在测试集上的结果（最优轮次由验证集NDCG@10选定）",
              [["模型", "参数量", "验证NDCG@10", "AUC", "MAP@10", "NDCG@10", "HR@10"],
               ["MostPop", "—", "—", r4(POP["auc"]), r4(POP["map@10"]), r4(POP["ndcg@10"]), r4(POP["hr@10"])],
               ["MLP", f"{mlp['params']:,}", r4(mlp["val"]["ndcg@10"]), r4(mlp["test"]["auc"]), r4(mlp["test"]["map@10"]), r4(mlp["test"]["ndcg@10"]), r4(mlp["test"]["hr@10"])],
               ["1D-CNN", f"{cnn['params']:,}", r4(cnn["val"]["ndcg@10"]), r4(cnn["test"]["auc"]), r4(cnn["test"]["map@10"]), r4(cnn["test"]["ndcg@10"]), r4(cnn["test"]["hr@10"])],
               ["LSTM", f"{lstm['params']:,}", r4(lstm["val"]["ndcg@10"]), r4(lstm["test"]["auc"]), r4(lstm["test"]["map@10"]), r4(lstm["test"]["ndcg@10"]), r4(lstm["test"]["hr@10"])],
               ["SASRec", f"{sas['params']:,}", r4(sas["val"]["ndcg@10"]), r4(sas["test"]["auc"]), r4(sas["test"]["map@10"]), r4(sas["test"]["ndcg@10"]), r4(sas["test"]["hr@10"])]],
              [0.85, 0.95, 1.02, 0.74, 0.78, 0.82, 0.74], 9.8))
    b_lstm, b_sas, b_cnn = BOOT["LSTM"], BOOT["SASRec"], BOOT["CNN1D"]
    B.append(("p", f"LSTM在四项指标上最好：测试AUC {r4(lstm['test']['auc'])}、MAP@10 {r4(lstm['test']['map@10'])}、NDCG@10 {r4(lstm['test']['ndcg@10'])}、HR@10 {r4(lstm['test']['hr@10'])}。相对MLP，NDCG@10高{b_lstm['ndcg@10']['diff']:.4f}（配对bootstrap 95%置信区间[{b_lstm['ndcg@10']['ci_low']:.4f}, {b_lstm['ndcg@10']['ci_high']:.4f}]，p={b_lstm['ndcg@10']['p_value']:.3f}），MAP@10高{b_lstm['map@10']['diff']:.4f}（p={b_lstm['map@10']['p_value']:.3f}），AUC高{b_lstm['auc']['diff']:.4f}但未达显著（p={b_lstm['auc']['p_value']:.3f}）。SASRec次之，NDCG@10比MLP高{b_sas['ndcg@10']['diff']:.4f}（p={b_sas['ndcg@10']['p_value']:.3f}），AUC与MAP@10的差异也不显著（p={b_sas['auc']['p_value']:.3f}、{b_sas['map@10']['p_value']:.3f}）。1D-CNN与MLP基本持平，AUC仅差{b_cnn['auc']['diff']:+.5f}（p={b_cnn['auc']['p_value']:.3f}），NDCG@10反而低{abs(b_cnn['ndcg@10']['diff']):.4f}（p={b_cnn['ndcg@10']['p_value']:.3f}）。可见在本数据上，一维卷积没有带来可见增益，循环结构才是更有效的序列建模方式。文中差值与bootstrap结果均由未舍入数值计算，个别末位与表内舍入值相减相差0.0001。"))
    B.append(("p", f"基线MostPop的AUC为{r4(POP['auc'])}，MAP@10与NDCG@10只有{r4(POP['map@10'])}和{r4(POP['ndcg@10'])}。正样本有六成以上是训练集20条以上评分的热门片，按流行度能把它们送进前10，却难稳定压到第1位，AP与NDCG随位置迅速衰减，只看AUC会高估非个性化方法。SASRec的global AUC为{r4(sas['test']['auc_global'])}，高于LSTM的{r4(lstm['test']['auc_global'])}，但macro AUC与NDCG@10都更低，因为global AUC混合了不同用户的候选，而主指标按用户先算后平均，更贴近每人一份Top-10的任务。"))
    B.append(("fig", "training_curves.png", 4.95, "图3四种模型的验证集NDCG@10与训练损失曲线"))
    B.append(("p", f"图3显示四条轨迹不同。MLP的验证NDCG@10前9轮停在0.35附近，第10轮起随训练损失下降稳步上升，第{mlp['best_epoch']}轮达到{r4(mlp['val']['ndcg@10'])}，之后回落；若同样按耐心5轮早停，它会在第8轮被提前终止，因此MLP固定训练30轮取验证最优。1D-CNN与LSTM前10轮快速上升，之后小幅改善，LSTM在第{lstm['best_epoch']}轮达到{r4(lstm['val']['ndcg@10'])}；SASRec第{sas['best_epoch']}轮达到{r4(sas['val']['ndcg@10'])}后验证指标回落，训练损失却从0.19降到0.14以下，属于典型过拟合，早停对它是必需的。"))

    B.append(("h2", "4.2侧信息融合与长尾分析"))
    if FUS is not None:
        ft = FUS["test"]
        d_auc = ft["auc"] - lstm["test"]["auc"]
        d_map = ft["map@10"] - lstm["test"]["map@10"]
        d_ndcg = ft["ndcg@10"] - lstm["test"]["ndcg@10"]
        d_hr = ft["hr@10"] - lstm["test"]["hr@10"]
        ex = EXTRA.get("FusionLSTM_vs_LSTM", {})
        p_txt = ""
        if ex:
            p_txt = (f"配对bootstrap给出的NDCG@10差值为{d_ndcg:.4f}（95%置信区间[{ex['ndcg@10']['ci_low']:.4f}, {ex['ndcg@10']['ci_high']:.4f}]，p={ex['ndcg@10']['p_value']:.3f}），"
                     f"AUC差值为{d_auc:.4f}（p={ex['auc']['p_value']:.4f}），MAP@10差值为{d_map:.4f}（p={ex['map@10']['p_value']:.3f}）。")
        B.append(("p", f"表3给出融合模型Fusion-LSTM与骨干LSTM的对比。融合后测试AUC为{r4(ft['auc'])}（{d_auc:+.4f}），MAP@10为{r4(ft['map@10'])}（{d_map:+.4f}），NDCG@10为{r4(ft['ndcg@10'])}（{d_ndcg:+.4f}），HR@10为{r4(ft['hr@10'])}（{d_hr:+.4f}）。{p_txt}两个投影层末层零初始化，参数量只多{FUS['params'] - lstm['params']:,}，最佳轮次还从28提前到{FUS['best_epoch']}，增益来自特征而非模型容量。"))
        B.append(("table", "表3侧信息融合在测试集整体与按测试目标训练评分条数分桶上的结果",
                  [["模型", "AUC", "MAP@10", "NDCG@10", "HR@10", "NDCG 1–4", "NDCG 5–19", "NDCG 20+"],
                   ["LSTM", r4(lstm["test"]["auc"]), r4(lstm["test"]["map@10"]), r4(lstm["test"]["ndcg@10"]), r4(lstm["test"]["hr@10"]),
                    f"{sl('LSTM', '1-4'):.3f}", f"{sl('LSTM', '5-19'):.3f}", f"{sl('LSTM', '20+'):.3f}"],
                   ["Fusion-LSTM", r4(ft["auc"]), r4(ft["map@10"]), r4(ft["ndcg@10"]), r4(ft["hr@10"]),
                    f"{sl('FusionLSTM', '1-4'):.3f}", f"{sl('FusionLSTM', '5-19'):.3f}", f"{sl('FusionLSTM', '20+'):.3f}"],
                   ["差值", f"{d_auc:+.4f}", f"{d_map:+.4f}", f"{d_ndcg:+.4f}", f"{d_hr:+.4f}",
                    f"{sl('FusionLSTM', '1-4') - sl('LSTM', '1-4'):+.3f}", f"{sl('FusionLSTM', '5-19') - sl('LSTM', '5-19'):+.3f}", f"{sl('FusionLSTM', '20+') - sl('LSTM', '20+'):+.3f}"]],
                  [0.98, 0.58, 0.64, 0.78, 0.58, 0.80, 0.84, 0.78], 9.8))
        B.append(("p", f"增益分布很不均匀。测试目标在训练集只有1–4条评分的65位用户，NDCG@10从{sl('LSTM', '1-4'):.3f}升到{sl('FusionLSTM', '1-4'):.3f}，AUC从{sl('LSTM', '1-4', 'auc'):.3f}升到{sl('FusionLSTM', '1-4', 'auc'):.3f}；目标有5–19条训练评分的125位用户NDCG@10从{sl('LSTM', '5-19'):.3f}升到{sl('FusionLSTM', '5-19'):.3f}；目标是20条以上热门片的396位用户差值只有{sl('FusionLSTM', '20+') - sl('LSTM', '20+'):+.3f}。目标在训练集没有评分的24部冷启动电影，两种模型NDCG@10都是0，AUC从{sl('LSTM', '0', 'auc'):.3f}降到{sl('FusionLSTM', '0', 'auc'):.3f}，并没有被救回来。原因是目标电影在训练集没有评分时，评分数、均分、标准差全为0，题材与年份成了唯一信号，而物品嵌入又是未训练的随机向量，融合层没有学会在特征缺失时退回纯内容打分。融合改善的是有少量反馈的长尾物品，离零样本冷启动还有距离。"))
    B.append(("h2", "4.3 GAN合成序列的质量与增强效果"))
    B.append(("table", "表4 GAN合成序列与真实训练序列的分布对比（真实侧取581条满20条的用户尾部窗口，合成侧取全部2000条）",
              [["指标", "真实序列", "GAN合成序列", "说明"],
               ["评分分布总变差距离", "—", f"{GAN['rating_tv_distance']:.4f}", "越小越接近"],
               ["题材分布总变差距离", "—", f"{GAN['genre_tv_distance']:.4f}", "越小越接近"],
               ["长尾物品占比", f"{GAN['longtail_share_real']:.4f}", f"{GAN['longtail_share_synth']:.4f}", "训练集评分≤5条"],
               ["序列内物品多样性", f"{GAN['intra_seq_diversity_real']:.3f}", f"{GAN['intra_seq_diversity_synth']:.3f}", "唯一物品数／序列长"]],
              [1.55, 1.20, 1.35, 1.85], 9.8))
    B.append(("p", f"GAN训练从初始判别器损失1.391降到第1500步的1.037，判别器给真实序列的平均概率由0.471升到0.645，给合成序列由0.472降到0.373，双方在温和的对抗水平停住。表4与图4检查合成分布，评分与题材的总变差距离为{GAN['rating_tv_distance']:.4f}和{GAN['genre_tv_distance']:.4f}，长尾占比{GAN['longtail_share_synth']:.4f}对{GAN['longtail_share_real']:.4f}，序列内没有重复物品；按等量样本对比，前610条合成序列覆盖训练集{EQC['synth610_coverage']:.1%}的物品，610位用户的真实尾部窗口为{EQC['real610_coverage']:.1%}。合成序列平均评分{EQC['synth_mean_rating']:.2f}，低于同长度真实尾部窗口的{EQC['real_tail_mean_rating']:.2f}，只接近训练集总体均值{EQC['train_mean_rating']:.2f}。合成序列没有退化到单一模式，但这些指标只说明边际分布与多样性合理，不能证明转移顺序与真实用户一致；对词元二元组的检查发现，合成序列相邻词元的条件分布与真实序列仍有明显差距，判别器保留区分度正来源于此。"))
    B.append(("fig", "gan_distributions.png", 4.7, "图4真实训练序列与GAN合成序列的评分及题材分布"))
    if AUG is not None and FT_GAN is not None:
        aug_rows = AUG.set_index("model")
        g = aug_rows.loc["LSTM+GAN"]
        rg = aug_rows.loc["LSTM+Rand"]
        ex = EXTRA.get("LSTM+GAN+FT_vs_LSTM", {})
        exr = EXTRA.get("LSTM+GAN+FT_vs_LSTM+Rand+FT", {})
        rows = [["LSTM（仅真实数据）", "99,006", r4(lstm["test"]["auc"]), r4(lstm["test"]["map@10"]), r4(lstm["test"]["ndcg@10"]), r4(lstm["test"]["hr@10"])],
                ["LSTM+GAN 混训", "118,006", r4(g["test_auc"]), r4(g["test_map@10"]), r4(g["test_ndcg@10"]), r4(g["test_hr@10"])],
                ["LSTM+随机 混训", "118,006", r4(rg["test_auc"]), r4(rg["test_map@10"]), r4(rg["test_ndcg@10"]), r4(rg["test_hr@10"])]]
        if FT_RAND is not None:
            rows.append(["GAN预训练+真实微调", "118,006→\n99,006", r4(FT_GAN["test"]["auc"]), r4(FT_GAN["test"]["map@10"]), r4(FT_GAN["test"]["ndcg@10"]), r4(FT_GAN["test"]["hr@10"])])
            rows.append(["随机预训练+真实微调", "118,006→\n99,006", r4(FT_RAND["test"]["auc"]), r4(FT_RAND["test"]["map@10"]), r4(FT_RAND["test"]["ndcg@10"]), r4(FT_RAND["test"]["hr@10"])])
        B.append(("table", "表5 GAN合成序列用于LSTM数据增强的测试结果（后两行为两阶段：先用含合成序列的数据训练30轮，再用真实数据微调10轮）",
                  [["训练数据与方式", "下一项样本", "AUC", "MAP@10", "NDCG@10", "HR@10"]] + rows,
                  [1.55, 1.42, 0.68, 0.74, 0.80, 0.66], 9.8))
        dmap = FT_GAN["test"]["map@10"] - lstm["test"]["map@10"]
        dnd = FT_GAN["test"]["ndcg@10"] - lstm["test"]["ndcg@10"]
        dauc = FT_GAN["test"]["auc"] - lstm["test"]["auc"]
        dv_nd = FT_GAN["val"]["ndcg@10"] - lstm["val"]["ndcg@10"]
        if FT_RAND is not None:
            dv_rand = FT_RAND["val"]["ndcg@10"] - lstm["val"]["ndcg@10"]
            dt_rand = FT_RAND["test"]["ndcg@10"] - lstm["test"]["ndcg@10"]
            B.append(("p", f"直接混训的效果是负的。加入1000条GAN序列后测试AUC下降{abs(g['test_auc'] - lstm['test']['auc']):.4f}、NDCG@10下降{abs(g['test_ndcg@10'] - lstm['test']['ndcg@10']):.4f}，同数量随机序列的NDCG@10也下降{abs(rg['test_ndcg@10'] - lstm['test']['ndcg@10']):.4f}。合成序列的评分、题材与流行度虽与真实接近，但相邻词元的条件分布偏差较大，直接当真实样本训练会把错误转移教给模型，合成数据越多噪声越大。换成两阶段训练后方向反转：先用含GAN序列的数据训练30轮，再只用真实数据微调10轮，最好验证结果出现在微调第5轮，验证NDCG@10比基线高{dv_nd:.4f}（{r4(FT_GAN['val']['ndcg@10'])}对{r4(lstm['val']['ndcg@10'])}），测试MAP@10高{dmap:.4f}、NDCG@10高{dnd:.4f}，AUC变化{dauc:+.4f}，HR@10变化{FT_GAN['test']['hr@10'] - lstm['test']['hr@10']:+.4f}。同流程的随机序列预训练微调后验证NDCG@10变化{dv_rand:+.4f}、测试NDCG@10变化{dt_rand:+.4f}，没有复现这种改善，说明收益来自GAN序列的结构而非任意合成数据。"))
            if ex:
                B.append(("p", f"幅度必须说清楚。配对bootstrap下GAN预训练微调相对基线的NDCG@10差值为{ex['ndcg@10']['diff']:.4f}（95%置信区间[{ex['ndcg@10']['ci_low']:.4f}, {ex['ndcg@10']['ci_high']:.4f}]，p={ex['ndcg@10']['p_value']:.3f}），MAP@10差值{ex['map@10']['diff']:.4f}（p={ex['map@10']['p_value']:.3f}），AUC差值{ex['auc']['diff']:.4f}（p={ex['auc']['p_value']:.3f}），都不显著；相对随机预训练微调的NDCG@10差值{exr.get('ndcg@10', {}).get('diff', 0):.4f}（p={exr.get('ndcg@10', {}).get('p_value', 1):.3f}）。因此更准确的说法是，GAN增强在两阶段训练下给出了一致为正但幅度很小的排序指标改善，尚不足以宣称稳定提升；直接混训则明确有害。"))
    B.append(("h2", "4.4错误分析与诊断"))
    B.append(("p", f"错误集中在长尾。以LSTM为例，测试目标在训练集有20条以上评分的396位用户AUC {sl('LSTM', '20+', 'auc'):.3f}、NDCG@10 {sl('LSTM', '20+'):.3f}，整体指标主要由他们支撑；目标有5–19条训练评分的125位用户NDCG@10为{sl('LSTM', '5-19'):.3f}；目标只有1–4条的65位仅{sl('LSTM', '1-4'):.3f}；目标未在训练集出现的24部电影AUC {sl('LSTM', '0', 'auc'):.3f}、NDCG@10为0，接近随机猜测。测试正样本的流行度分布为24、65、125、396，前三个长尾档合计214位用户（35%），却贡献了绝大部分误差。"))
    B.append(("p", f"时间戳并列是另一处干扰。94位最后两条评分同秒的用户，LSTM的NDCG@10为{sl('LSTM', 'tied'):.3f}，516位无并列用户为{sl('LSTM', 'untied'):.3f}；Fusion-LSTM为{sl('FusionLSTM', 'tied'):.3f}与{sl('FusionLSTM', 'untied'):.3f}。并列组高约0.13，可能因为同一批补评中相邻两条本就相近，序列模型更容易猜中。剔除并列组后LSTM仍最好、Fusion-LSTM仍高0.027，主结论不变，但0.497的总体NDCG中有一段来自较容易的并列样本。"))

    if FULL is not None:
        B.append(("h2", "4.5全量排序与推荐实例"))
        rows6 = [["模型", "HR@10", "MAP@10", "NDCG@10", "中位排名"]]
        order = ["MLP", "CNN1D", "LSTM", "SASRec", "FusionLSTM", "LSTM+GAN+FT"]
        names = {"MLP": "MLP", "CNN1D": "1D-CNN", "LSTM": "LSTM", "SASRec": "SASRec",
                 "FusionLSTM": "Fusion-LSTM", "LSTM+GAN+FT": "LSTM+GAN+FT"}
        for k in order:
            if k in FULL.index:
                r = FULL.loc[k]
                rows6.append([names[k], f"{r['full_hr@10']:.4f}", f"{r['full_map@10']:.4f}",
                              f"{r['full_ndcg@10']:.4f}", f"{int(r['median_rank'])}"])
        fl, ll, gl = FULL.loc["FusionLSTM"], FULL.loc["LSTM"], FULL.loc["LSTM+GAN+FT"]
        HR_LIST = "、".join(f"{FULL.loc[k]['full_hr@10']:.4f}" for k in order if k in FULL.index)
        ND_LIST = "、".join(f"{FULL.loc[k]['full_ndcg@10']:.4f}" for k in order if k in FULL.index)
        B.append(("p", f"作为稳健性检查，我把候选从100个扩大到全部9,724部电影，屏蔽训练与验证中已看过的物品后对唯一测试目标排序。指标随候选规模自然下降，但模型排序变了：MLP、1D-CNN、LSTM、SASRec、Fusion-LSTM与LSTM+GAN+FT的全量HR@10依次为{HR_LIST}，NDCG@10依次为{ND_LIST}。MLP的全量HR@10为{FULL.loc['MLP']['full_hr@10']:.4f}，高于1D-CNN、SASRec与Fusion-LSTM，但全量NDCG@10只有{FULL.loc['MLP']['full_ndcg@10']:.4f}，命中的名次更靠后。LSTM的两项都高于Fusion-LSTM，但Fusion-LSTM的中位排名{int(fl['median_rank'])}优于LSTM的{int(ll['median_rank'])}，它把目标整体向前推，却更少冲进前10；GAN预训练微调的LSTM反而最好，HR@10为{gl['full_hr@10']:.4f}、NDCG@10为{gl['full_ndcg@10']:.4f}。每100位用户只有约7位的测试电影进入全量Top-10，绝对水平仍然低。侧信息融合的收益依赖候选集构成，在大量缺少训练统计的冷门电影里，它的校准还不够。"))
        B.append(("p", "最后给出一个真实的输出示例。按用户1最近5条评分（McHale\'s Navy 3分、Tombstone 5分、¡Three Amigos! 4分、Back to the Future Part III 4分、20 Dates 4分），Fusion-LSTM在全部未看过的电影中给出的Top-10依次为Top Gun (1986)、The Cell (2000)、The Perfect Storm (2000)、Bill & Ted\'s Excellent Adventure (1989)、Unbreakable (2000)、Field of Dreams (1989)、The Karate Kid, Part II (1986)、Rocky IV (1985)、Star Trek: Insurrection (1998)、The Breakfast Club (1985)。10部中有7部为80至90年代作品，其余3部为2000年上映；题材以动作、冒险、喜剧与科幻为主，与该用户近期偏好的西部片、喜剧片方向一致。单户示例只作直观检查，模型优劣以统计表为准。"))

    # ---------------- 5 ----------------
    B.append(("h1", "五、讨论与改进"))
    B.append(("p", "实验有三处局限。评测给每位用户1正99负的固定候选，负样本全局均匀抽取，既未按热度分层也未加入难负样本；真实系统要在近万部电影上全量排序，本文数字适合模型间相对比较，不宜直接当作上线指标。每位用户只有1个正样本，单条样本波动大，因此本文用配对bootstrap给出置信区间。MovieLens-Small的610位用户每人至少20条评分，结论不能直接推广到新用户。改进方向包括：SASRec加入更强正则或缩小注意力维度；1D-CNN加残差与位置感知池化；融合模型在评分数为0时用缺失标记并屏蔽物品ID分支，只靠题材与年份；利用1,589个文本标签或片名经预训练语言模型编码补足冷启动；GAN解码时用物品嵌入做近邻精修或改用扩散模型，减少64簇粒度对系列片、导演等细粒度偏好的抹平。四个模型与两个扩展共用数据、候选、早停与指标代码，Notebook可复现全部流程。"))

    # ---------------- 6 ----------------
    B.append(("h1", "六、结论"))
    B.append(("p", f"本文在MovieLens-Small上按统一的时间留一协议比较了四种课程范围内的序列推荐模型。LSTM的测试AUC为{r4(lstm['test']['auc'])}、MAP@10为{r4(lstm['test']['map@10'])}、NDCG@10为{r4(lstm['test']['ndcg@10'])}，四项指标均最好；相对MLP，NDCG@10与MAP@10的提升在配对bootstrap下显著，AUC差异不显著。1D-CNN与MLP基本持平，SASRec略高于MLP但差异不显著，且验证指标较早见顶。侧信息融合把AUC提高到{r4(FUS['test']['auc'])}、NDCG@10提高到{r4(FUS['test']['ndcg@10'])}，提升主要落在有少量训练反馈的长尾物品上。GAN合成评分序列在评分、题材与流行度分布上接近真实数据，但直接混训有害，两阶段预训练加微调只带来小幅且不显著的排序增益，整体收益远小于侧信息融合。所有代码、日志、结果表与Notebook已开源在{REPO_URL}。"))

    # ---------------- refs ----------------
    B.append(("h1", "参考文献"))
    B.append(("refs", [
        "[1] Harper F M, Konstan J A. The MovieLens datasets: History and context[J]. ACM Transactions on Interactive Intelligent Systems, 2015, 5(4): 1-19.",
        "[2] He X, Liao L, Zhang H, et al. Neural collaborative filtering[C]//Proceedings of the 26th International Conference on World Wide Web. 2017: 173-182.",
        "[3] Rendle S, Freudenthaler C, Schmidt-Thieme L. Factorizing personalized Markov chains for next-basket recommendation[C]//Proceedings of the 19th International Conference on World Wide Web. 2010: 811-820.",
        "[4] Hidasi B, Karatzoglou A, Baltrunas L, et al. Session-based recommendations with recurrent neural networks[C]//International Conference on Learning Representations. 2016.",
        "[5] Tang J, Wang K. Personalized top-N sequential recommendation via convolutional sequence embedding[C]//Proceedings of the 11th ACM International Conference on Web Search and Data Mining. 2018: 565-573.",
        "[6] Kang W C, McAuley J. Self-attentive sequential recommendation[C]//2018 IEEE International Conference on Data Mining. 2018: 197-206.",
        "[7] Yu L, Zhang W, Wang J, et al. SeqGAN: Sequence generative adversarial nets with policy gradient[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2017: 2852-2858.",
        "[8] Wang J, Yu L, Zhang W, et al. IRGAN: A minimax game for unifying generative and discriminative information retrieval models[C]//Proceedings of the 40th International ACM SIGIR Conference on Research and Development in Information Retrieval. 2017: 515-524.",
        "[9] Jang E, Gu S, Poole B. Categorical reparameterization with Gumbel-Softmax[C]//International Conference on Learning Representations. 2017.",
        "[10] Kingma D P, Ba J. Adam: A method for stochastic optimization[C]//International Conference on Learning Representations. 2015.",
    ]))
    return B


def add_page_footer(doc) -> None:
    """Centred footer: page number over total pages, e.g. "第 3 页 共 6 页"."""
    footer = doc.sections[0].footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(12)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY

    def _run(text=None):
        r = p.add_run(text) if text is not None else p.add_run()
        set_run_font(r, size=9.0)
        return r

    _run("第 ")
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
    r = _run(); r._r.append(fld_begin); r._r.append(instr); r._r.append(fld_sep)
    _run("1")
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    _run()._r.append(fld_end)
    _run(" 页 共 ")
    fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " NUMPAGES "
    fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
    r = _run(); r._r.append(fld_begin); r._r.append(instr); r._r.append(fld_sep)
    _run("6")
    fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
    _run()._r.append(fld_end)
    _run(" 页")


def build():
    doc = Document()
    cp = doc.core_properties
    cp.title = "基于用户评分序列的电影个性化推荐预测"
    cp.author = "潘佳威 吴香炬 周志泽 陈龙坤 陈孝游 刘广"
    cp.last_modified_by = "潘佳威"
    cp.subject = "深度学习期末小组报告"
    cp.keywords = "序列推荐; MovieLens; LSTM; SASRec; 侧信息融合; GAN"
    cp.comments = ""
    cp.category = "课程报告"
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11)
    sec.left_margin = sec.right_margin = Inches(1.25)
    sec.top_margin = sec.bottom_margin = Inches(1.0)

    style = doc.styles["Normal"]
    style.font.name = TNR
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), SONG)

    for block in blocks():
        kind = block[0]
        if kind == "title":
            p = add_para(doc, block[1], indent=False, align="center", size=16)
            for r in p.runs:
                set_run_font(r, eastasia=HEI, ascii_font=HEI, size=16)
        elif kind == "info":
            add_para(doc, block[1], indent=False, size=10.5)
        elif kind == "info_link":
            p = add_para(doc, block[1], indent=False, size=10.5)
        elif kind == "h1":
            add_h1(doc, block[1])
        elif kind == "h2":
            add_h2(doc, block[1])
        elif kind == "p":
            add_para(doc, block[1])
        elif kind == "table":
            add_table(doc, block[1], block[2], block[3], font_size=block[4] if len(block) > 4 else 10.0)
        elif kind == "fig":
            add_fig(doc, block[1], block[2], block[3])
        elif kind == "refs":
            for ref in block[1]:
                p = add_para(doc, ref, indent=False, align="left", size=9.0, space_line=10.5)
                p.paragraph_format.left_indent = Pt(0)

    sectPr = doc.sections[0]._sectPr
    grid = sectPr.find(qn("w:docGrid"))
    if grid is not None:
        sectPr.remove(grid)
    add_page_footer(doc)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print("saved", OUT)


if __name__ == "__main__":
    build()
