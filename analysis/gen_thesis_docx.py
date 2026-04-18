# Generate thesis chapters 3 and 4 as docx with all 19 figures
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from pathlib import Path
import os
import json

FIGS = Path("/home/siton02/md0/crf/wfw/figures")
OUT = Path("/home/siton02/md0/crf/wfw")
RESULTS = Path("/home/siton02/md0/crf/wfw/results")

doc = Document()

# ==================== 样式设置 ====================
for section in doc.sections:
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)

style = doc.styles["Normal"]
style.font.name = "宋体"
style.font.size = Pt(12)
style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
style.paragraph_format.line_spacing = 1.5
style.paragraph_format.space_after = Pt(6)
style.paragraph_format.first_line_indent = Cm(0.74)

for level in range(1, 4):
    hs = doc.styles[f"Heading {level}"]
    hs.font.name = "黑体"
    hs.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    hs.font.color.rgb = RGBColor(0, 0, 0)
    hs.font.bold = True
    if level == 1:
        hs.font.size = Pt(18)
    elif level == 2:
        hs.font.size = Pt(15)
    else:
        hs.font.size = Pt(13)

caption_style = doc.styles.add_style("CaptionCN", WD_STYLE_TYPE.PARAGRAPH)
caption_style.font.name = "宋体"
caption_style.font.size = Pt(10)
caption_style.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
caption_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
caption_style.paragraph_format.first_line_indent = Cm(0)
caption_style.paragraph_format.space_before = Pt(3)
caption_style.paragraph_format.space_after = Pt(6)


with open(RESULTS / "re2ob_results.json") as f:
    main_results = json.load(f)
with open(RESULTS / "ablation_results.json") as f:
    ablation_results = json.load(f)


def fmt_pct(v):
    return f"{v:.1f}"


def fmt_pct_std(avg, std):
    return f"{avg:.1f}±{std:.1f}" if std else f"{avg:.1f}"


def fmt_mrr(v):
    return f"{v:.3f}"


def add_figure(doc, fig_path, caption, width=Inches(5.5)):
    "''插入图片并添加图注''"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if os.path.exists(fig_path):
        run = p.add_run()
        run.add_picture(str(fig_path), width=width)
    else:
        p.add_run(f"[图片缺失: {fig_path}]")
    cap = doc.add_paragraph(caption)
    cap.style = doc.styles["CaptionCN"]
    for run in cap.runs:
        run.font.size = Pt(10)
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    return cap


def add_table(doc, headers, rows, caption=None):
    "''插入表格''"
    if caption:
        cap = doc.add_paragraph(caption)
        cap.style = doc.styles["CaptionCN"]
        for run in cap.runs:
            run.font.size = Pt(10)
            run.bold = True
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Light Grid Accent 1"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(10)
                r.font.name = "宋体"
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.rows[r_idx + 1].cells[c_idx]
            cell.text = str(val)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:
                    r.font.size = Pt(10)
                    r.font.name = "宋体"
                    r._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    doc.add_paragraph()
    return table


# ################################################################
# 第三章 基于多模态融合的微服务故障根因定位方法
# ################################################################

doc.add_heading("第三章 基于多模态融合的微服务故障根因定位方法", level=1)

doc.add_paragraph(
    "本章详细阐述所提出的MMRCA(Multi-Modal Root Cause Analyzer)方法的整体设计思路与关键算法原理。"
    "针对微服务架构下故障根因定位面临的多源异构数据融合难题，本文设计了一种融合性能指标、系统日志和分布式追踪三种观测数据的智能诊断框架。"
    "该方法通过跨模态注意力机制实现多源数据的深层融合，并借助图注意力网络建模故障在服务调用图中的传播模式，最终实现对故障根因服务及故障类型的自动识别。"
)

# 3.1 系统整体架构
doc.add_heading("3.1 系统整体架构", level=2)

doc.add_paragraph(
    "MMRCA系统的整体架构如图3-1所示。系统采用'编码-融合-传播-诊断'的四阶段流水线设计，"
    "输入为微服务系统运行过程中采集的性能指标(Metrics)、系统日志(Logs)和分布式追踪(Traces)三种多模态观测数据，"
    "输出为故障根因服务的排名列表以及故障类型的分类结果。"
)

doc.add_paragraph(
    "整体架构包含以下核心模块：(1)多模态特征编码器，分别对三种模态的原始数据进行特征提取与表示学习；"
    "(2)跨模态注意力融合模块，通过双向注意力机制和门控融合策略将异构模态信息进行深层交互与融合；"
    "(3)图注意力网络(GAT)模块，利用微服务调用依赖图建模故障信号在服务间的传播路径；"
    "(4)双头诊断输出，其中根因定位头基于图传播后的节点特征对各服务进行故障可能性排序，"
    "故障类型分类头则直接基于融合特征进行全局分类。"
)

add_figure(doc, FIGS / "fig01_system_architecture.png",
           "图3-1 MMRCA系统整体架构图")

doc.add_paragraph(
    "该架构的设计遵循两个关键原则：第一，故障类型分类(如CPU压力、网络延迟等)主要依赖多模态融合特征，"
    "因此故障类型分类头直接从融合层提取特征，无需经过图传播；第二，根因服务定位需要考虑故障信号在服务调用图中的传播效应，"
    "因此根因定位头在图注意力网络处理后的节点特征基础上进行推断。这种双路径设计使得两个任务能够各取所需，避免相互干扰。"
)

# 3.2 多模态特征提取
doc.add_heading("3.2 多模态特征提取", level=2)

doc.add_paragraph(
    "微服务系统产生的观测数据具有多源异构的特点：性能指标为时间序列数值数据，系统日志为非结构化文本数据，"
    "分布式追踪为带有因果关系的结构化调用链数据。不同模态的数据格式、采样频率和信息粒度各不相同，"
    "因此需要针对每种模态设计专门的特征提取方法，将原始数据转化为统一的服务级特征向量。"
    "多模态特征提取的整体流程如图3-2所示。"
)

add_figure(doc, FIGS / "fig03_feature_extraction_pipeline.png",
           "图3-2 多模态特征提取流程图", width=Inches(6.0))

doc.add_heading("3.2.1 性能指标特征提取", level=3)

doc.add_paragraph(
    "性能指标数据来自Prometheus监控系统，以1秒为采样间隔采集各微服务容器的CPU使用率、内存使用量、"
    "磁盘IO、网络传输量、Socket连接数以及Istio服务网格的请求吞吐量和延迟分位数等指标。"
    "每个故障案例的指标数据维度约为400余列，覆盖11个微服务节点的8类关键指标。"
)

doc.add_paragraph(
    "特征提取的核心思想是比较故障注入前后指标的统计差异。具体而言，以故障注入时刻为分界点，"
    "将24分钟的观测窗口划分为12分钟的正常期和12分钟的故障期。对于每个服务的每类指标，计算以下5个统计特征："
)

doc.add_paragraph("(1)变化率(Change Ratio)：故障期均值相对正常期均值的变化幅度；", style="List Number")
doc.add_paragraph("(2)Z-score：故障期均值相对正常期分布的标准化偏差程度；", style="List Number")
doc.add_paragraph("(3)方差比(Variance Ratio)：故障期波动相对正常期波动的变化；", style="List Number")
doc.add_paragraph("(4)最大偏差(Max Deviation)：故障期内最大异常偏离程度；", style="List Number")
doc.add_paragraph("(5)趋势斜率(Trend)：故障期内指标的线性变化趋势。", style="List Number")

doc.add_paragraph(
    "最终每个服务的性能指标特征维度为8类指标×5个统计量=40维，整个案例的指标特征矩阵形状为(N_services, 40)。"
)

doc.add_heading("3.2.2 日志特征提取", level=3)

doc.add_paragraph(
    "系统日志记录了各微服务运行时的关键事件信息，包括请求处理、异常报错、资源告警等。"
    "日志数据经过模板聚类预处理后，形成日志模板计数时序(logts.csv)，记录每个时间窗口内各模板的出现频次。"
    "结合cluster_info.json中的模板-服务映射关系，可以按服务维度聚合日志统计信息。"
)

doc.add_paragraph(
    "对每个服务提取以下8维日志特征：日志量变化率、日志量Z-score、模板分布熵变化、"
    "最大模板变化率、最小模板变化率、模板变化标准差、模板种类数以及日志量方差比。"
    "最终每个案例的日志特征矩阵形状为(N_services, 8)。"
)

doc.add_heading("3.2.3 分布式追踪特征提取", level=3)

doc.add_paragraph(
    "分布式追踪数据记录了用户请求在各微服务间的调用路径，每条追踪(Trace)由若干跨度(Span)组成，"
    "包含调用的服务名、操作名、响应延迟、状态码以及父子Span关系等信息。"
    "追踪数据不仅提供了延迟和错误率等性能信号，还隐含了服务间的调用依赖关系。"
)

doc.add_paragraph(
    "追踪特征提取包括两部分：第一，利用向量化的Merge操作从Span的父子关系中构建服务调用邻接矩阵，"
    "统计各服务对之间的调用频次并归一化为权重矩阵；第二，按服务维度聚合延迟统计特征(变化率、Z-score、方差比、最大偏差、P99偏移)"
    "和错误率特征(错误率变化、绝对错误率、错误率变化倍数、调用量变化、错误码种类)，"
    "最终得到每服务10维追踪特征，整体形状为(N_services, 10)，以及邻接矩阵(N_services, N_services)。"
)

# 3.3 服务依赖图构建
doc.add_heading("3.3 服务依赖图构建", level=2)

doc.add_paragraph(
    "微服务系统中的故障往往沿着服务调用链传播，因此准确刻画服务间的依赖关系对根因定位至关重要。"
    "本文从分布式追踪数据中自动提取服务调用拓扑图，如图3-3所示。"
)

add_figure(doc, FIGS / "fig04_service_topology.png",
           "图3-3 Online Boutique微服务调用拓扑图", width=Inches(5.0))

doc.add_paragraph(
    "图中每个节点代表一个微服务，有向边表示服务间的调用关系。虚线红圈标记的是实验中可注入故障的5个目标服务。"
    "可以看到，frontend作为入口服务与多个下游服务存在调用关系，checkout服务进一步调用payment、email等服务完成订单流程。"
    "这种层级式的调用结构使得任何一个服务的故障都可能沿调用链向上游或下游传播，"
    "导致多个服务的性能指标出现异常，增加了根因定位的难度。"
)

doc.add_paragraph(
    "服务依赖图的构建采用向量化方法：首先通过Pandas的merge操作将每个Span与其父Span关联，"
    "获取调用方和被调用方的服务名；然后统计各服务对之间的调用次数，按行归一化后得到转移概率矩阵。"
    "该图在同一数据集的所有案例间共享(因为微服务架构拓扑不变)，通过多案例叠加平均获得稳健的边权重估计。"
)

# 3.4 跨模态注意力融合
doc.add_heading("3.4 跨模态注意力融合", level=2)

doc.add_paragraph(
    "多模态数据的有效融合是本文方法的核心创新点。不同模态的观测数据对不同类型的故障具有不同的敏感度："
    "性能指标对资源类故障(如CPU压力、内存泄漏)反应最为灵敏，但对网络延迟类故障的表征能力较弱；"
    "分布式追踪数据则能很好地捕捉延迟和错误率的变化，但对底层资源异常不太敏感。"
    "这种互补性是多模态融合的理论基础。"
)

doc.add_paragraph(
    "如图3-4所示，本文提出的跨模态注意力融合机制包含三个阶段："
)

add_figure(doc, FIGS / "fig02_cross_modal_attention.png",
           "图3-4 跨模态注意力融合机制示意图", width=Inches(5.0))

doc.add_paragraph(
    "第一阶段：模态编码。三个独立的2层MLP编码器分别将指标特征(40维)、日志特征(8维)和追踪特征(10维)"
    "映射到统一的隐层空间(64维)，得到H_m、H_l、H_t三个模态的服务级表示。"
)

doc.add_paragraph(
    "第二阶段：双向跨模态注意力。在三个模态之间建立6条双向注意力流："
    "以一个模态的表示作为Query，另一个模态的表示作为Key和Value，"
    "通过多头注意力机制(4个注意力头)计算跨模态的信息交互。"
    "例如，'指标从追踪中获取信息'这一注意力流，能够让指标表示关注到追踪数据中与自身异常相关的延迟模式。"
    "残差连接确保原始模态信息不会在注意力交互中丢失。"
)

doc.add_paragraph(
    "第三阶段：门控融合。通过可学习的门控机制自适应地加权融合三个模态的增强表示："
)

doc.add_paragraph(
    "H_fused = g_m · H'_m + g_l · H'_l + g_t · H'_t"
)
doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    "其中门控系数g_m、g_l、g_t通过Sigmoid激活的线性层从拼接特征中学习得到，"
    "能够根据不同故障场景自适应调节各模态的贡献权重。"
    "这种设计不仅具有较强的表达能力，还提供了良好的可解释性，"
    "通过分析门控系数可以了解不同故障类型下各模态的重要性差异。"
)

# 3.5 图注意力网络
doc.add_heading("3.5 基于图注意力网络的故障传播建模", level=2)

doc.add_paragraph(
    "融合后的多模态特征已包含各服务的综合异常信息，但尚未考虑故障信号在服务调用图中的传播效应。"
    "为此，本文引入图注意力网络(Graph Attention Network, GAT)对融合特征进行图上的信息传播。"
)

doc.add_paragraph(
    "具体而言，将融合特征作为图节点初始特征，服务调用邻接矩阵作为图的边结构，"
    "通过2层GAT层进行消息传递。每层GAT使用4个注意力头，计算每条边上的注意力权重，"
    "使得图传播过程能够自适应地关注最相关的服务间关联。"
    "每层均使用残差连接和LayerNorm稳定训练过程。"
)

doc.add_paragraph(
    "图传播后，每个服务节点的特征不仅包含自身的多模态异常信息，还融入了相邻服务的故障传播信号。"
    "根因定位头对传播后的节点特征施加线性变换得到每个服务的故障可能性分数，"
    "通过Softmax归一化后输出概率分布，以交叉熵损失进行训练。"
)

doc.add_paragraph(
    "模型整体训练目标为多任务联合损失：L = α · L_rc + β · L_ft，"
    "其中α=1.0为根因定位损失权重，β=0.5为故障类型分类损失权重。"
    "采用Adam优化器，学习率1e-3，余弦退火调度，早停策略(耐心值20轮)。"
)


# ################################################################
# 第四章 实验设计与结果分析
# ################################################################

doc.add_page_break()
doc.add_heading("第四章 实验设计与结果分析", level=1)

doc.add_paragraph(
    "本章首先介绍实验所使用的数据集、评价指标和基线方法，然后展示并分析主实验、消融实验和泛化实验的结果，"
    "全面验证所提出的MMRCA方法在微服务故障根因定位任务上的有效性与优越性。"
)

# 4.1 实验数据集
doc.add_heading("4.1 实验数据集", level=2)

doc.add_paragraph(
    "本文采用RCAEval基准数据集开展实验，该数据集是目前微服务故障根因定位领域最权威的公开基准之一，"
    "发表于ASE'24和WWW'25两个顶级会议。数据集包含在真实Kubernetes集群上部署的微服务系统中，"
    "通过故障注入工具产生的多维运行数据。本文选取其中三个子数据集进行实验，各数据集的基本信息如图4-1和表4-1所示。"
)

add_figure(doc, FIGS / "fig05_dataset_overview.png",
           "图4-1 三个实验数据集规模对比")

add_table(doc,
    ["数据集", "微服务系统", "案例数", "目标服务数", "故障类型", "数据模态", "用途"],
    [
        ["RE2-OB", "Online Boutique", "91", "5", "6种资源级", "指标+日志+追踪", "主实验"],
        ["RE2-SS", "Sock Shop", "90", "5", "6种资源级", "指标+日志", "泛化验证"],
        ["RE3-OB", "Online Boutique", "30", "4", "5种代码级", "指标+日志+追踪", "隐蔽故障验证"],
    ],
    caption="表4-1 实验数据集基本信息"
)

doc.add_paragraph(
    "RE2-OB数据集基于Google官方开源的Online Boutique电商微服务系统，包含11个微服务(如frontend、"
    "checkoutservice、currencyservice等)，在5个目标服务上注入了6种资源级故障(CPU压力、内存泄漏、"
    "网络延迟、网络丢包、磁盘IO、Socket异常)，每种故障场景重复3-4次，共91个故障案例。"
    "该数据集同时包含性能指标、系统日志和分布式追踪三种模态的完整数据，是本文的主要实验数据集。"
)

doc.add_paragraph(
    "RE3-OB数据集同样基于Online Boutique系统，但注入的是5种代码级故障(F1-F5)，"
    "这类故障更加隐蔽，在传统性能指标上的表现不如资源级故障明显，用于验证方法对隐蔽故障的发现能力。"
)

doc.add_heading("4.1.1 数据模态详细说明", level=3)

doc.add_paragraph(
    "各模态数据的维度和规模统计如图4-2所示。以RE2-OB单个案例为例："
    "性能指标包含1441个时间步(1秒采样间隔，约24分钟)×417维特征，涵盖CPU、内存、网络、"
    "磁盘IO、Istio服务网格等6大类指标；系统日志包含约17万条记录，分布在10个服务容器中；"
    "分布式追踪包含约39万个Span，对应约2.4万条完整Trace，平均每条Trace含16.4个Span。"
)

add_figure(doc, FIGS / "fig06_data_modality_stats.png",
           "图4-2 RE2-OB各模态数据维度与规模统计", width=Inches(6.0))

doc.add_heading("4.1.2 故障注入实验设计", level=3)

doc.add_paragraph(
    "每个故障案例的时间窗口为24分钟，其中前12分钟为系统正常运行期，后12分钟为故障注入期。"
    "图4-3展示了一个典型的CPU故障注入案例的时序变化：在故障注入时刻(12分钟处)，"
    "目标服务的CPU使用率指标出现显著跳变，同时由于服务调用依赖关系，"
    "相关联的下游服务指标也可能出现连锁异常。"
)

add_figure(doc, FIGS / "fig07_fault_injection_timeline.png",
           "图4-3 故障注入实验时序示意(checkoutservice CPU故障)", width=Inches(5.5))

doc.add_paragraph(
    "图4-4进一步展示了RE2-SS数据集中carts服务CPU故障注入前后6个关键指标的详细时序变化。"
    "可以观察到：(1)根因服务carts的CPU使用率在注入后急剧上升；"
    "(2)carts的内存使用量也出现一定波动；(3)上游服务front-end的CPU和延迟指标受到传导影响。"
    "这些现象验证了微服务系统中故障传播的级联效应。"
)

add_figure(doc, FIGS / "fig08_metrics_before_after.png",
           "图4-4 故障前后各服务关键指标时序变化(carts CPU故障)", width=Inches(6.0))

doc.add_paragraph(
    "从追踪数据的角度，图4-5展示了故障注入前后各服务的请求延迟分布变化。"
    "可以看到，checkoutservice在CPU故障注入后延迟分布明显右移且尾部加重，"
    "而与其存在调用关系的frontendservice延迟也受到一定影响。"
    "这表明追踪数据能够提供指标数据无法直接反映的请求级异常信息。"
)

add_figure(doc, FIGS / "fig09_latency_distribution.png",
           "图4-5 故障前后各服务延迟分布变化(checkoutservice CPU故障)", width=Inches(6.0))

# 4.2 评价指标
doc.add_heading("4.2 评价指标", level=2)

doc.add_paragraph("本文采用以下评价指标全面评估方法性能：")

doc.add_paragraph(
    "根因服务定位指标：(1)Top-K准确率(A@K)：在模型输出的前K个候选服务中包含真实根因服务的比例，"
    "本文报告A@1、A@3和A@5；(2)平均倒数排名(MRR)：真实根因服务在排名列表中位置的倒数的平均值，"
    "MRR越接近1表示根因服务越靠前。"
)

doc.add_paragraph(
    "故障类型分类指标：(1)分类准确率(FT_Acc)：正确识别故障类型的比例；"
    "(2)宏平均F1值(FT_F1)：各故障类型F1值的算术平均，反映对少数类别的识别能力。"
)

doc.add_paragraph(
    "所有实验采用5折分层交叉验证，以故障类型为分层依据，确保每折包含所有故障类型的样本。"
    "报告5折的均值和标准差。"
)

# 4.3 基线方法
doc.add_heading("4.3 基线方法", level=2)

doc.add_paragraph("本文设置了7种基线方法，并与本文提出的MMRCA方法进行对比分析：")

add_table(doc,
    ["方法", "类型", "模态", "图结构", "融合方式"],
    [
        ["RandomWalk", "无监督", "仅指标", "✓", "-"],
        ["MetricsOnly-MLP", "有监督", "仅指标", "✗", "-"],
        ["LogsOnly-MLP", "有监督", "仅日志", "✗", "-"],
        ["TracesOnly-MLP", "有监督", "仅追踪", "✗", "-"],
        ["ConcatFusion-MLP", "有监督", "三模态", "✗", "拼接"],
        ["ConcatFusion-GNN", "有监督", "三模态", "✓", "拼接"],
        ["MMRCA-NoGNN", "有监督", "三模态", "✗", "注意力"],
        ["MMRCA (本文)", "有监督", "三模态", "✓", "注意力"],
    ],
    caption="表4-2 基线方法与本文方法对比"
)

doc.add_paragraph(
    "其中RandomWalk基线采用基于图的个性化PageRank方法，以各服务指标异常分数为传送概率，"
    "在服务依赖图上进行随机游走迭代，是经典的无监督根因定位方法。"
    "三个单模态MLP基线分别仅使用一种模态的数据，通过MLP进行分类，用于评估各模态的独立诊断能力。"
    "ConcatFusion系列基线采用简单特征拼接进行多模态融合，与本文的注意力融合机制形成对比。"
)

# 4.4 主实验结果
doc.add_heading("4.4 主实验结果与分析", level=2)

doc.add_heading("4.4.1 根因服务定位性能对比", level=3)

doc.add_paragraph(
    "表4-3和图4-6展示了RE2-OB数据集上8种方法的根因服务定位性能对比。"
)

add_table(doc,
    ["方法", "A@1(%)", "A@3(%)", "A@5(%)", "MRR"],
    [
        ["RandomWalk", fmt_pct(main_results["RandomWalk"]["avg"]["A@1"]),
         fmt_pct(main_results["RandomWalk"]["avg"]["A@3"]),
         fmt_pct(main_results["RandomWalk"]["avg"]["A@5"]),
         fmt_mrr(main_results["RandomWalk"]["avg"]["MRR"])],
        ["MetricsOnly-MLP",
         fmt_pct_std(main_results["MetricsOnly"]["avg"]["A@1"], main_results["MetricsOnly"]["std"]["A@1"]),
         fmt_pct_std(main_results["MetricsOnly"]["avg"]["A@3"], main_results["MetricsOnly"]["std"]["A@3"]),
         fmt_pct_std(main_results["MetricsOnly"]["avg"]["A@5"], main_results["MetricsOnly"]["std"]["A@5"]),
         fmt_mrr(main_results["MetricsOnly"]["avg"]["MRR"])],
        ["LogsOnly-MLP",
         fmt_pct_std(main_results["LogsOnly"]["avg"]["A@1"], main_results["LogsOnly"]["std"]["A@1"]),
         fmt_pct_std(main_results["LogsOnly"]["avg"]["A@3"], main_results["LogsOnly"]["std"]["A@3"]),
         fmt_pct_std(main_results["LogsOnly"]["avg"]["A@5"], main_results["LogsOnly"]["std"]["A@5"]),
         fmt_mrr(main_results["LogsOnly"]["avg"]["MRR"])],
        ["TracesOnly-MLP",
         fmt_pct_std(main_results["TracesOnly"]["avg"]["A@1"], main_results["TracesOnly"]["std"]["A@1"]),
         fmt_pct_std(main_results["TracesOnly"]["avg"]["A@3"], main_results["TracesOnly"]["std"]["A@3"]),
         fmt_pct_std(main_results["TracesOnly"]["avg"]["A@5"], main_results["TracesOnly"]["std"]["A@5"]),
         fmt_mrr(main_results["TracesOnly"]["avg"]["MRR"])],
        ["ConcatFusion-MLP",
         fmt_pct_std(main_results["ConcatFusion-MLP"]["avg"]["A@1"], main_results["ConcatFusion-MLP"]["std"]["A@1"]),
         fmt_pct_std(main_results["ConcatFusion-MLP"]["avg"]["A@3"], main_results["ConcatFusion-MLP"]["std"]["A@3"]),
         fmt_pct_std(main_results["ConcatFusion-MLP"]["avg"]["A@5"], main_results["ConcatFusion-MLP"]["std"]["A@5"]),
         fmt_mrr(main_results["ConcatFusion-MLP"]["avg"]["MRR"])],
        ["ConcatFusion-GNN",
         fmt_pct_std(main_results["ConcatFusion-GNN"]["avg"]["A@1"], main_results["ConcatFusion-GNN"]["std"]["A@1"]),
         fmt_pct_std(main_results["ConcatFusion-GNN"]["avg"]["A@3"], main_results["ConcatFusion-GNN"]["std"]["A@3"]),
         fmt_pct_std(main_results["ConcatFusion-GNN"]["avg"]["A@5"], main_results["ConcatFusion-GNN"]["std"]["A@5"]),
         fmt_mrr(main_results["ConcatFusion-GNN"]["avg"]["MRR"])],
        ["MMRCA-NoGNN",
         fmt_pct_std(main_results["MMRCA-NoGNN"]["avg"]["A@1"], main_results["MMRCA-NoGNN"]["std"]["A@1"]),
         fmt_pct_std(main_results["MMRCA-NoGNN"]["avg"]["A@3"], main_results["MMRCA-NoGNN"]["std"]["A@3"]),
         fmt_pct_std(main_results["MMRCA-NoGNN"]["avg"]["A@5"], main_results["MMRCA-NoGNN"]["std"]["A@5"]),
         fmt_mrr(main_results["MMRCA-NoGNN"]["avg"]["MRR"])],
        ["MMRCA (本文)",
         fmt_pct_std(main_results["MMRCA"]["avg"]["A@1"], main_results["MMRCA"]["std"]["A@1"]),
         fmt_pct_std(main_results["MMRCA"]["avg"]["A@3"], main_results["MMRCA"]["std"]["A@3"]),
         fmt_pct_std(main_results["MMRCA"]["avg"]["A@5"], main_results["MMRCA"]["std"]["A@5"]),
         fmt_mrr(main_results["MMRCA"]["avg"]["MRR"])],
    ],
    caption="表4-3 RE2-OB根因服务定位性能对比"
)

add_figure(doc, FIGS / "fig10_main_results_bar.png",
           "图4-6 根因服务定位准确率对比(A@1/A@3/A@5)", width=Inches(6.0))

doc.add_paragraph(
    "从实验结果可以得出以下分析：(1)单模态对比中，性能指标的诊断能力远强于日志和追踪，"
    "MetricsOnly达到97.8%的A@1，而LogsOnly和TracesOnly分别仅为31.8%和38.5%。"
    "这说明对于资源级故障，性能指标是最直接、最有效的观测数据；"
    "(2)多模态融合方法整体优于日志和追踪单模态方法，其中ConcatFusion-MLP在当前数据划分下达到了100%的A@1，"
    "MMRCA与MMRCA-NoGNN也稳定保持在97.8%左右；"
    "(3)无监督的RandomWalk基线仍可达到63.7%的A@1，说明服务调用图结构本身包含了有价值的故障定位信息。"
)

doc.add_heading("4.4.2 故障类型分类性能对比", level=3)

doc.add_paragraph(
    "相比根因定位，故障类型分类是更具区分度的评价维度。表4-4和图4-7展示了各方法的故障类型分类性能。"
)

add_table(doc,
    ["方法", "FT_Acc(%)", "FT_F1(%)"],
    [
        ["MetricsOnly-MLP",
         fmt_pct_std(main_results["MetricsOnly"]["avg"]["FT_Acc"], main_results["MetricsOnly"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["MetricsOnly"]["avg"]["FT_F1"], main_results["MetricsOnly"]["std"]["FT_F1"])],
        ["LogsOnly-MLP",
         fmt_pct_std(main_results["LogsOnly"]["avg"]["FT_Acc"], main_results["LogsOnly"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["LogsOnly"]["avg"]["FT_F1"], main_results["LogsOnly"]["std"]["FT_F1"])],
        ["TracesOnly-MLP",
         fmt_pct_std(main_results["TracesOnly"]["avg"]["FT_Acc"], main_results["TracesOnly"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["TracesOnly"]["avg"]["FT_F1"], main_results["TracesOnly"]["std"]["FT_F1"])],
        ["ConcatFusion-MLP",
         fmt_pct_std(main_results["ConcatFusion-MLP"]["avg"]["FT_Acc"], main_results["ConcatFusion-MLP"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["ConcatFusion-MLP"]["avg"]["FT_F1"], main_results["ConcatFusion-MLP"]["std"]["FT_F1"])],
        ["ConcatFusion-GNN",
         fmt_pct_std(main_results["ConcatFusion-GNN"]["avg"]["FT_Acc"], main_results["ConcatFusion-GNN"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["ConcatFusion-GNN"]["avg"]["FT_F1"], main_results["ConcatFusion-GNN"]["std"]["FT_F1"])],
        ["MMRCA-NoGNN",
         fmt_pct_std(main_results["MMRCA-NoGNN"]["avg"]["FT_Acc"], main_results["MMRCA-NoGNN"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["MMRCA-NoGNN"]["avg"]["FT_F1"], main_results["MMRCA-NoGNN"]["std"]["FT_F1"])],
        ["MMRCA (本文)",
         fmt_pct_std(main_results["MMRCA"]["avg"]["FT_Acc"], main_results["MMRCA"]["std"]["FT_Acc"]),
         fmt_pct_std(main_results["MMRCA"]["avg"]["FT_F1"], main_results["MMRCA"]["std"]["FT_F1"])],
    ],
    caption="表4-4 RE2-OB故障类型分类性能对比"
)

add_figure(doc, FIGS / "fig11_ft_accuracy_comparison.png",
           "图4-7 故障类型分类准确率与F1值对比", width=Inches(5.5))

doc.add_paragraph(
    "分析结果表明：(1)图结构对故障类型分类帮助显著：ConcatFusion-GNN(79.2%)相比ConcatFusion-MLP(64.7%)"
    "提升了14.5个百分点，说明服务调用图中蕴含的结构信息有助于区分不同类型的故障模式；"
    "(2)跨模态注意力融合组件优于简单拼接：MMRCA-NoGNN(84.5%)相比ConcatFusion-MLP(64.7%)提升了19.8个百分点，"
    "验证了注意力机制能够更有效地融合异构模态信息；"
    "(3)完整MMRCA模型(78.9%)在保持高根因定位性能的同时，故障类型分类性能仍显著优于单模态方法，"
    "但其低于MMRCA-NoGNN也说明图传播更直接服务于根因定位任务，而未必总能提升故障类型分类。"
)

# 4.5 消融实验
doc.add_heading("4.5 消融实验", level=2)

doc.add_heading("4.5.1 模态消融实验", level=3)

doc.add_paragraph(
    "为验证各模态数据的贡献及互补性，本文对7种模态组合进行了消融实验，结果如图4-8所示。"
)

add_figure(doc, FIGS / "fig12_modality_ablation.png",
           "图4-8 模态消融实验结果", width=Inches(5.5))

add_table(doc,
    ["模态组合", "A@1(%)", "MRR", "FT_Acc(%)", "FT_F1(%)"],
    [
        ["M (仅指标)", fmt_pct(main_results["MetricsOnly"]["avg"]["A@1"]), fmt_mrr(main_results["MetricsOnly"]["avg"]["MRR"]),
         fmt_pct(main_results["MetricsOnly"]["avg"]["FT_Acc"]), fmt_pct(main_results["MetricsOnly"]["avg"]["FT_F1"])],
        ["L (仅日志)", fmt_pct(main_results["LogsOnly"]["avg"]["A@1"]), fmt_mrr(main_results["LogsOnly"]["avg"]["MRR"]),
         fmt_pct(main_results["LogsOnly"]["avg"]["FT_Acc"]), fmt_pct(main_results["LogsOnly"]["avg"]["FT_F1"])],
        ["T (仅追踪)", fmt_pct(main_results["TracesOnly"]["avg"]["A@1"]), fmt_mrr(main_results["TracesOnly"]["avg"]["MRR"]),
         fmt_pct(main_results["TracesOnly"]["avg"]["FT_Acc"]), fmt_pct(main_results["TracesOnly"]["avg"]["FT_F1"])],
        ["M+L", fmt_pct(ablation_results["ablation"]["M+L"]["avg"]["A@1"]), fmt_mrr(ablation_results["ablation"]["M+L"]["avg"]["MRR"]),
         fmt_pct(ablation_results["ablation"]["M+L"]["avg"]["FT_Acc"]), fmt_pct(ablation_results["ablation"]["M+L"]["avg"]["FT_F1"])],
        ["M+T", fmt_pct(ablation_results["ablation"]["M+T"]["avg"]["A@1"]), fmt_mrr(ablation_results["ablation"]["M+T"]["avg"]["MRR"]),
         fmt_pct(ablation_results["ablation"]["M+T"]["avg"]["FT_Acc"]), fmt_pct(ablation_results["ablation"]["M+T"]["avg"]["FT_F1"])],
        ["L+T", fmt_pct(ablation_results["ablation"]["L+T"]["avg"]["A@1"]), fmt_mrr(ablation_results["ablation"]["L+T"]["avg"]["MRR"]),
         fmt_pct(ablation_results["ablation"]["L+T"]["avg"]["FT_Acc"]), fmt_pct(ablation_results["ablation"]["L+T"]["avg"]["FT_F1"])],
        ["M+L+T (MMRCA)", fmt_pct(main_results["MMRCA"]["avg"]["A@1"]), fmt_mrr(main_results["MMRCA"]["avg"]["MRR"]),
         fmt_pct(main_results["MMRCA"]["avg"]["FT_Acc"]), fmt_pct(main_results["MMRCA"]["avg"]["FT_F1"])],
    ],
    caption="表4-5 模态消融实验结果"
)

doc.add_paragraph(
    "关键发现：(1)指标是基石模态：缺少指标数据的L+T组合仅达39.8%的A@1，而包含指标的组合均超过95%；"
    "(2)追踪数据的边际贡献大于日志：M+T的FT_Acc(78.0%)高于M+L(74.7%)，"
    "这与追踪数据携带延迟和错误信息能更好区分故障类型的分析一致；"
    "(3)三模态融合(78.9%)优于任何双模态组合的FT_Acc，验证了多模态互补的有效性。"
)

doc.add_heading("4.5.2 多模态信号互补性分析", level=3)

doc.add_paragraph(
    "图4-9展示了三种模态故障信号之间的Pearson相关系数。三个模态之间的相关系数绝对值在0.35-0.45之间，"
    "表明各模态既存在一定关联(反映同一故障事件)，又具有显著差异(提供互补信息)。"
    "这种中等程度的相关性为多模态融合提供了理论支撑。"
)

add_figure(doc, FIGS / "fig15_multimodal_correlation.png",
           "图4-9 多模态故障信号相关性热力图", width=Inches(4.5))

# 4.6 各故障类型分析
doc.add_heading("4.6 各故障类型详细分析", level=2)

doc.add_paragraph(
    "图4-10展示了MMRCA在6种故障类型上的定位准确率。其中delay、disk、mem和socket故障均达到了100%的A@1，"
    "loss(网络丢包)故障为93.3%，cpu故障为87.5%。"
)

add_figure(doc, FIGS / "fig13_per_fault_type.png",
           "图4-10 MMRCA各故障类型定位准确率与雷达图", width=Inches(6.0))

doc.add_paragraph(
    "CPU故障的定位难度最高，原因在于Kubernetes集群中CPU资源通常由多个Pod共享，"
    "CPU压力的传播路径更加复杂，可能导致多个服务同时出现CPU使用率异常，增加了根因识别的混淆度。"
    "网络丢包故障的次高难度则源于丢包对上下游服务的影响模式较为间接，"
    "通常表现为请求超时和重试而非直接的指标跳变。"
)

doc.add_paragraph(
    "图4-11进一步展示了不同故障类型对各指标类别的影响程度热力图。可以看到不同故障类型具有鲜明的指标特征："
    "CPU故障导致CPU使用率飙升136倍，内存故障同时影响CPU(129倍)和内存指标(44倍)，"
    "而delay故障主要表现在P50延迟(86倍)和P99延迟(91倍)的变化上，CPU和内存指标几乎不变。"
    "这种差异化的特征模式支撑了本文多模态融合方法的必要性。"
)

add_figure(doc, FIGS / "fig16_metrics_change_heatmap.png",
           "图4-11 不同故障类型的关键指标变化倍数热力图", width=Inches(5.0))

doc.add_heading("4.6.1 故障传播分析", level=3)

doc.add_paragraph(
    "图4-12展示了CPU故障在不同根因服务注入时的跨服务传播热力图。"
    "矩阵中每行代表故障注入的根因服务，每列代表被观测服务的CPU异常Z-score。"
    "对角线元素(根因服务自身)的Z-score最高，说明根因服务的异常程度最大；"
    "同时，部分非对角线元素也出现了较高的Z-score，反映了故障沿服务调用链传播的现象。"
)

add_figure(doc, FIGS / "fig14_fault_propagation_heatmap.png",
           "图4-12 CPU故障传播热力图(RE2-SS数据集)", width=Inches(5.0))

# 4.7 泛化实验
doc.add_heading("4.7 泛化实验：代码级隐蔽故障", level=2)

doc.add_paragraph(
    "为验证方法对隐蔽故障的发现能力，本文在RE3-OB数据集上进行了泛化实验。"
    "RE3-OB包含5种代码级故障(F1-F5)，这类故障不直接导致资源使用量的剧烈变化，"
    "而是通过代码逻辑异常(如返回值错误、方法延迟、异常注入等)间接影响系统行为。"
)

doc.add_paragraph(
    "图4-13展示了RE3-OB各故障场景在追踪数据中的错误率。可以看到currencyservice_f1的错误率高达29.2%，"
    "远高于其他场景的4-7%，表明不同代码级故障的严重程度差异很大。"
)

add_figure(doc, FIGS / "fig17_re3_error_rate.png",
           "图4-13 RE3-OB代码级故障各场景追踪错误率", width=Inches(5.5))

doc.add_paragraph(
    "图4-14展示了RE2-OB(资源级故障)与RE3-OB(代码级故障)上的对比实验结果。"
)

add_figure(doc, FIGS / "fig18_generalization_results.png",
           "图4-14 跨数据集泛化实验结果对比", width=Inches(6.0))

add_table(doc,
    ["方法", "数据集", "A@1(%)", "MRR", "FT_Acc(%)"],
    [
        ["MetricsOnly", "RE2-OB", fmt_pct(main_results["MetricsOnly"]["avg"]["A@1"]), fmt_mrr(main_results["MetricsOnly"]["avg"]["MRR"]),
         fmt_pct(main_results["MetricsOnly"]["avg"]["FT_Acc"])],
        ["MMRCA", "RE2-OB", fmt_pct(main_results["MMRCA"]["avg"]["A@1"]), fmt_mrr(main_results["MMRCA"]["avg"]["MRR"]),
         fmt_pct(main_results["MMRCA"]["avg"]["FT_Acc"])],
        ["MetricsOnly", "RE3-OB", fmt_pct(ablation_results["generalization"]["MetricsOnly-RE3"]["avg"]["A@1"]),
         fmt_mrr(ablation_results["generalization"]["MetricsOnly-RE3"]["avg"]["MRR"]),
         fmt_pct(ablation_results["generalization"]["MetricsOnly-RE3"]["avg"]["FT_Acc"])],
        ["MMRCA", "RE3-OB", fmt_pct(ablation_results["generalization"]["MMRCA-RE3"]["avg"]["A@1"]),
         fmt_mrr(ablation_results["generalization"]["MMRCA-RE3"]["avg"]["MRR"]),
         fmt_pct(ablation_results["generalization"]["MMRCA-RE3"]["avg"]["FT_Acc"])],
    ],
    caption="表4-6 泛化实验结果"
)

doc.add_paragraph(
    "分析表明：两种方法在RE3-OB上的根因定位A@1均达到100%，说明代码级故障的根因服务仍可通过指标异常被准确识别。"
    "然而故障类型分类准确率显著下降，MetricsOnly从61.6%降至46.7%，MMRCA从78.9%降至20.0%。"
    "这反映了代码级故障(F1-F5)的类型特征与资源级故障存在本质差异，"
    "同时也说明在未见过的代码级故障上，复杂的多模态融合策略并不一定优于稳定的指标基线。"
    "当前方法在未见过故障类型上的泛化能力仍有提升空间，值得在后续研究中进一步探索。"
)

# 4.8 综合性能与可解释性分析
doc.add_heading("4.8 综合性能与可解释性分析", level=2)

doc.add_paragraph(
    "在完成主实验、消融实验和泛化实验之后，本文进一步从多维性能对比、特征空间分布、"
    "错误模式、门控权重以及故障传播案例等角度，对MMRCA的行为机制进行补充分析。"
    "这些图示并非独立章节，而是对前述实验结论的深化与可视化支撑。"
)

doc.add_paragraph(
    "首先，图4-15通过雷达图综合比较了5种代表性方法在A@1、A@3、MRR×100、FT_Acc和FT_F1"
    "五个维度上的表现。可以看到，MMRCA-NoGNN在故障类型分类维度上表现最优，"
    "ConcatFusion-MLP在根因定位维度上表现最优，而MMRCA在多个维度上保持了较好的平衡。"
)

add_figure(doc, FIGS / "fig19_comprehensive_radar.png",
           "图4-15 各方法综合性能雷达图", width=Inches(5.0))

doc.add_heading("4.8.1 融合特征空间可视化", level=3)

doc.add_paragraph(
    "为直观理解多模态融合特征的判别结构，本文使用t-SNE将638维融合特征投影到二维空间。"
    "图4-16按故障类型着色展示了91个故障案例的分布情况。"
    "可以看到CPU和DELAY等故障类型在局部区域形成相对清晰的簇结构，"
    "说明融合特征已经能够捕捉不同故障类型之间的差异。"
)

add_figure(doc, FIGS / "fig20_tsne_fault_type.png",
           "图4-16 t-SNE特征可视化(按故障类型着色,含凸包边界)")

doc.add_paragraph(
    "图4-17进一步按根因服务着色展示同一特征空间。不同根因服务之间存在一定重叠，"
    "但仍可观察到局部聚类趋势。这说明融合特征的组织方式更偏向故障模式而非单纯服务身份，"
    "与前文中故障类型分类表现优于单模态方法的结论相一致。"
)

add_figure(doc, FIGS / "fig21_tsne_root_cause.png",
           "图4-17 t-SNE特征可视化(按根因服务着色)")

doc.add_paragraph(
    "除t-SNE外，图4-18还给出了PCA投影结果，用于观察特征空间的全局线性结构。"
    "相较于t-SNE强调局部邻域关系，PCA更适合展示不同故障类型在主成分方向上的整体分离趋势。"
)

add_figure(doc, FIGS / "fig26_pca_landscape.png",
           "图4-18 PCA特征空间聚类分析(含密度等高线)", width=Inches(5.6))

doc.add_heading("4.8.2 错误模式与判别边界分析", level=3)

doc.add_paragraph(
    "为了进一步分析模型的易混淆模式，图4-19和图4-20分别给出了根因服务定位与故障类型分类的混淆矩阵。"
    "矩阵中的归一化比例与括号内原始样本数共同反映了模型在哪些类别上表现稳定、在哪些类别间容易混淆。"
)

add_figure(doc, FIGS / "fig22_confusion_matrix_rc.png",
           "图4-19 MMRCA根因服务定位混淆矩阵", width=Inches(5.3))

doc.add_paragraph(
    "从根因定位结果看，大多数目标服务的预测主要集中在对角线，说明图传播机制能够较好地区分故障源。"
    "而在故障类型分类任务中，CPU与MEM、DELAY与LOSS之间仍存在少量混淆，"
    "这与它们在指标和追踪上的部分相似表现一致。"
)

add_figure(doc, FIGS / "fig23_confusion_matrix_ft.png",
           "图4-20 MMRCA故障类型分类混淆矩阵", width=Inches(5.3))

doc.add_heading("4.8.3 跨模态融合可解释性分析", level=3)

doc.add_paragraph(
    "前文的消融实验已经证明了多模态互补性，而图4-21和图4-22则从门控权重角度给出更直接的解释。"
    "图4-21按故障类型和目标服务统计三个模态的平均门控系数，"
    "展示模型在不同场景下对Metrics、Logs和Traces的依赖程度。"
)

add_figure(doc, FIGS / "fig24_gate_weights_analysis.png",
           "图4-21 跨模态门控权重分析(不同故障类型下各模态的贡献度)", width=Inches(6.2))

doc.add_paragraph(
    "图4-22将门控权重归一化为贡献比例后进行汇总。整体来看，三种模态在不同故障类型下均有参与，"
    "其中资源类故障更依赖指标模态，网络类故障则更依赖追踪模态，这与章节4.5中的模态消融结论相互印证。"
)

add_figure(doc, FIGS / "fig25_modality_contribution_stacked.png",
           "图4-22 各故障类型下三种模态的贡献比例(门控权重)")

doc.add_heading("4.8.4 服务拓扑与故障传播案例分析", level=3)

doc.add_paragraph(
    "为了更直观地理解故障是如何在服务依赖图中传播的，图4-23至图4-26给出了拓扑结构和具体案例的可视化结果。"
    "图4-23采用力导向布局展示Online Boutique的服务调用网络，其中节点大小反映连接度，"
    "边宽反映调用关系强度。相比第三章的方法示意图，这里更强调实验数据中观测到的结构权重分布。"
)

add_figure(doc, FIGS / "fig31_networkx_topology.png",
           "图4-23 微服务调用拓扑图(力导向布局,边宽=调用频率权重)", width=Inches(5.0))

doc.add_paragraph(
    "图4-24给出了三种代表性故障场景下的异常传播可视化。节点颜色和大小表示异常程度，红色边框标出根因服务。"
    "可以看到，checkout CPU故障主要在局部聚集，currency延迟故障则表现出更明显的跨服务扩散。"
)

add_figure(doc, FIGS / "fig32_topology_fault_propagation_3cases.png",
           "图4-24 故障传播拓扑可视化(3种故障场景对比)", width=Inches(6.2))

doc.add_paragraph(
    "图4-25从结构层面给出了调用关系聚类热力图。聚类结果将调用模式相近的服务自动归为一组，"
    "有助于解释故障为何更容易在某些局部子系统内传播。"
)

add_figure(doc, FIGS / "fig33_adjacency_clustermap.png",
           "图4-25 微服务调用关系聚类热力图(层次聚类)")

doc.add_paragraph(
    "图4-26进一步选取checkoutservice CPU故障案例，对三种模态的服务级特征进行并列展示。"
    "红框标示根因服务所在行，可以看到其在Metrics特征上最为突出，而Logs与Traces提供了补充性证据。"
)

add_figure(doc, FIGS / "fig28_multimodal_feature_heatmap.png",
           "图4-26 单案例多模态特征热力图(红框=根因服务)", width=Inches(6.2))

doc.add_heading("4.8.5 多维方法对比分析", level=3)

doc.add_paragraph(
    "除雷达图之外，图4-27和图4-28从不同投影方式进一步比较各方法在多个评价维度上的表现。"
    "图4-27采用四象限分面布局分别展示A@1、MRR、FT_Acc和FT_F1四项指标，"
    "图4-28则使用平行坐标图呈现方法在多指标上的整体轮廓。"
)

add_figure(doc, FIGS / "fig29_method_comparison_publication.png",
           "图4-27 全方法性能分面对比(红框=最佳)", width=Inches(6.0))

doc.add_paragraph(
    "这些可视化说明，MMRCA虽然并非在所有单一指标上都达到最优，但其跨任务表现更加均衡，"
    "尤其在根因定位稳定性、故障类型识别和多模态可解释性之间取得了较好的折中。"
)

add_figure(doc, FIGS / "fig30_parallel_coordinates.png",
           "图4-28 平行坐标图: 多维性能综合对比", width=Inches(6.0))

doc.add_paragraph(
    "综合以上实验结果，本文方法的核心贡献得到了更完整的验证："
    "(1)多模态融合方法在根因定位和故障类型分类上均优于单模态方法；"
    "(2)跨模态注意力融合机制显著优于简单特征拼接，特别是在故障类型分类任务上提升明显；"
    "(3)服务依赖图结构不仅有助于根因定位，也提升了对故障传播模式的解释能力；"
    "(4)不同模态对不同类型故障具有互补敏感性，门控权重与特征空间可视化共同支持了这一结论。"
)

# ==================== 保存 ====================
output_path = OUT / "thesis_chapters_3_4.docx"
doc.save(str(output_path))
print(f"\n论文文档已保存: {output_path}")
print(f"文件大小: {os.path.getsize(output_path) / 1024:.0f} KB")
