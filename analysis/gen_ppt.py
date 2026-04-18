# Generate thesis defense PPT - Anthropic-inspired style (light background)
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os
from pathlib import Path

FIGS = Path("/home/siton02/md0/crf/wfw/figures")
OUT = "/home/siton02/md0/crf/wfw/thesis_defense.pptx"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# ==================== Anthropic-inspired color palette ====================
# Warm cream background, deep brown/terracotta accents, clean sans-serif feel
BG_CREAM = RGBColor(0xFA, 0xF7, 0xF2)       # warm cream
BG_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_DARK = RGBColor(0x1A, 0x1A, 0x2E)       # deep navy
TEXT_MID = RGBColor(0x4A, 0x4A, 0x5A)        # medium gray
ACCENT_TERRA = RGBColor(0xD4, 0x6B, 0x37)    # terracotta orange (Anthropic-like)
ACCENT_TEAL = RGBColor(0x2D, 0x9C, 0xDB)     # teal blue
ACCENT_GREEN = RGBColor(0x27, 0xAE, 0x60)    # green
ACCENT_PURPLE = RGBColor(0x8E, 0x44, 0xAD)   # purple
ACCENT_LIGHT = RGBColor(0xF0, 0xE6, 0xD8)    # light warm
BORDER_SUBTLE = RGBColor(0xE0, 0xD5, 0xC8)   # subtle border
HIGHLIGHT_BG = RGBColor(0xFD, 0xF2, 0xE9)    # highlight background


def set_slide_bg(slide, color=BG_CREAM):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_shape_rect(slide, left, top, width, height, fill_color, border_color=None, radius=None):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color:
        shape.line.fill.solid()
        shape.line.fill.fore_color.rgb = border_color
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 color=TEXT_DARK, bold=False, alignment=PP_ALIGN.LEFT,
                 font_name=None):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.alignment = alignment
    if font_name:
        p.font.name = font_name
    return txBox


def add_multi_text(slide, left, top, width, height, lines, font_size=16,
                   color=TEXT_DARK, line_spacing=1.5):
    """Add multiple lines with bullet-like formatting."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(font_size * 0.6)
        p.line_spacing = Pt(font_size * line_spacing)
    return txBox


def add_accent_bar(slide, top, color=ACCENT_TERRA):
    """Add a thin accent bar at the top."""
    add_shape_rect(slide, Inches(0), top, prs.slide_width, Pt(4), color)


def add_page_number(slide, num, total):
    add_text_box(slide, Inches(12.3), Inches(7.0), Inches(1), Inches(0.4),
                 f"{num}/{total}", font_size=10, color=TEXT_MID,
                 alignment=PP_ALIGN.RIGHT)


def add_image(slide, img_path, left, top, width=None, height=None):
    if os.path.exists(img_path):
        pic = slide.shapes.add_picture(str(img_path), left, top,
                                        width=width, height=height)
        return pic
    return None


def title_slide(title, subtitle):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    set_slide_bg(slide, BG_CREAM)

    # Top accent bar
    add_shape_rect(slide, Inches(0), Inches(0), prs.slide_width, Inches(0.08), ACCENT_TERRA)

    # Center content area
    add_shape_rect(slide, Inches(1.5), Inches(2.2), Inches(10.3), Inches(3.2),
                   BG_WHITE, BORDER_SUBTLE)

    add_text_box(slide, Inches(2), Inches(2.5), Inches(9.3), Inches(1.5),
                 title, font_size=36, color=TEXT_DARK, bold=True,
                 alignment=PP_ALIGN.CENTER)
    add_text_box(slide, Inches(2), Inches(4.0), Inches(9.3), Inches(1),
                 subtitle, font_size=18, color=TEXT_MID,
                 alignment=PP_ALIGN.CENTER)

    # Bottom decoration
    add_shape_rect(slide, Inches(5.5), Inches(4.8), Inches(2.3), Pt(3), ACCENT_TERRA)
    return slide


def section_slide(title, section_num):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_CREAM)
    add_shape_rect(slide, Inches(0), Inches(0), prs.slide_width, Inches(0.08), ACCENT_TERRA)

    # Large section number
    add_text_box(slide, Inches(1), Inches(1.5), Inches(3), Inches(3),
                 f"0{section_num}", font_size=96, color=ACCENT_LIGHT, bold=True)

    # Section title
    add_text_box(slide, Inches(1.2), Inches(3.0), Inches(11), Inches(2),
                 title, font_size=40, color=TEXT_DARK, bold=True)

    add_shape_rect(slide, Inches(1.2), Inches(4.5), Inches(3), Pt(4), ACCENT_TERRA)
    return slide


def content_slide(title, page_num, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_bg(slide, BG_CREAM)
    add_shape_rect(slide, Inches(0), Inches(0), prs.slide_width, Inches(0.06), ACCENT_TERRA)

    # Title
    add_text_box(slide, Inches(0.6), Inches(0.25), Inches(10), Inches(0.7),
                 title, font_size=26, color=TEXT_DARK, bold=True)
    add_shape_rect(slide, Inches(0.6), Inches(0.95), Inches(2.5), Pt(3), ACCENT_TERRA)

    add_page_number(slide, page_num, total)
    return slide


TOTAL_SLIDES = 22

# ============================================================
# Slide 1: Title
# ============================================================
s = title_slide(
    "智能驱动的微服务故障根因定位方法",
    "基于多模态数据融合与图注意力网络的MMRCA系统"
)
add_text_box(s, Inches(2), Inches(5.5), Inches(9.3), Inches(1),
             "答辩人: XXX    |    指导教师: XXX    |    2026年3月",
             font_size=16, color=TEXT_MID, alignment=PP_ALIGN.CENTER)

# ============================================================
# Slide 2: Outline
# ============================================================
s = content_slide("答辩提纲", 2, TOTAL_SLIDES)
items = [
    ("01", "研究背景与意义", ACCENT_TERRA),
    ("02", "相关工作与问题分析", ACCENT_TEAL),
    ("03", "MMRCA方法设计", ACCENT_PURPLE),
    ("04", "实验设计与数据集", ACCENT_GREEN),
    ("05", "实验结果与分析", ACCENT_TERRA),
    ("06", "总结与展望", TEXT_MID),
]
for i, (num, text, color) in enumerate(items):
    y = Inches(1.4) + Inches(i * 0.9)
    add_shape_rect(s, Inches(1.5), y, Inches(10), Inches(0.72), BG_WHITE, BORDER_SUBTLE)
    add_shape_rect(s, Inches(1.5), y, Inches(0.72), Inches(0.72), color)
    add_text_box(s, Inches(1.55), y + Pt(8), Inches(0.65), Inches(0.5),
                 num, font_size=20, color=BG_WHITE, bold=True, alignment=PP_ALIGN.CENTER)
    add_text_box(s, Inches(2.5), y + Pt(8), Inches(8), Inches(0.5),
                 text, font_size=20, color=TEXT_DARK)

# ============================================================
# Slide 3: Background - Section
# ============================================================
section_slide("研究背景与意义", 1)

# ============================================================
# Slide 4: Background content
# ============================================================
s = content_slide("研究背景", 4, TOTAL_SLIDES)
bullets = [
    "  微服务架构已成为云计算和大型分布式系统的主流架构模式",
    "  高度解耦与动态演化使得故障根因定位面临巨大挑战",
    "  传统单模态方法仅依赖性能指标，难以定位隐蔽故障",
    "  多源观测数据（指标+日志+追踪）蕴含互补的故障诊断信息",
]
add_multi_text(s, Inches(0.8), Inches(1.3), Inches(5.8), Inches(3), bullets,
               font_size=18, color=TEXT_DARK)

# Key problem box
add_shape_rect(s, Inches(0.8), Inches(4.8), Inches(5.8), Inches(1.8),
               HIGHLIGHT_BG, ACCENT_TERRA)
add_text_box(s, Inches(1.0), Inches(4.9), Inches(5.4), Inches(0.4),
             "核心问题", font_size=16, color=ACCENT_TERRA, bold=True)
add_text_box(s, Inches(1.0), Inches(5.3), Inches(5.4), Inches(1.2),
             "如何系统性融合多模态观测数据，结合服务依赖关系，\n实现精准的故障根因服务定位与故障类型识别？",
             font_size=15, color=TEXT_DARK)

add_image(s, FIGS / "fig04_service_topology.png",
          Inches(7.2), Inches(1.3), width=Inches(5.5))

# ============================================================
# Slide 5: Section - Method
# ============================================================
section_slide("MMRCA方法设计", 2)

# ============================================================
# Slide 6: Architecture
# ============================================================
s = content_slide("系统整体架构", 6, TOTAL_SLIDES)
add_image(s, FIGS / "fig01_system_architecture.png",
          Inches(0.5), Inches(1.2), width=Inches(12.3))

# ============================================================
# Slide 7: Feature Extraction
# ============================================================
s = content_slide("多模态特征提取", 7, TOTAL_SLIDES)
add_image(s, FIGS / "fig03_feature_extraction_pipeline.png",
          Inches(0.3), Inches(1.2), width=Inches(12.7))

# Key dimensions box
add_shape_rect(s, Inches(0.6), Inches(6.0), Inches(12), Inches(1.2),
               HIGHLIGHT_BG, ACCENT_TERRA)
dims = [
    ("Metrics", "11服务 x 8指标类型 x 5统计量 = 40D/服务", ACCENT_TERRA),
    ("Logs", "日志量变化/Z-score/熵变化/模板统计 = 8D/服务", ACCENT_GREEN),
    ("Traces", "延迟变化/错误率/P99偏移 = 10D/服务 + 邻接矩阵", ACCENT_TEAL),
]
for i, (name, desc, color) in enumerate(dims):
    x = Inches(0.8) + Inches(i * 4)
    add_text_box(s, x, Inches(6.1), Inches(1), Inches(0.3),
                 name, font_size=13, color=color, bold=True)
    add_text_box(s, x + Inches(1.1), Inches(6.1), Inches(2.8), Inches(0.9),
                 desc, font_size=11, color=TEXT_MID)

# ============================================================
# Slide 8: Cross-modal Attention
# ============================================================
s = content_slide("跨模态注意力融合 (核心创新)", 8, TOTAL_SLIDES)
add_image(s, FIGS / "fig02_cross_modal_attention.png",
          Inches(0.3), Inches(1.2), width=Inches(6.5))

bullets = [
    "  6条双向跨模态注意力流",
    "  Q/K/V机制实现模态间信息交互",
    "  门控融合自适应加权",
    "  H = gm*Hm + gl*Hl + gt*Ht",
    "",
    "  优势:",
    "  深层特征交互（非简单拼接）",
    "  可解释性（门控系数可分析）",
    "  自适应性（不同故障类型权重不同）",
]
add_multi_text(s, Inches(7.2), Inches(1.3), Inches(5.5), Inches(5.5),
               bullets, font_size=15, color=TEXT_DARK)

# ============================================================
# Slide 9: GNN
# ============================================================
s = content_slide("图注意力网络 - 故障传播建模", 9, TOTAL_SLIDES)
add_image(s, FIGS / "fig31_networkx_topology.png",
          Inches(0.3), Inches(1.2), width=Inches(6.0))

bullets = [
    "  2层GAT + 残差连接 + LayerNorm",
    "  4个注意力头学习边权重",
    "  建模故障在调用图中的传播路径",
    "",
    "  双头输出设计:",
    "  根因定位 = GNN传播后节点特征",
    "  类型分类 = 融合层特征(GNN前)",
    "",
    "  联合损失: L = Lrc + 0.5*Lft",
]
add_multi_text(s, Inches(6.8), Inches(1.3), Inches(6), Inches(5.5),
               bullets, font_size=15, color=TEXT_DARK)

# ============================================================
# Slide 10: Section - Experiment Design
# ============================================================
section_slide("实验设计与数据集", 3)

# ============================================================
# Slide 11: Dataset
# ============================================================
s = content_slide("实验数据集", 11, TOTAL_SLIDES)
add_image(s, FIGS / "fig05_dataset_overview.png",
          Inches(0.3), Inches(1.2), width=Inches(6.0))
add_image(s, FIGS / "fig06_data_modality_stats.png",
          Inches(6.5), Inches(1.2), width=Inches(6.5))

# Dataset summary at bottom
add_shape_rect(s, Inches(0.6), Inches(5.8), Inches(12), Inches(1.4),
               BG_WHITE, BORDER_SUBTLE)
info_lines = [
    "  RE2-OB: Online Boutique, 91案例, 5服务x6故障类型, 指标+日志+追踪 (主实验)",
    "  RE2-SS: Sock Shop, 90案例, 5服务x6故障类型, 指标+日志 (泛化验证)",
    "  RE3-OB: Online Boutique, 30案例, 4服务x5代码级故障, 指标+日志+追踪 (隐蔽故障)",
]
add_multi_text(s, Inches(0.8), Inches(5.9), Inches(11.5), Inches(1.2),
               info_lines, font_size=13, color=TEXT_DARK, line_spacing=1.3)

# ============================================================
# Slide 12: Fault injection
# ============================================================
s = content_slide("故障注入与数据采集", 12, TOTAL_SLIDES)
add_image(s, FIGS / "fig07_fault_injection_timeline.png",
          Inches(0.3), Inches(1.2), width=Inches(7.0))
add_image(s, FIGS / "fig09_latency_distribution.png",
          Inches(7.0), Inches(1.0), width=Inches(6.0))

add_text_box(s, Inches(7.2), Inches(5.8), Inches(5.5), Inches(0.5),
             "24分钟窗口: 12min正常期 + 12min故障期",
             font_size=14, color=ACCENT_TERRA, bold=True)

# ============================================================
# Slide 13: Section - Results
# ============================================================
section_slide("实验结果与分析", 4)

# ============================================================
# Slide 14: Main results
# ============================================================
s = content_slide("主实验: 根因定位性能对比", 14, TOTAL_SLIDES)
add_image(s, FIGS / "fig10_main_results_bar.png",
          Inches(0.2), Inches(1.2), width=Inches(8.0))

# Key findings
add_shape_rect(s, Inches(8.5), Inches(1.2), Inches(4.5), Inches(5.5),
               HIGHLIGHT_BG, ACCENT_TERRA)
add_text_box(s, Inches(8.7), Inches(1.3), Inches(4.1), Inches(0.4),
             "关键发现", font_size=18, color=ACCENT_TERRA, bold=True)
findings = [
    "  多模态 >> 单模态",
    "  MMRCA A@1=97.8%",
    "  LogsOnly仅31.8%",
    "",
    "  融合方法 >> 单模态",
    "  MetricsOnly=97.8%",
    "  多模态=97.8-100%",
    "",
    "  无监督也有效",
    "  RandomWalk=63.7%",
    "  图结构本身含信息",
]
add_multi_text(s, Inches(8.7), Inches(1.8), Inches(4.1), Inches(4.5),
               findings, font_size=13, color=TEXT_DARK, line_spacing=1.2)

# ============================================================
# Slide 15: Fault type classification
# ============================================================
s = content_slide("故障类型分类: 融合方法的真正优势", 15, TOTAL_SLIDES)
add_image(s, FIGS / "fig11_ft_accuracy_comparison.png",
          Inches(0.2), Inches(1.2), width=Inches(7.5))

add_shape_rect(s, Inches(8.0), Inches(1.2), Inches(5), Inches(5.5),
               HIGHLIGHT_BG, ACCENT_TERRA)
add_text_box(s, Inches(8.2), Inches(1.3), Inches(4.6), Inches(0.4),
             "核心结论", font_size=18, color=ACCENT_TERRA, bold=True)
conclusions = [
    "  注意力融合 > 简单拼接",
    "  MMRCA-NoGNN: 84.5%",
    "  ConcatMLP:   64.7%",
    "  提升 +19.8%",
    "",
    "  图结构贡献显著",
    "  ConcatGNN:   79.2%",
    "  ConcatMLP:   64.7%",
    "  提升 +14.5%",
]
add_multi_text(s, Inches(8.2), Inches(1.8), Inches(4.6), Inches(4.5),
               conclusions, font_size=14, color=TEXT_DARK, line_spacing=1.2)

# ============================================================
# Slide 16: Ablation - modality
# ============================================================
s = content_slide("消融实验: 模态互补性验证", 16, TOTAL_SLIDES)
add_image(s, FIGS / "fig12_modality_ablation.png",
          Inches(0.2), Inches(1.1), width=Inches(6.8))
add_image(s, FIGS / "fig15_multimodal_correlation.png",
          Inches(7.3), Inches(1.1), width=Inches(5.5))

add_shape_rect(s, Inches(0.6), Inches(5.8), Inches(12), Inches(1.4),
               HIGHLIGHT_BG, ACCENT_TERRA)
add_multi_text(s, Inches(0.8), Inches(5.9), Inches(11.5), Inches(1.2),
    ["  Metrics是基石模态(无指标时A@1仅39.8%) | Traces补充延迟/错误信息(M+T=78.0%>M=61.6%) | 三模态相关系数0.35-0.45: 互补非冗余"],
    font_size=14, color=TEXT_DARK)

# ============================================================
# Slide 17: t-SNE + Confusion Matrix
# ============================================================
s = content_slide("特征空间可视化与混淆矩阵分析", 17, TOTAL_SLIDES)
add_image(s, FIGS / "fig20_tsne_fault_type.png",
          Inches(0.2), Inches(1.1), width=Inches(4.3))
add_image(s, FIGS / "fig22_confusion_matrix_rc.png",
          Inches(4.6), Inches(1.1), width=Inches(4.2))
add_image(s, FIGS / "fig23_confusion_matrix_ft.png",
          Inches(9.0), Inches(1.1), width=Inches(4.0))

add_text_box(s, Inches(0.5), Inches(6.5), Inches(4), Inches(0.4),
             "t-SNE: 故障类型聚类清晰", font_size=12, color=ACCENT_TERRA, bold=True,
             alignment=PP_ALIGN.CENTER)
add_text_box(s, Inches(4.8), Inches(6.5), Inches(4), Inches(0.4),
             "根因定位混淆矩阵", font_size=12, color=ACCENT_TEAL, bold=True,
             alignment=PP_ALIGN.CENTER)
add_text_box(s, Inches(9.2), Inches(6.5), Inches(4), Inches(0.4),
             "故障类型混淆矩阵", font_size=12, color=ACCENT_PURPLE, bold=True,
             alignment=PP_ALIGN.CENTER)

# ============================================================
# Slide 18: Gate weights & Modality contribution
# ============================================================
s = content_slide("模态贡献分析: 门控权重可解释性", 18, TOTAL_SLIDES)
add_image(s, FIGS / "fig24_gate_weights_analysis.png",
          Inches(0.1), Inches(1.1), width=Inches(8.5))
add_image(s, FIGS / "fig25_modality_contribution_stacked.png",
          Inches(8.5), Inches(1.1), width=Inches(4.5))

# ============================================================
# Slide 19: Fault propagation topology
# ============================================================
s = content_slide("故障传播可视化: 拓扑图分析", 19, TOTAL_SLIDES)
add_image(s, FIGS / "fig32_topology_fault_propagation_3cases.png",
          Inches(0.2), Inches(1.1), width=Inches(12.8))

add_text_box(s, Inches(0.5), Inches(6.5), Inches(12), Inches(0.5),
             "节点大小/颜色 = 异常程度 | 红色边框 = 根因服务 | 不同故障类型展现不同传播模式",
             font_size=14, color=ACCENT_TERRA, bold=True, alignment=PP_ALIGN.CENTER)

# ============================================================
# Slide 20: Per-fault type + Radar
# ============================================================
s = content_slide("各故障类型分析与综合性能", 20, TOTAL_SLIDES)
add_image(s, FIGS / "fig13_per_fault_type.png",
          Inches(0.2), Inches(1.1), width=Inches(7.0))
add_image(s, FIGS / "fig30_parallel_coordinates.png",
          Inches(7.0), Inches(1.1), width=Inches(6.0))

# ============================================================
# Slide 21: Generalization
# ============================================================
s = content_slide("泛化实验: 代码级隐蔽故障", 21, TOTAL_SLIDES)
add_image(s, FIGS / "fig18_generalization_results.png",
          Inches(0.2), Inches(1.1), width=Inches(7.0))
add_image(s, FIGS / "fig17_re3_error_rate.png",
          Inches(7.0), Inches(1.1), width=Inches(6.0))

add_shape_rect(s, Inches(0.6), Inches(5.8), Inches(12), Inches(1.4),
               HIGHLIGHT_BG, ACCENT_TERRA)
add_multi_text(s, Inches(0.8), Inches(5.9), Inches(11.5), Inches(1.2),
    ["  RE3-OB根因定位100% | 代码级故障类型分类更具挑战(FT_Acc=20%) | currencyservice_f1错误率高达29.2%为最难场景"],
    font_size=14, color=TEXT_DARK)

# ============================================================
# Slide 22: Conclusion
# ============================================================
section_slide("总结与展望", 5)

# ============================================================
# Slide 23: Summary
# ============================================================
s = content_slide("研究总结", 23, TOTAL_SLIDES + 1)

# Three contribution boxes
contribs = [
    ("创新点一", "跨模态注意力融合", "提出基于双向注意力+门控融合的多模态数据融合方法,\nFT_Acc相比简单拼接提升19.8%", ACCENT_TERRA),
    ("创新点二", "图注意力传播建模", "利用GAT建模服务依赖图上的故障传播,\n引入图结构带来14.5%的分类提升", ACCENT_TEAL),
    ("创新点三", "双头诊断架构", "融合特征驱动类型分类+图传播驱动根因定位,\n实现97.8% A@1和84.5% FT_Acc", ACCENT_PURPLE),
]

for i, (tag, title, desc, color) in enumerate(contribs):
    x = Inches(0.6) + Inches(i * 4.1)
    add_shape_rect(s, x, Inches(1.3), Inches(3.8), Inches(3.5), BG_WHITE, color)
    add_shape_rect(s, x, Inches(1.3), Inches(3.8), Inches(0.55), color)
    add_text_box(s, x + Inches(0.1), Inches(1.35), Inches(3.6), Inches(0.45),
                 tag, font_size=15, color=BG_WHITE, bold=True, alignment=PP_ALIGN.CENTER)
    add_text_box(s, x + Inches(0.2), Inches(2.0), Inches(3.4), Inches(0.5),
                 title, font_size=18, color=color, bold=True)
    add_text_box(s, x + Inches(0.2), Inches(2.6), Inches(3.4), Inches(2),
                 desc, font_size=13, color=TEXT_MID)

# Future work
add_shape_rect(s, Inches(0.6), Inches(5.2), Inches(12), Inches(2),
               HIGHLIGHT_BG, BORDER_SUBTLE)
add_text_box(s, Inches(0.8), Inches(5.3), Inches(3), Inches(0.4),
             "未来展望", font_size=18, color=ACCENT_TERRA, bold=True)
future = [
    "  引入大语言模型(LLM)增强日志语义理解能力",
    "  探索在线增量学习以适应微服务架构动态演化",
    "  扩展至更多微服务系统和故障类型以提升泛化能力",
]
add_multi_text(s, Inches(0.8), Inches(5.8), Inches(11.5), Inches(1.2),
               future, font_size=14, color=TEXT_DARK, line_spacing=1.3)

# ============================================================
# Slide 24: Thank you
# ============================================================
s = prs.slides.add_slide(prs.slide_layouts[6])
set_slide_bg(s, BG_CREAM)
add_shape_rect(s, Inches(0), Inches(0), prs.slide_width, Inches(0.08), ACCENT_TERRA)

add_text_box(s, Inches(2), Inches(2.5), Inches(9.3), Inches(1.5),
             "谢谢各位老师!", font_size=48, color=TEXT_DARK, bold=True,
             alignment=PP_ALIGN.CENTER)
add_text_box(s, Inches(2), Inches(4.2), Inches(9.3), Inches(1),
             "恳请各位老师批评指正",
             font_size=24, color=TEXT_MID, alignment=PP_ALIGN.CENTER)
add_shape_rect(s, Inches(5.5), Inches(5.2), Inches(2.3), Pt(3), ACCENT_TERRA)

# ==================== Save ====================
prs.save(OUT)
print(f"PPT saved: {OUT}")
print(f"File size: {os.path.getsize(OUT) / 1024:.0f} KB")
print(f"Total slides: {len(prs.slides)}")
