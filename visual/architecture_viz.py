# -*- coding: utf-8 -*-
"""
Neural Network Architecture Diagram Generator
适合绘制类似 ACAWLR / ASPNN 的神经网络结构示意图
依赖:
    pip install matplotlib
输出:
    network_architecture.png
    network_architecture.svg
"""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
import matplotlib as mpl


# =========================
# 基础绘图工具
# =========================

def setup_canvas(figsize=(14, 7), dpi=150):
    plt.rcParams["font.sans-serif"] = [
        "SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def add_round_box(ax, x, y, w, h, text="", fc="#F7F9FC", ec="#4C78A8",
                  lw=1.4, radius=0.018, fontsize=8, color="black",
                  weight="normal", ha="center", va="center", zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={min(w, h)*radius*100}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder
    )
    ax.add_patch(box)
    if text:
        ax.text(x + w/2, y + h/2, text, ha=ha, va=va,
                fontsize=fontsize, color=color, weight=weight, zorder=zorder+1)
    return box


def add_rect(ax, x, y, w, h, text="", fc="#FFFFFF", ec="#333333",
             lw=1.2, fontsize=8, color="black", weight="normal",
             ha="center", va="center", zorder=2):
    rect = Rectangle((x, y), w, h, linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder)
    ax.add_patch(rect)
    if text:
        ax.text(x + w/2, y + h/2, text, ha=ha, va=va,
                fontsize=fontsize, color=color, weight=weight, zorder=zorder+1)
    return rect


def add_dashed_group(ax, x, y, w, h, title=None, title_color="#333333",
                     ec="#7A7A7A", lw=1.0, ls=(0, (4, 3)), fc="none",
                     title_size=9, title_weight="bold"):
    rect = Rectangle((x, y), w, h, linewidth=lw, linestyle=ls,
                     edgecolor=ec, facecolor=fc, zorder=1)
    ax.add_patch(rect)
    if title:
        ax.text(x + w/2, y + h - 1.3, title, ha="center", va="top",
                fontsize=title_size, color=title_color, weight=title_weight, zorder=3)
    return rect


def add_arrow(ax, x1, y1, x2, y2, color="#222222", lw=1.2, ms=10,
              connectionstyle="arc3", arrowstyle="-|>", zorder=4):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=arrowstyle,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        connectionstyle=connectionstyle,
        zorder=zorder
    )
    ax.add_patch(arr)
    return arr


def add_text(ax, x, y, text, fontsize=8, color="black",
             weight="normal", ha="center", va="center", rotation=0, zorder=5):
    ax.text(x, y, text, fontsize=fontsize, color=color, weight=weight,
            ha=ha, va=va, rotation=rotation, zorder=zorder)


# =========================
# 3D 立方体风格图形
# =========================

def draw_cube(ax, x, y, s=6, face="#7FB3D5", edge="#2F4B7C", highlight="#A9D6F5",
              shadow="#5E8FB2", zorder=2):
    """简单 3D 立方体效果（用于输入/输出体素）"""
    # front face
    front = Rectangle((x, y), s, s, facecolor=face, edgecolor=edge, linewidth=1.2, zorder=zorder)
    ax.add_patch(front)
    # top face
    top = Polygon([(x, y+s), (x+s*0.18, y+s*1.16), (x+s*1.18, y+s*1.16), (x+s, y+s)],
                  closed=True, facecolor=highlight, edgecolor=edge, linewidth=1.0, zorder=zorder+1)
    ax.add_patch(top)
    # side face
    side = Polygon([(x+s, y), (x+s*1.18, y+s*0.16), (x+s*1.18, y+s*1.16), (x+s, y+s)],
                   closed=True, facecolor=shadow, edgecolor=edge, linewidth=1.0, zorder=zorder+1)
    ax.add_patch(side)
    # grid lines
    for i in range(1, 3):
        ax.add_line(Line2D([x + s*i/3, x + s*i/3], [y, y+s], linewidth=0.6, color="white", alpha=0.45, zorder=zorder+2))
        ax.add_line(Line2D([x, x+s], [y + s*i/3, y + s*i/3], linewidth=0.6, color="white", alpha=0.45, zorder=zorder+2))
    return front


def draw_cube_stack(ax, x, y, s=5.5, label="", sublabel="", fc="#7FB3D5"):
    """立方体 + 标签"""
    draw_cube(ax, x, y, s=s, face=fc)
    if label:
        add_text(ax, x + s/2, y - 2.4, label, fontsize=11, weight="bold")
    if sublabel:
        add_text(ax, x + s/2, y - 4.1, sublabel, fontsize=9)


def draw_small_network(ax, cx, cy, r=5.0, node_color="#7FB3D5", edge_color="#6C757D"):
    """简单的点线网络图标"""
    pts = [
        (cx-r*0.9, cy-r*0.2),
        (cx-r*0.35, cy+r*0.65),
        (cx+r*0.25, cy+r*0.85),
        (cx+r*0.95, cy+r*0.35),
        (cx-r*0.15, cy-r*0.75),
        (cx+r*0.7, cy-r*0.65),
    ]
    edges = [(0,1), (1,2), (2,3), (1,4), (4,5), (2,5), (0,4), (3,5)]
    for i, j in edges:
        ax.add_line(Line2D([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]],
                           linewidth=1.2, color=edge_color, alpha=0.9, zorder=2))
    for (x, y) in pts:
        circ = Circle((x, y), radius=0.45, facecolor=node_color, edgecolor="#355C7D", linewidth=1.0, zorder=3)
        ax.add_patch(circ)


# =========================
# 模块绘制函数
# =========================

def draw_module(ax, x, y, w, h, title, subtitle=None, fc="#F8FBFF", ec="#4C78A8",
                title_color="#1F3C88", title_size=9, body_text=None, body_size=8):
    add_round_box(ax, x, y, w, h, fc=fc, ec=ec, lw=1.7, fontsize=title_size,
                  color=title_color, weight="bold")
    add_text(ax, x + w/2, y + h - 2.2, title, fontsize=title_size, color=title_color, weight="bold")
    if subtitle:
        add_text(ax, x + w/2, y + h - 4.8, subtitle, fontsize=9.5, color="#444444")
    if body_text:
        add_text(ax, x + w/2, y + h/2 - 1.5, body_text, fontsize=body_size, color="#222222")


def draw_encoder_stage(ax, x, y, w, h, stage_name, scale_text, block_text, downsample=True,
                       color="#E8F2FF", ec="#5B8DEF"):
    add_round_box(ax, x, y, w, h, fc="white", ec=ec, lw=1.0)
    add_text(ax, x + w/2, y + h - 1.8, stage_name, fontsize=7.5, color="#1F3C88", weight="bold")
    draw_cube(ax, x + 1.7, y + 2.8, s=3.9, face="#8EC5FC")
    add_text(ax, x + w/2, y + 0.9, scale_text, fontsize=7, color="#444444")
    if block_text:
        add_round_box(ax, x + 6.0, y + 3.1, w - 8.1, 4.8, text=block_text,
                      fc=color, ec="#8AA7D6", lw=0.8, fontsize=7)
    if downsample:
        add_round_box(ax, x + w/2 - 2.0, y - 3.3, 4.0, 3.0, text="下采样\nStride=2",
                      fc="#FFF1CC", ec="#D8A100", lw=0.8, fontsize=7)


# =========================
# 主图：ACAWLR / ASPNN 风格网络图
# =========================

def draw_network_diagram(output_prefix="network_architecture"):
    fig, ax = setup_canvas(figsize=(14, 7), dpi=150)

    # 标题
    add_text(ax, 50, 97.5, "ACAWLR / ASPNN 网络结构示意图", fontsize=15, weight="bold")
    add_text(ax, 50, 95, "各向异性卷积 + 结构张量构造量化 + 双向交叉注意力 + 空间权重回归",
             fontsize=8, color="#444444")

    # ========== 左侧输入 ==========
    add_dashed_group(ax, 1.0, 21.5, 11.5, 73.0, title="输入", ec="#A0A0A0", title_color="#333333")
    add_text(ax, 6.8, 89.0, "多源地质数据", fontsize=8.5, weight="bold")
    draw_cube_stack(ax, 2.0, 78.5, s=6.0, label="(B, C_in, D, H, W)", sublabel="3D地质体素输入")
    add_text(ax, 7.0, 67.5, "坐标信息 (x, y, z)", fontsize=7.5, weight="bold")
    draw_small_network(ax, 6.2, 59.0, r=4.2)
    add_text(ax, 6.2, 52.8, "(N, C_in + 3)", fontsize=7, color="#444444")
    add_text(ax, 6.8, 46.8, "结构张量先验 (J)", fontsize=7.5, weight="bold")
    draw_small_network(ax, 6.2, 38.5, r=4.2)
    add_text(ax, 6.2, 32.2, "(6, D, H, W)", fontsize=7, color="#444444")

    # ========== 编码器 ==========
    add_dashed_group(ax, 13.5, 61.5, 50.0, 33.0,
                     title="1. 地质特征编码器 (Geological Encoder 3D)",
                     ec="#78A6FF", title_color="#1F3C88")
    add_text(ax, 18.0, 88.5, "输入卷积", fontsize=7.5, weight="bold")
    add_round_box(ax, 15.5, 76.0, 5.5, 7.0, text="7x7x7\nConv3d\nBN, ReLU",
                  fc="#EAF2FF", ec="#7AA7E6", fontsize=7)
    add_arrow(ax, 21.0, 79.5, 24.2, 79.5)

    # stage blocks
    draw_encoder_stage(ax, 24.0, 72.4, 8.0, 13.5, "阶段 1\n(尺度 ×1)", "C1\n(D, H, W)", "Bottleneck\nAnisotropic3d\n× N1")
    add_arrow(ax, 32.0, 79.1, 35.0, 79.1)

    draw_encoder_stage(ax, 35.0, 72.4, 8.0, 13.5, "阶段 2\n(尺度 ×2)", "C2\n(D/2, H/2, W/2)", "Bottleneck\nAnisotropic3d\n× N2")
    add_arrow(ax, 43.0, 79.1, 46.0, 79.1)

    draw_encoder_stage(ax, 46.0, 72.4, 8.0, 13.5, "阶段 3\n(尺度 ×4)", "C3\n(D/4, H/4, W/4)", "Bottleneck\nAnisotropic3d\n× N3")
    add_arrow(ax, 54.0, 79.1, 57.0, 79.1)

    draw_encoder_stage(ax, 57.0, 72.4, 6.0, 13.5, "阶段 4\n(尺度 ×8)", "C4\n(D/8, H/8, W/8)", "Bottleneck\nAnisotropic3d\n× N4", downsample=False)

    # ========== 各向异性估计 ==========
    add_dashed_group(ax, 64.5, 61.5, 12.0, 33.0,
                     title="2. 结构张量构造量化\n(Anisotropy Estimator)",
                     ec="#FFB25B", title_color="#D46A00")
    draw_cube(ax, 66.1, 79.0, s=4.4, face="#F4F4F4", edge="#888888", highlight="#FFFFFF", shadow="#D9D9D9")
    add_text(ax, 70.5, 74.0, "加权结构张量 (6通道)", fontsize=9, weight="bold")
    add_arrow(ax, 70.0, 78.0, 70.5, 81.6, color="#E57A1F", lw=1.2, ms=12)
    add_round_box(ax, 66.8, 64.0, 10.7, 7.5, text="量化特征\nλ1, λ2, λ3, P, G, L\n方向主向量 (v1, v2, v3)",
                  fc="#FFF2DB", ec="#F0A348", fontsize=9.4)

    # ========== 注意力融合 ==========
    add_dashed_group(ax, 77.5, 61.5, 20.5, 33.0,
                     title="3. 地质注意力融合 (Geological Attention Fusion)",
                     ec="#96C37D", title_color="#2F6B2F")
    add_round_box(ax, 80.0, 78.5, 10.0, 5.0, text="3D邻域卷积\n(局部上下文)",
                  fc="#EDF7E9", ec="#9DC38D", fontsize=10)
    add_arrow(ax, 85.0, 78.5, 85.0, 74.5)
    add_round_box(ax, 79.0, 67.0, 5.8, 5.0, text="地质特征\n(查询 Q)",
                  fc="#EAF2FF", ec="#7AA7E6", fontsize=9)
    add_round_box(ax, 87.0, 67.0, 5.8, 5.0, text="结构张量特征\n(键 K, 值 V)",
                  fc="#F1F6FF", ec="#7AA7E6", fontsize=9)
    add_text(ax, 85.5, 69.8, "双向交叉注意力", fontsize=7.5, weight="bold")
    add_arrow(ax, 84.8, 69.4, 87.0, 69.4, color="#3B6FB6", lw=1.3, ms=12)
    add_arrow(ax, 87.0, 68.6, 84.8, 68.6, color="#3B6FB6", lw=1.3, ms=12)
    add_round_box(ax, 81.5, 62.0, 8.8, 4.8, text="融合特征输出",
                  fc="#EAF7E7", ec="#98C27B", fontsize=10)

    # ========== ASPP 解码器 ==========
    add_dashed_group(ax, 42.5, 9.5, 43.0, 43.0,
                     title="4. ASPP 解码器 (ASPP Decoder)",
                     ec="#C38DD9", title_color="#7A3E9D")
    # decoder ladder
    x0 = 45.0
    y0 = 42.0
    box_w = 5.0
    box_h = 4.6
    dy = 9.0

    add_round_box(ax, x0, y0, box_w, box_h, text="上采样\n×2", fc="#F3E9FB", ec="#B88CD7", fontsize=9)
    add_arrow(ax, x0 + box_w/2, y0, x0 + box_w/2, y0 - 3.0)

    add_round_box(ax, x0, y0 - dy, box_w, box_h, text="Anisotropic\nConv Block", fc="#FFF0D8", ec="#E2B765", fontsize=9)
    add_arrow(ax, x0 + box_w/2, y0 - dy, x0 + box_w/2, y0 - dy - 3.0)

    add_round_box(ax, x0, y0 - 2*dy, box_w, box_h, text="ASPP 模块\n(多尺度各向异性)", fc="#EAF2FF", ec="#7AA7E6", fontsize=9)
    add_arrow(ax, x0 + box_w/2, y0 - 2*dy, x0 + box_w/2, y0 - 2*dy - 3.0)

    add_round_box(ax, x0, y0 - 3*dy, box_w, box_h, text="上采样\n×2", fc="#F3E9FB", ec="#B88CD7", fontsize=9)
    add_arrow(ax, x0 + box_w/2, y0 - 3*dy, x0 + box_w/2, y0 - 3*dy - 3.0)

    add_round_box(ax, x0, y0 - 4*dy, box_w, box_h, text="ASPP 模块", fc="#EAF2FF", ec="#7AA7E6", fontsize=9)

    # ASPP internal panel
    add_round_box(ax, 52.0, 18.0, 20.0, 14.0, text="", fc="#FBF7FF", ec="#D1A3E8", lw=1.0)
    add_text(ax, 62.0, 30.3, "ASPP（多尺度）", fontsize=10.5, weight="bold", color="#7A3E9D")
    add_round_box(ax, 53.5, 22.2, 3.4, 3.0, text="1×1×1", fc="#F5E8FD", ec="#C39CDA", fontsize=8.5)
    add_round_box(ax, 57.5, 22.2, 3.4, 3.0, text="3×3×3\nd=1", fc="#F5E8FD", ec="#C39CDA", fontsize=8.5)
    add_round_box(ax, 61.5, 22.2, 3.4, 3.0, text="3×3×3\nd=2", fc="#F5E8FD", ec="#C39CDA", fontsize=8.5)
    add_round_box(ax, 65.5, 22.2, 3.4, 3.0, text="全局平均\n池化", fc="#F5E8FD", ec="#C39CDA", fontsize=8.5)
    add_text(ax, 62.0, 20.2, "Concat", fontsize=9.5, weight="bold")
    add_arrow(ax, 55.0, 25.2, 55.0, 20.8, color="#A16CC1", lw=1.0, ms=10)
    add_arrow(ax, 59.0, 25.2, 59.0, 20.8, color="#A16CC1", lw=1.0, ms=10)
    add_arrow(ax, 63.0, 25.2, 63.0, 20.8, color="#A16CC1", lw=1.0, ms=10)
    add_arrow(ax, 67.0, 25.2, 67.0, 20.8, color="#A16CC1", lw=1.0, ms=10)

    # ========== 空间权重网络 ==========
    add_dashed_group(ax, 86.0, 23.5, 12.5, 31.0,
                     title="5. 空间权重网络 (GNNWR)",
                     ec="#8FB4F1", title_color="#1F4D8F")
    add_text(ax, 92.2, 50.8, "学习空间变化回归权重", fontsize=9.5, weight="bold")
    draw_small_network(ax, 92.0, 42.0, r=4.0)
    add_round_box(ax, 88.8, 33.5, 6.6, 3.6, text="GNN 处理",
                  fc="#EAF2FF", ec="#7AA7E6", fontsize=9)
    add_arrow(ax, 92.1, 38.0, 92.1, 37.0)
    add_text(ax, 92.1, 29.0, "输出：空间权重\nw(x,y,z)\n(B, D, H, W, K)", fontsize=8.8)

    # ========== 输出 ==========
    add_dashed_group(ax, 86.0, 61.5, 12.5, 33.0,
                     title="输出", ec="#86C58B", title_color="#2F6B2F")
    add_text(ax, 92.2, 89.0, "矿产潜力概率图", fontsize=11, weight="bold")
    draw_cube_stack(ax, 88.4, 77.0, s=5.4, label="(B, 1, D, H, W)", sublabel="体素模式输出", fc="#CFE8FF")
    add_text(ax, 92.2, 69.5, "预测结果", fontsize=7.5, weight="bold")
    draw_small_network(ax, 92.0, 60.5, r=3.6)
    add_text(ax, 92.2, 54.2, "(N, 1) 概率 / 厚度", fontsize=8.8)

    # ========== 连接线 ==========
    # 编码器到估计器
    add_arrow(ax, 63.0, 79.0, 64.5, 79.0, color="#2C5DAA", lw=1.8, ms=15)
    # 估计器到注意力
    add_arrow(ax, 76.5, 74.0, 77.5, 74.0, color="#E57A1F", lw=1.8, ms=15)
    # 注意力到解码器
    add_arrow(ax, 88.0, 62.0, 88.0, 53.0, color="#2F6B2F", lw=1.8, ms=15)
    # 编码器 skip 到解码器
    add_arrow(ax, 29.0, 72.4, 29.0, 47.0, color="#5B8DEF", lw=1.5, ms=13)
    add_arrow(ax, 39.0, 72.4, 39.0, 47.0, color="#5B8DEF", lw=1.5, ms=13)
    add_arrow(ax, 49.0, 72.4, 49.0, 47.0, color="#5B8DEF", lw=1.5, ms=13)
    # 解码器到底部输出
    add_arrow(ax, 45.0, 9.5, 45.0, 5.0, color="#7A3E9D", lw=1.8, ms=15)

    # 底部输出头
    add_round_box(ax, 47.0, 3.2, 8.5, 5.4, text="输出卷积\n1×1×1 Conv3d",
                  fc="#F0F0F0", ec="#999999", fontsize=10)
    add_arrow(ax, 55.5, 5.8, 60.0, 5.8)
    add_text(ax, 66.5, 5.8, "输出：矿产潜力概率图\n(B, C_out, D, H, W)", fontsize=10.5, weight="bold")

    # 底部图例
    add_dashed_group(ax, 1.0, 1.0, 40.0, 7.0, title=None, ec="#A0A0A0")
    add_text(ax, 3.0, 5.5, "图例：", fontsize=10.5, weight="bold", ha="left")
    add_round_box(ax, 8.0, 2.6, 2.0, 2.0, fc="#EAF2FF", ec="#7AA7E6", lw=1.0)
    add_text(ax, 10.4, 3.55, "Conv/Block", fontsize=8.5, ha="left")
    add_round_box(ax, 19.0, 2.6, 2.0, 2.0, fc="#FFF2DB", ec="#F0A348", lw=1.0)
    add_text(ax, 21.4, 3.55, "结构张量/先验", fontsize=8.5, ha="left")
    add_round_box(ax, 32.2, 2.6, 2.0, 2.0, fc="#F3E9FB", ec="#B88CD7", lw=1.0)
    add_text(ax, 34.6, 3.55, "上采样/解码", fontsize=8.5, ha="left")
    add_arrow(ax, 25.8, 2.9, 28.8, 2.9, color="#222222", lw=1.3, ms=11)
    add_text(ax, 29.0, 3.55, "箭头=数据流", fontsize=8.5, ha="left")

    # 保存普通 PNG/SVG，不创建第二套输出。
    png_path = f"{output_prefix}.png"
    svg_path = f"{output_prefix}.svg"
    plt.savefig(png_path, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw_network_diagram("acawlr_aspnn_diagram")