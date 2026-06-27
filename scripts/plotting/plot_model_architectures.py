from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


PROJECT_DIR = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_DIR / "figures"

BLUE = "#3f72d8"
ORANGE = "#ff7f2a"
GREEN = "#5a9c48"
GRAY = "#6f6f6f"
PANEL_FILL = "#fbfdff"
GREEN_FILL = "#eef8e8"
BLUE_FILL = "#edf3ff"
ORANGE_FILL = "#fff2e8"
GRAY_FILL = "#f2f2f2"


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    _set_fonts()
    _plot_baselines(FIGURE_DIR / "baseline_architecture.png")
    _plot_improved(FIGURE_DIR / "improved_architecture.png")
    print(f"saved: {FIGURE_DIR / 'baseline_architecture.png'}")
    print(f"saved: {FIGURE_DIR / 'improved_architecture.png'}")


def _set_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _new_canvas(width: float, height: float):
    figure, axis = plt.subplots(figsize=(width, height), dpi=180)
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.axis("off")
    return figure, axis


def _panel(axis, x: float, y: float, width: float, height: float, color: str, title: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.15,rounding_size=0.22",
        linewidth=1.5,
        linestyle=(0, (3, 3)),
        edgecolor=color,
        facecolor=PANEL_FILL,
    )
    axis.add_patch(patch)
    axis.text(x + width / 2, y + height - 0.35, title, ha="center", va="center", fontsize=13, fontweight="bold")


def _box(
    axis,
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    text: str,
    edge: str = GREEN,
    fill: str = GREEN_FILL,
    fontsize: int = 9,
    dashed: bool = False,
) -> tuple[float, float, float, float]:
    left = center_x - width / 2
    bottom = center_y - height / 2
    patch = FancyBboxPatch(
        (left, bottom),
        width,
        height,
        boxstyle="round,pad=0.08,rounding_size=0.12",
        linewidth=1.2,
        linestyle=(0, (3, 3)) if dashed else "solid",
        edgecolor=edge,
        facecolor=fill,
    )
    axis.add_patch(patch)
    axis.text(center_x, center_y, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25)
    return left, bottom, width, height


def _arrow(axis, start: tuple[float, float], end: tuple[float, float], color: str = "black", dashed: bool = False) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.15,
        color=color,
        linestyle=(0, (3, 3)) if dashed else "solid",
        shrinkA=4,
        shrinkB=4,
    )
    axis.add_patch(arrow)


def _elbow_arrow(
    axis,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "black",
    dashed: bool = False,
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.15,
        color=color,
        linestyle=(0, (3, 3)) if dashed else "solid",
        connectionstyle="angle3,angleA=0,angleB=90",
        shrinkA=4,
        shrinkB=4,
    )
    axis.add_patch(arrow)


def _plot_baselines(output_path: Path) -> None:
    figure, axis = _new_canvas(15.0, 8.2)
    _panel(axis, 0.25, 0.3, 7.05, 7.55, BLUE, "(a) LSTM 基线")
    _panel(axis, 7.7, 0.3, 7.05, 7.55, ORANGE, "(b) Transformer 基线")

    _draw_lstm_baseline(axis, offset_x=0.25)
    _draw_transformer_baseline(axis, offset_x=7.7)

    figure.tight_layout(pad=0.2)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def _draw_lstm_baseline(axis, offset_x: float) -> None:
    cx = offset_x + 3.53
    _box(axis, cx, 7.05, 4.5, 0.62, "历史特征 X\n[90, F]", BLUE, BLUE_FILL)
    _box(axis, cx, 6.05, 3.8, 0.62, "LSTM Encoder\n历史序列编码", GREEN, GREEN_FILL)
    _box(axis, cx, 5.05, 3.8, 0.62, "编码状态 (h, c)", GREEN, GREEN_FILL)
    _box(axis, offset_x + 1.95, 4.0, 2.25, 0.78, "未来日历 C\n[H, 5]", ORANGE, ORANGE_FILL)
    _box(axis, offset_x + 3.53, 3.15, 3.1, 0.7, "LSTM Decoder\n逐步解码 H 天", GREEN, GREEN_FILL)
    _box(axis, offset_x + 5.35, 4.0, 2.1, 0.78, "output_len 校验\nH=90 或 365", BLUE, BLUE_FILL, fontsize=8)
    _box(axis, cx, 2.2, 2.6, 0.62, "Step Head\n逐日残差预测", GREEN, GREEN_FILL)
    _box(axis, cx, 1.2, 4.8, 0.62, "最终预测 ŷ = 历史窗口最后一天观测值 + 残差", GRAY, GRAY_FILL, fontsize=8)

    _arrow(axis, (cx, 6.74), (cx, 6.36))
    _arrow(axis, (cx, 5.74), (cx, 5.36))
    _arrow(axis, (cx, 4.74), (cx, 3.52))
    _arrow(axis, (offset_x + 1.95, 3.61), (offset_x + 2.65, 3.15))
    _arrow(axis, (offset_x + 5.35, 3.61), (offset_x + 4.38, 3.15))
    _arrow(axis, (cx, 2.8), (cx, 2.52))
    _arrow(axis, (cx, 1.9), (cx, 1.52))


def _draw_transformer_baseline(axis, offset_x: float) -> None:
    left_x = offset_x + 2.1
    right_x = offset_x + 5.2
    mid_x = offset_x + 3.65
    _box(axis, left_x, 7.05, 2.85, 0.62, "历史特征 X\n[90, F]", BLUE, BLUE_FILL)
    _box(axis, left_x, 6.05, 2.9, 0.72, "线性投影\n+ 位置编码", GREEN, GREEN_FILL)
    _box(axis, left_x, 4.95, 2.9, 0.78, "Transformer Encoder\n历史 memory", GREEN, GREEN_FILL)
    _box(axis, right_x, 7.05, 2.75, 0.62, "未来日历 C\n[H, 5]", ORANGE, ORANGE_FILL)
    _box(axis, right_x, 5.85, 2.75, 0.72, "未来 query\n+ 位置编码", ORANGE, ORANGE_FILL)
    _box(axis, mid_x, 3.8, 3.25, 0.7, "Cross-Attention Decoder\nQ=未来日期, K/V=历史", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, mid_x, 2.75, 2.4, 0.62, "MLP 输出头", GREEN, GREEN_FILL)
    _box(axis, mid_x, 1.75, 2.9, 0.62, "残差预测 Δŷ", GRAY, GRAY_FILL)
    _box(axis, mid_x, 0.85, 4.2, 0.58, "最终预测 ŷ = 历史窗口最后一天观测值 + Δŷ", GRAY, GRAY_FILL, fontsize=8)
    _box(axis, offset_x + 6.0, 3.75, 1.45, 0.72, "直接多步预测\nH=90 或 365", GREEN, "#f7fff2", fontsize=7, dashed=True)

    _arrow(axis, (left_x, 6.74), (left_x, 6.41))
    _arrow(axis, (left_x, 5.69), (left_x, 5.34))
    _arrow(axis, (right_x, 6.74), (right_x, 6.23))
    _arrow(axis, (right_x, 5.48), (mid_x + 0.55, 4.16))
    _arrow(axis, (left_x, 4.55), (mid_x - 0.55, 4.16))
    _arrow(axis, (mid_x, 3.45), (mid_x, 3.08))
    _arrow(axis, (mid_x, 2.44), (mid_x, 2.06))
    _arrow(axis, (mid_x, 1.44), (mid_x, 1.16))
    _arrow(axis, (mid_x + 1.65, 3.8), (offset_x + 5.25, 3.75), GREEN, dashed=True)


def _plot_improved(output_path: Path) -> None:
    figure, axis = _new_canvas(11.5, 8.4)
    _panel(axis, 0.35, 0.35, 10.8, 7.75, BLUE, "改进模型：Wavelet-Seasonal Prior Transformer")

    _box(axis, 2.1, 7.05, 2.9, 0.62, "历史目标序列\nGlobal Active Power", BLUE, BLUE_FILL, fontsize=8)
    _box(axis, 2.1, 6.0, 2.85, 0.7, "移动平均分解\nTrend / Seasonal", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 1.15, 4.95, 1.75, 0.65, "Trend Head\n线性外推", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 3.05, 4.95, 1.75, 0.65, "Seasonal Head\n波动外推", GREEN, GREEN_FILL, fontsize=8)

    _box(axis, 5.45, 7.05, 3.3, 0.62, "历史特征 X + 小波模态 W\n[90, F+4]", BLUE, BLUE_FILL, fontsize=8)
    _box(axis, 5.45, 6.0, 3.15, 0.7, "last / mean / std\n历史摘要", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 5.45, 4.95, 2.65, 0.65, "History Summary\n上下文向量", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 8.95, 6.35, 2.7, 0.72, "未来日历 C\n[H, 5]", ORANGE, ORANGE_FILL, fontsize=8)
    _box(axis, 8.95, 5.25, 2.85, 0.72, "Future Projection\n+ 历史上下文", ORANGE, ORANGE_FILL, fontsize=8)

    _box(axis, 5.45, 3.8, 2.55, 0.7, "Component Gate\n趋势/季节动态权重", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 8.95, 3.8, 2.55, 0.7, "Cross-Attention\nQ=未来, K/V=历史+小波", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 8.95, 2.65, 2.45, 0.65, "Attention\nCorrection", GREEN, GREEN_FILL, fontsize=8)
    _box(axis, 2.1, 3.55, 2.75, 0.7, "季节先验\nDay-of-Year Prior", ORANGE, ORANGE_FILL, fontsize=8)
    _box(axis, 2.1, 2.55, 2.25, 0.65, "Seasonal Gate\n先验跳连", GREEN, GREEN_FILL, fontsize=8)

    _box(axis, 5.45, 1.75, 4.55, 0.72, "融合残差预测 Δŷ\nGate(Trend, Seasonal) + Correction + Attention + Prior", GRAY, GRAY_FILL, fontsize=8)
    _box(axis, 5.45, 0.85, 4.6, 0.58, "最终预测 ŷ = 历史窗口最后一天观测值 + Δŷ", GRAY, GRAY_FILL, fontsize=8)
    _box(axis, 9.7, 1.75, 1.45, 0.72, "H = 90 / 365\n共享结构", GREEN, "#f7fff2", fontsize=7, dashed=True)

    _arrow(axis, (2.1, 6.74), (2.1, 6.36))
    _arrow(axis, (2.1, 5.65), (1.25, 5.28))
    _arrow(axis, (2.1, 5.65), (2.95, 5.28))
    _arrow(axis, (5.45, 6.74), (5.45, 6.36))
    _arrow(axis, (5.45, 5.65), (5.45, 5.28))
    _arrow(axis, (8.95, 6.0), (8.95, 5.62))
    _arrow(axis, (5.45, 4.62), (5.45, 4.16))
    _arrow(axis, (8.95, 4.9), (8.95, 4.16))
    _arrow(axis, (5.45, 3.45), (5.45, 2.12))
    _arrow(axis, (8.95, 3.45), (8.95, 3.0))
    _arrow(axis, (8.95, 2.34), (6.95, 1.95))
    _arrow(axis, (2.1, 3.2), (2.1, 2.88))
    _elbow_arrow(axis, (2.1, 2.22), (4.0, 1.75))
    _elbow_arrow(axis, (1.15, 4.62), (4.2, 1.85))
    _elbow_arrow(axis, (3.05, 4.62), (4.85, 1.85))
    _arrow(axis, (5.45, 1.39), (5.45, 1.14))
    _arrow(axis, (7.72, 1.75), (9.0, 1.75), GREEN, dashed=True)

    figure.tight_layout(pad=0.2)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
