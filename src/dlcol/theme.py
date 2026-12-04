"""Theme biểu đồ tươi sáng, chủ đạo teal, dùng cho báo cáo nghiên cứu.

Bảng màu đã được kiểm tra (OKLab, mô phỏng mù màu deutan/protan/tritan, so sánh mọi cặp):
    - Nhãn  : Normal = teal, OPMD = amber, OC = đỏ san hô  (worst CVD ΔE 9.9, normal-vision ΔE 24.5)
    - Tập   : train = teal,  val = tím,    test = cam      (worst CVD ΔE 11.0, normal-vision ΔE 26.4)
Amber/cam có tương phản < 3:1 trên nền trắng -> luôn ghi nhãn giá trị trực tiếp lên biểu đồ.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import offset_copy

TEAL = "#0f9488"
TEAL_DARK = "#0b6e66"
TEAL_LIGHT = "#ccf0ec"
INK = "#1d2b2a"          # chữ chính (xanh-đen, ăn với teal)
INK_SECONDARY = "#5c6b6a"
GRID = "#e3eceb"
AXIS = "#b9c7c5"
SURFACE = "#ffffff"

CLASS_COLORS = {"Normal": "#0f9488", "OPMD": "#f2a600", "OC": "#e03e52"}
SPLIT_COLORS = {"train": "#0d9488", "val": "#6a4ce2", "test": "#f47230"}
SPLIT_NAMES_VI = {"train": "Huấn luyện", "val": "Kiểm định", "test": "Kiểm tra"}

# Thang tuần tự một hue (teal nhạt -> đậm) cho heatmap/mật độ.
TEAL_CMAP = LinearSegmentedColormap.from_list(
    "dlcol_teal", ["#f0fbfa", "#ccf0ec", "#8fdcd3", "#3fbfb2", "#0f9488", "#0b6e66", "#06433e"]
)


def apply_theme() -> None:
    """Áp dụng theme cho toàn bộ matplotlib trong phiên làm việc."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "font.size": 10.5,
        "text.color": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.labelcolor": INK_SECONDARY,
        "axes.labelsize": 10.5,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "legend.title_fontsize": 10.5,
        "lines.linewidth": 2,
        "patch.linewidth": 0,
        "axes.prop_cycle": mpl.cycler(color=list(SPLIT_COLORS.values())),
        "image.cmap": "dlcol_teal",
    })
    if "dlcol_teal" not in plt.colormaps():
        mpl.colormaps.register(TEAL_CMAP)


def suptitle(fig, text: str, subtitle: str | None = None) -> None:
    """Tiêu đề hình căn trái + phụ đề xám; tự chừa chỗ phía trên cho các trục (không chồng chữ)."""
    fig.text(0.01, 1.0, text, ha="left", va="top", fontsize=14.5, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, 1.0, subtitle, ha="left", va="top", fontsize=10, color=INK_SECONDARY,
                 transform=offset_copy(fig.transFigure, fig=fig, y=-25, units="points"))
    header_pt = (46 if subtitle else 28) + 30      # khối tiêu đề + chỗ cho tiêu đề từng trục
    fig.subplots_adjust(top=1 - header_pt / (fig.get_figheight() * 72))


def vn(value: float, decimals: int = 0) -> str:
    """Định dạng số kiểu Việt Nam: 2145 -> '2.145', 93.65 -> '93,7' (decimals=1)."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", " ").replace(".", ",").replace(" ", ".")


def label_bars(ax, bars, labels, horizontal: bool = False) -> None:
    """Ghi nhãn giá trị ngay cạnh thanh (chữ dùng màu mực, không dùng màu series)."""
    for bar, text in zip(bars, labels):
        if horizontal:
            ax.annotate(text, (bar.get_width(), bar.get_y() + bar.get_height() / 2),
                        xytext=(4, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=9.5, color=INK)
        else:
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        fontsize=9, color=INK)
