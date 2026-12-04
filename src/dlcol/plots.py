"""Biểu đồ so sánh các mô hình — dùng theme của dự án (``theme.py``).

    figures/01_test_metrics.png         Macro-F1, AUC, Recall OPMD, Recall OC trên test (mean ± std, chấm = seed)
    figures/02_learning_curves_loss.png Loss train/val theo epoch, mỗi mô hình một ô, mỗi seed một đường
    figures/03_val_macro_f1.png         Macro-F1 trên val theo epoch, mỗi seed một màu
    figures/04_confusion_matrices.png   Ma trận nhầm lẫn test (cộng dồn các seed, % theo hàng)

Màu nhóm phương pháp dùng bộ 3 màu đã kiểm định của theme (teal / tím / cam; cam tương phản
< 3:1 trên nền trắng -> luôn ghi giá trị trực tiếp lên thanh, số liệu đầy đủ nằm trong summary/*.csv).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from . import theme  # noqa: E402

GROUP_COLORS = {"handcrafted": "#0d9488", "cnn": "#6a4ce2", "transfer": "#f47230"}
GROUP_NAMES = {"handcrafted": "Đặc trưng thủ công", "cnn": "CNN tự thiết kế", "transfer": "Transfer Learning"}
SEED_COLORS = ["#0d9488", "#6a4ce2", "#f47230"]
TRAIN_COLOR, VAL_COLOR = theme.SPLIT_COLORS["train"], theme.SPLIT_COLORS["val"]


def _grid(n: int, ncols: int = 4):
    ncols = min(ncols, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.9 * nrows + 0.9), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def plot_test_metrics(summary: pd.DataFrame, runs_df: pd.DataFrame, path: Path) -> None:
    metrics = [("macro_f1", "F1 (macro)"), ("auc_macro", "AUC-ROC (macro)"),
               ("recall_OPMD", "Recall OPMD"), ("recall_OC", "Recall OC")]
    models = summary["model"].tolist()
    ypos = np.arange(len(models))[::-1]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.0 * len(metrics), 0.42 * len(models) + 1.8),
                             sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        means = summary[f"{metric}_mean"].to_numpy(dtype=float)
        stds = np.nan_to_num(summary[f"{metric}_std"].to_numpy(dtype=float))
        colors = [GROUP_COLORS.get(g, theme.INK_SECONDARY) for g in summary["group"]]
        ax.barh(ypos, np.nan_to_num(means), height=0.62, color=colors)
        m0 = np.nan_to_num(means)
        xerr = np.vstack([np.minimum(stds, m0), np.minimum(stds, 1 - m0)])   # gạch ±std chặn trong [0, 1]
        ax.errorbar(m0, ypos, xerr=xerr, fmt="none", ecolor=theme.INK, elinewidth=1, capsize=2.5)
        for y, model, mean, std in zip(ypos, models, means, stds):
            vals = runs_df.loc[runs_df["model"] == model, metric].dropna().to_numpy()
            ax.scatter(vals, np.full(len(vals), y), s=14, color=theme.INK, alpha=0.55, zorder=3, linewidths=0)
            # Nhãn giá trị đặt SAU đầu gạch sai số / chấm xa nhất để không đè lên nhau.
            end = np.nanmax([min(np.nan_to_num(mean) + std, 1.0), *(vals if len(vals) else [0.0])])
            ax.annotate("–" if np.isnan(mean) else f"{mean:.2f}", (end, y), xytext=(5, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=9.5, color=theme.INK)
        ax.set_xlim(0, 1.22)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ypos, summary["display"].tolist())
    handles = [Patch(color=GROUP_COLORS[g], label=GROUP_NAMES[g]) for g in GROUP_COLORS
               if g in set(summary["group"])]
    fig.legend(handles=handles, loc="lower left", ncol=len(handles), bbox_to_anchor=(0.01, -0.02))
    fig.subplots_adjust(wspace=0.12, bottom=0.12)
    theme.suptitle(fig, "So sánh mô hình trên tập test",
                   "Thanh = trung bình qua các seed · gạch = ±1 độ lệch chuẩn · chấm = từng seed")
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves(histories: pd.DataFrame, order: list[str], display: dict, path: Path) -> None:
    models = [m for m in order if m in set(histories["model"])]
    fig, axes = _grid(len(models))
    for ax, model in zip(axes, models):
        h = histories[histories["model"] == model]
        for _, run in h.groupby("seed"):
            ax.plot(run["epoch"], run["loss"], color=TRAIN_COLOR, lw=1.4, alpha=0.85)
            ax.plot(run["epoch"], run["val_loss"], color=VAL_COLOR, lw=1.4, alpha=0.85)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(display.get(model, model), fontsize=11)
        ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=TRAIN_COLOR, lw=2, label="Loss train"),
               Line2D([], [], color=VAL_COLOR, lw=2, label="Loss val")]
    fig.legend(handles=handles, loc="lower left", ncol=2, bbox_to_anchor=(0.01, -0.01))
    fig.subplots_adjust(hspace=0.55, wspace=0.28, bottom=0.1)
    theme.suptitle(fig, "Learning curve — loss theo epoch",
                   "Mỗi đường là một seed · trục tung riêng từng mô hình (SVM dùng hinge loss)")
    fig.savefig(path)
    plt.close(fig)


def plot_val_f1(histories: pd.DataFrame, order: list[str], display: dict, path: Path) -> None:
    models = [m for m in order if m in set(histories["model"])]
    seeds = sorted(histories["seed"].unique())
    color = {s: SEED_COLORS[i % len(SEED_COLORS)] for i, s in enumerate(seeds)}
    fig, axes = _grid(len(models))
    for ax, model in zip(axes, models):
        h = histories[histories["model"] == model]
        for seed, run in h.groupby("seed"):
            ax.plot(run["epoch"], run["val_macro_f1"], color=color[seed], lw=1.6)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(display.get(model, model), fontsize=11)
        ax.set_xlabel("Epoch")
    handles = [Line2D([], [], color=color[s], lw=2, label=f"Seed {s}") for s in seeds]
    fig.legend(handles=handles, loc="lower left", ncol=len(handles), bbox_to_anchor=(0.01, -0.01))
    fig.subplots_adjust(hspace=0.55, wspace=0.28, bottom=0.1)
    theme.suptitle(fig, "F1 (macro) trên tập val theo epoch", "Mỗi màu là một seed")
    fig.savefig(path)
    plt.close(fig)


def plot_confusions(runs: list[dict], order: list[str], classes: list[str], path: Path) -> None:
    total, display = {}, {}
    for run in runs:
        cm = np.asarray(run["test"]["confusion_matrix"])
        total[run["model"]] = total.get(run["model"], 0) + cm
        display[run["model"]] = run["display"]
    models = [m for m in order if m in total]
    fig, axes = _grid(len(models))
    for ax, model in zip(axes, models):
        cm = total[model]
        rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rate, cmap="dlcol_teal", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f"{cm[i, j]}\n{rate[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if rate[i, j] > 0.55 else theme.INK)
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Thật")
        ax.grid(False)
        ax.set_title(display[model], fontsize=11)
    fig.subplots_adjust(hspace=0.6, wspace=0.45)
    theme.suptitle(fig, "Ma trận nhầm lẫn trên tập test",
                   "Cộng dồn các seed · số ảnh và % theo hàng (recall của từng lớp nằm trên đường chéo)")
    fig.savefig(path)
    plt.close(fig)


def plot_all(summary_dir: Path, runs: list[dict], summary_test: pd.DataFrame, histories: pd.DataFrame,
             classes: list[str], order: list[str], log=print) -> None:
    theme.apply_theme()
    fig_dir = Path(summary_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs_df = pd.read_csv(Path(summary_dir) / "runs_test.csv")
    display = {r["model"]: r["display"] for r in runs}
    plot_test_metrics(summary_test, runs_df, fig_dir / "01_test_metrics.png")
    if not histories.empty:
        plot_learning_curves(histories, order, display, fig_dir / "02_learning_curves_loss.png")
        plot_val_f1(histories, order, display, fig_dir / "03_val_macro_f1.png")
    plot_confusions(runs, order, classes, fig_dir / "04_confusion_matrices.png")
    log(f"Đã vẽ biểu đồ -> {fig_dir}")
