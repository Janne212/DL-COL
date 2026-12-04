"""Tổng hợp kết quả mọi lần chạy (checkpoints/runs) -> bảng thống kê + biểu đồ so sánh.

    checkpoints/summary/
    ├── runs_{val,test}.csv               1 dòng / (mô hình, seed): mọi độ đo cuối
    ├── summary_{val,test}.csv            trung bình ± độ lệch chuẩn qua các seed, mỗi mô hình 1 dòng
    ├── summary_test.md                   bảng Markdown (mean ± std) để dán vào báo cáo
    ├── histories.csv                     lịch sử theo epoch của MỌI lần chạy (dạng dài) -> vẽ learning curve
    ├── confusion_matrices.csv            ma trận nhầm lẫn dạng dài (model, seed, split, true, pred, count)
    ├── misclassified_{val,test}_all.csv  mọi ảnh bị nhầm của mọi mô hình × seed
    ├── hard_images_test.csv              ảnh bị nhiều mô hình nhầm nhất (phân tích lỗi)
    └── figures/                          biểu đồ so sánh (PNG 200 dpi, theme của dự án)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


GROUP_LABELS = {
    "handcrafted": "Đặc trưng thủ công",
    "cnn": "CNN tự thiết kế",
    "transfer": "Transfer Learning",
}

# Độ đo chính đưa vào bảng tóm tắt (theo thứ tự cột).
KEY_METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "auc_macro",
               "recall_OPMD", "recall_OC", "lesion_sensitivity"]
METRIC_LABELS = {
    "accuracy": "Accuracy", "macro_precision": "Precision (macro)", "macro_recall": "Recall (macro)",
    "macro_f1": "F1 (macro)", "auc_macro": "AUC-ROC (macro)", "recall_OPMD": "Recall OPMD",
    "recall_OC": "Recall OC", "lesion_sensitivity": "Độ nhạy tổn thương",
}
RUN_FIELDS = ["model", "display", "group", "seed", "best_epoch", "epochs_trained", "stopped_early",
              "train_time_s", "n_params", "n_trainable_params"]


def load_runs(out_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(Path(out_dir).glob("runs/*/seed_*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        run["run_dir"] = path.parent
        runs.append(run)
    return runs


def model_order(names, exp_cfg: dict | None = None) -> list[str]:
    """Thứ tự hiển thị: theo ``groups`` trong configs/experiments.yaml, mô hình lạ xếp cuối."""
    preferred = [m for group in (exp_cfg or {}).get("groups", {}).values() for m in group]
    names = list(dict.fromkeys(names))
    return [m for m in preferred if m in names] + sorted(m for m in names if m not in preferred)


def runs_table(runs: list[dict], split: str) -> pd.DataFrame:
    rows = []
    for run in runs:
        row = {k: run.get(k) for k in RUN_FIELDS}
        row.update({k: v for k, v in run[split].items() if k != "confusion_matrix"})
        rows.append(row)
    return pd.DataFrame(rows)


def summary_table(runs_df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn (ddof=1) của mọi độ đo số qua các seed."""
    metric_cols = [c for c in runs_df.columns if c not in RUN_FIELDS and c != "n"
                   and not c.startswith("support_")] + ["best_epoch", "epochs_trained", "train_time_s"]
    grouped = runs_df.groupby("model")
    out = grouped[["display", "group"]].first()
    out["n_seeds"] = grouped["seed"].nunique()
    out["seeds"] = grouped["seed"].apply(lambda s: ",".join(map(str, sorted(s))))
    out["n_params"] = grouped["n_params"].first()
    means, stds = grouped[metric_cols].mean(), grouped[metric_cols].std(ddof=1)
    for col in metric_cols:
        out[f"{col}_mean"] = means[col]
        out[f"{col}_std"] = stds[col]
    return out.reindex([m for m in order if m in out.index]).reset_index()


def collect_run_csv(runs: list[dict], filename: str) -> pd.DataFrame:
    """Nối một file CSV (vd. history.csv) của mọi lần chạy, thêm cột model/display/group/seed."""
    frames = []
    for run in runs:
        path = Path(run["run_dir"]) / filename
        if path.is_file():
            df = pd.read_csv(path)
            df.insert(0, "seed", run["seed"])
            df.insert(0, "group", run["group"])
            df.insert(0, "display", run["display"])
            df.insert(0, "model", run["model"])
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def hard_images(pred_all: pd.DataFrame) -> pd.DataFrame:
    """Mỗi ảnh test: số lần được đánh giá (mô hình × seed có ảnh đó trong test), số lần bị nhầm,
    các mô hình nhầm, nhãn dự đoán sai thường gặp nhất. Sắp theo tỉ lệ nhầm giảm dần."""
    if pred_all.empty:
        return pd.DataFrame()
    keys = ["filename", "label", "patient_id", "processed_path"]

    def agg(g: pd.DataFrame) -> pd.Series:
        wrong = g[~g["correct"]]
        return pd.Series({
            "n_evaluated": len(g),
            "n_wrong": len(wrong),
            "wrong_rate": len(wrong) / len(g),
            "n_models_wrong": wrong["model"].nunique(),
            "most_common_wrong_pred": wrong["pred"].mode().iat[0] if len(wrong) else "",
            "mean_prob_true": g["prob_true"].mean(),
            "models_wrong": "; ".join(sorted(wrong["model"].unique())),
        })

    table = pred_all.groupby(keys, sort=False)[["model", "pred", "correct", "prob_true"]].apply(agg).reset_index()
    table = table[table["n_wrong"] > 0]
    return table.sort_values(["wrong_rate", "n_wrong"], ascending=False).reset_index(drop=True)


def confusion_long(runs: list[dict], classes: list[str]) -> pd.DataFrame:
    rows = []
    for run in runs:
        for split in ("val", "test"):
            cm = np.asarray(run[split]["confusion_matrix"])
            for i, t in enumerate(classes):
                for j, p in enumerate(classes):
                    rows.append({"model": run["model"], "display": run["display"], "group": run["group"],
                                 "seed": run["seed"], "split": split, "true": t, "pred": p, "count": int(cm[i, j])})
    return pd.DataFrame(rows)


def markdown_table(summary: pd.DataFrame, metrics=KEY_METRICS) -> str:
    head = "| Nhóm | Mô hình | " + " | ".join(METRIC_LABELS.get(m, m) for m in metrics) + " |"
    lines = [head, "|" + "---|" * (len(metrics) + 2)]
    for row in summary.itertuples(index=False):
        row = row._asdict()
        cells = []
        for m in metrics:
            mean, std = row.get(f"{m}_mean"), row.get(f"{m}_std")
            cells.append("–" if pd.isna(mean) else
                         f"{mean:.3f}" + ("" if pd.isna(std) else f" ± {std:.3f}"))
        lines.append(f"| {GROUP_LABELS.get(row['group'], row['group'])} | {row['display']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(out_dir: Path, classes: list[str], exp_cfg: dict | None = None, plots: bool = True,
                  log=print) -> Path | None:
    """Ghi toàn bộ bảng tổng hợp (+ biểu đồ) vào ``out_dir/summary``. Trả về thư mục summary."""
    out_dir = Path(out_dir)
    runs = load_runs(out_dir)
    if not runs:
        log(f"Chưa có lần chạy hoàn tất nào trong {out_dir / 'runs'}.")
        return None
    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    order = model_order([r["model"] for r in runs], exp_cfg)

    summaries = {}
    for split in ("val", "test"):
        table = runs_table(runs, split)
        table["_order"] = table["model"].map({m: i for i, m in enumerate(order)})
        table = table.sort_values(["_order", "seed"]).drop(columns="_order")
        table.to_csv(summary_dir / f"runs_{split}.csv", index=False, encoding="utf-8")
        summaries[split] = summary_table(table, order)
        summaries[split].to_csv(summary_dir / f"summary_{split}.csv", index=False, encoding="utf-8")
    (summary_dir / "summary_test.md").write_text(
        "# Kết quả trên tập TEST (trung bình ± độ lệch chuẩn qua các seed)\n\n"
        + markdown_table(summaries["test"]) + "\n", encoding="utf-8")

    histories = collect_run_csv(runs, "history.csv")
    histories.to_csv(summary_dir / "histories.csv", index=False, encoding="utf-8")
    confusion_long(runs, classes).to_csv(summary_dir / "confusion_matrices.csv", index=False, encoding="utf-8")
    for split in ("val", "test"):
        collect_run_csv(runs, f"misclassified_{split}.csv").to_csv(
            summary_dir / f"misclassified_{split}_all.csv", index=False, encoding="utf-8")
    hard_images(collect_run_csv(runs, "predictions_test.csv")).to_csv(
        summary_dir / "hard_images_test.csv", index=False, encoding="utf-8")

    if plots:
        from .plots import plot_all

        plot_all(summary_dir, runs, summaries["test"], histories, classes, order, log=log)
    log(f"Đã tổng hợp {len(runs)} lần chạy -> {summary_dir}")
    return summary_dir

