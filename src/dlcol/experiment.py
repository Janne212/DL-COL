"""Chạy MỘT thực nghiệm (mô hình × seed) và lưu toàn bộ kết quả vào checkpoints/.

    checkpoints/
    ├── splits/seed_<seed>.csv                cách chia train/val/test của từng seed
    ├── features/handcrafted_*.npz            cache đặc trưng thủ công (dùng chung mọi seed)
    └── runs/<model>/seed_<seed>/
        ├── config.json                       siêu tham số, số ảnh mỗi tập, môi trường, số tham số
        ├── history.csv                       lịch sử từng epoch (loss/accuracy + độ đo trên val)
        ├── metrics.json                      độ đo cuối trên val & test (file đánh dấu đã chạy xong)
        ├── confusion_matrix_{val,test}.csv
        ├── predictions_{val,test}.csv        dự đoán + xác suất từng ảnh
        ├── misclassified_{val,test}.csv      DANH SÁCH ẢNH BỊ NHẦM (tên file, nhãn thật → dự đoán)
        └── model.keras                       trọng số tốt nhất (EarlyStopping restore_best_weights)
"""

from __future__ import annotations

import gc
import json
import platform
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .data_split import stratified_group_split
from .features import feature_matrix, feature_params, load_features
from .metrics import (EpochMetricsLogger, classification_metrics, misclassified_frame,
                      predictions_frame)
from .models import (build_model, compile_model, count_params, model_spec, to_probabilities,
                     unfreeze_last_layers)

QUICK = {"epochs": 2, "patience": 1, "train_per_class": 24, "eval_per_class": 12}


def class_weight_for(labels: np.ndarray, num_classes: int, mode: str = "sqrt") -> dict[int, float] | None:
    """class_weight có cùng tác dụng kỳ vọng với bộ lấy mẫu ``augment.balance`` của học sâu.

    Lấy mẫu với xác suất lớp ∝ √n_c  <=>  trọng số mỗi mẫu ∝ 1/√n_c. Chuẩn hoá để trọng số
    trung bình trên mỗi mẫu = 1 (không đổi độ lớn loss). ``full``: ∝ 1/n_c; ``none``: không dùng.
    """
    if mode == "none":
        return None
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    raw = np.where(counts > 0, counts ** (-0.5 if mode == "sqrt" else -1.0), 0.0)
    raw *= counts.sum() / max((counts * raw).sum(), 1e-12)
    return {k: float(w) for k, w in enumerate(raw)}


def environment_info() -> dict:
    import keras
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    names = []
    for gpu in gpus:
        try:
            names.append(tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name))
        except Exception:  # noqa: BLE001
            names.append(gpu.name)
    return {"python": platform.python_version(), "platform": platform.platform(),
            "tensorflow": tf.__version__, "keras": keras.__version__, "gpus": names}


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(type(obj))


def write_json(path: Path, data: dict) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2, default=_json_default)
    path.write_text(text.replace("NaN", "null"), encoding="utf-8")


@dataclass
class ExperimentContext:
    """Trạng thái dùng chung giữa các lần chạy (manifest, cấu hình, cache đặc trưng)."""

    data_cfg: dict
    exp_cfg: dict
    manifest: pd.DataFrame
    out_dir: Path
    quick: bool = False
    verbose: int = 2
    save_model: bool = True
    log: callable = print
    _splits: dict = field(default_factory=dict)
    _features: dict | None = None

    @property
    def classes(self) -> list[str]:
        return list(self.data_cfg["classes"])

    def split(self, seed: int) -> pd.DataFrame:
        """Manifest + cột ``split`` cho seed: chia 70:15:15 theo bệnh nhân, phân tầng theo nhãn."""
        if seed not in self._splits:
            df = self.manifest.copy()
            df["split"] = stratified_group_split(df, self.data_cfg["split"]["ratios"], self.classes,
                                                 seed=seed).to_numpy()
            if self.quick:   # chạy thử: lấy ít ảnh mỗi lớp mỗi tập
                parts = []
                for (split, _), part in df.groupby(["split", "label"], sort=False):
                    n = QUICK["train_per_class"] if split == "train" else QUICK["eval_per_class"]
                    parts.append(part.sample(n=min(n, len(part)), random_state=seed))
                df = pd.concat(parts).sort_index()
            path = self.out_dir / "splits" / f"seed_{seed}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            df[["split", "label", "patient_id", "filename", "processed_path"]].sort_values(
                ["split", "label", "filename"]).to_csv(path, index=False, encoding="utf-8")
            self._splits[seed] = df
        return self._splits[seed]

    def features(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        """Đặc trưng thủ công cơ sở cho ``rows`` (lấy từ cache dùng chung mọi seed)."""
        if self._features is None:
            pool = (pd.concat([self.split(s) for s in self.exp_cfg["seeds"]]).drop_duplicates("processed_path")
                    if self.quick else self.manifest)
            base = load_features(pool, feature_params(self.exp_cfg), self.out_dir / "features", log=self.log)
            self._features = {"index": {p: i for i, p in enumerate(pool["processed_path"])}, "base": base}
        idx = [self._features["index"][p] for p in rows["processed_path"]]
        return {kind: arr[idx] for kind, arr in self._features["base"].items()}


def _image_datasets(ctx: ExperimentContext, parts: dict[str, pd.DataFrame], img_size: int,
                    batch_size: int, seed: int):
    """tf.data cho ảnh: train = lấy mẫu cân bằng + tăng cường (augmentation.make_dataset);
    val/test giữ nguyên. Giá trị điểm ảnh đưa về [0, 255] — mỗi mô hình tự chuẩn hoá bên trong."""
    from .augmentation import make_dataset

    aug_cfg = {**ctx.data_cfg["augment"], "train_size": img_size}
    to_pixels = lambda x, y: (x * 255.0, y)  # noqa: E731
    train_ds, steps = make_dataset(parts["train"], ctx.classes, aug_cfg, batch_size, training=True, seed=seed)
    val_ds, _ = make_dataset(parts["val"], ctx.classes, aug_cfg, batch_size, training=False)
    test_ds, _ = make_dataset(parts["test"], ctx.classes, aug_cfg, batch_size, training=False)
    return train_ds.map(to_pixels), steps, val_ds.map(to_pixels), test_ds.map(to_pixels)


def _best_row(rows: list[dict], monitor: str) -> dict:
    valid = [r for r in rows if r.get(monitor) is not None and np.isfinite(r[monitor])]
    return min(valid, key=lambda r: r[monitor]) if valid else rows[-1]


def run_experiment(ctx: ExperimentContext, model_name: str, seed: int, overwrite: bool = False) -> dict:
    """Huấn luyện + đánh giá một mô hình với một seed. Bỏ qua nếu đã có metrics.json."""
    import keras

    spec = model_spec(model_name)
    run_dir = ctx.out_dir / "runs" / model_name / f"seed_{seed}"
    if (run_dir / "metrics.json").is_file() and not overwrite:
        return {"model": model_name, "seed": seed, "status": "skipped"}
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)

    keras.backend.clear_session()
    gc.collect()
    keras.utils.set_random_seed(seed)          # random, numpy, tensorflow

    tcfg, classes = ctx.exp_cfg["train"], ctx.classes
    epochs = QUICK["epochs"] if ctx.quick else int(tcfg["epochs"])
    es_cfg = tcfg["early_stopping"]
    patience = QUICK["patience"] if ctx.quick else int(es_cfg["patience"])
    batch_size, lr = int(tcfg["batch_size"]), float(tcfg["learning_rate"])
    img_size = int(ctx.exp_cfg.get("transfer", {}).get("img_size_override", {}).get(model_name, tcfg["img_size"]))

    df = ctx.split(seed)
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    index = {c: i for i, c in enumerate(classes)}
    y = {s: part["label"].map(index).to_numpy(np.int32) for s, part in parts.items()}

    # ---------------------------------------------------------------- dữ liệu + mô hình
    class_weight = None
    if spec["input"] == "features":
        base = {s: ctx.features(part) for s, part in parts.items()}
        x = {s: feature_matrix(base[s], spec["feature_set"]) for s in parts}
        model = build_model(spec, ctx.exp_cfg, len(classes), img_size, x_train=x["train"])
        class_weight = class_weight_for(y["train"], len(classes), ctx.exp_cfg["handcrafted"].get("balance", "sqrt"))
        fit_kwargs = {"x": x["train"], "y": y["train"], "batch_size": batch_size, "shuffle": True,
                      "class_weight": class_weight, "validation_data": (x["val"], y["val"])}
        inputs = {"val": x["val"], "test": x["test"]}
        input_desc = {"feature_dim": int(x["train"].shape[1])}
    else:
        train_ds, steps, val_ds, test_ds = _image_datasets(ctx, parts, img_size, batch_size, seed)
        model = build_model(spec, ctx.exp_cfg, len(classes), img_size)
        # shuffle=False: tf.data đã xáo trộn + lấy mẫu cân bằng (tránh cảnh báo của Keras).
        fit_kwargs = {"x": train_ds, "steps_per_epoch": steps, "validation_data": val_ds, "shuffle": False}
        inputs = {"val": val_ds, "test": test_ds}
        input_desc = {"img_size": img_size, "steps_per_epoch": int(steps),
                      "balance": ctx.data_cfg["augment"].get("balance", "sqrt")}
    compile_model(model, spec, lr)
    n_params, n_trainable = count_params(model)
    to_proba = lambda out: to_probabilities(out, spec)  # noqa: E731

    config = {
        "model": model_name, "display": spec["display"], "group": spec["group"], "seed": seed,
        "quick": ctx.quick, "started_at": datetime.now().isoformat(timespec="seconds"),
        "train": {"optimizer": "adam", "learning_rate": lr, "batch_size": batch_size, "max_epochs": epochs,
                  "early_stopping": {**es_cfg, "patience": patience}, "class_weight": class_weight},
        "input": input_desc, "n_params": n_params, "n_trainable_params": n_trainable,
        "split_counts": {s: part["label"].value_counts().reindex(classes, fill_value=0).to_dict()
                         for s, part in parts.items()},
        "spec": spec, "experiment_config": ctx.exp_cfg, "environment": environment_info(),
    }
    if spec["input"] == "features":
        config["feature_params"] = feature_params(ctx.exp_cfg)
    write_json(run_dir / "config.json", config)

    # ---------------------------------------------------------------- huấn luyện
    rows: list[dict] = []
    monitor = es_cfg.get("monitor", "val_loss")
    history_csv = run_dir / "history.csv"
    logger = EpochMetricsLogger(inputs["val"], y["val"], classes, history_csv, to_proba, "train", rows)
    early = keras.callbacks.EarlyStopping(monitor=monitor, patience=patience,
                                          restore_best_weights=bool(es_cfg.get("restore_best_weights", True)))
    start = time.perf_counter()
    model.fit(**fit_kwargs, epochs=epochs, callbacks=[logger, early], verbose=ctx.verbose)
    stopped_early = early.stopped_epoch > 0
    best = _best_row(rows, monitor)

    finetune = ctx.exp_cfg.get("transfer", {}).get("finetune", {})
    finetune_info = None
    if spec["group"] == "transfer" and finetune.get("enabled", False):
        stage1_weights, stage1_best = model.get_weights(), best[monitor]
        opened = unfreeze_last_layers(model, int(finetune.get("unfreeze_last_layers", 40)))
        compile_model(model, spec, float(finetune.get("learning_rate", 1e-5)))
        n_stage1 = len(rows)
        logger2 = EpochMetricsLogger(inputs["val"], y["val"], classes, history_csv, to_proba, "finetune",
                                     rows, epoch_offset=n_stage1)
        early2 = keras.callbacks.EarlyStopping(monitor=monitor, restore_best_weights=True,
                                               patience=QUICK["patience"] if ctx.quick else int(finetune.get("patience", 10)))
        model.fit(**fit_kwargs, epochs=QUICK["epochs"] if ctx.quick else int(finetune.get("epochs", 50)),
                  callbacks=[logger2, early2], verbose=ctx.verbose)
        best_ft = _best_row(rows[n_stage1:], monitor)
        kept = best_ft[monitor] < stage1_best
        if kept:
            best = best_ft
        else:                                     # tinh chỉnh không tốt hơn -> giữ trọng số giai đoạn 1
            model.set_weights(stage1_weights)
        finetune_info = {"unfrozen_layers_with_weights": opened, "kept": bool(kept),
                         "epochs": len(rows) - n_stage1}
    train_time = time.perf_counter() - start

    # ---------------------------------------------------------------- đánh giá + lưu
    result = {
        "model": model_name, "display": spec["display"], "group": spec["group"], "seed": seed,
        "best_epoch": int(best["epoch"]), "best_" + monitor: best.get(monitor),
        "epochs_trained": len(rows), "stopped_early": bool(stopped_early),
        "train_time_s": round(train_time, 2), "n_params": n_params, "n_trainable_params": n_trainable,
        "finetune": finetune_info, "quick": ctx.quick,
    }
    for split in ("val", "test"):
        predict_kwargs = {"batch_size": 256} if spec["input"] == "features" else {}
        proba = to_proba(model.predict(inputs[split], verbose=0, **predict_kwargs))
        metrics = classification_metrics(y[split], proba, classes)
        pred = predictions_frame(parts[split], proba, classes)
        pred.to_csv(run_dir / f"predictions_{split}.csv", index=False, encoding="utf-8")
        misclassified_frame(pred).to_csv(run_dir / f"misclassified_{split}.csv", index=False, encoding="utf-8")
        pd.DataFrame(metrics["confusion_matrix"], index=[f"true_{c}" for c in classes],
                     columns=[f"pred_{c}" for c in classes]).to_csv(run_dir / f"confusion_matrix_{split}.csv",
                                                                     encoding="utf-8")
        result[split] = metrics
    if ctx.save_model:
        model.save(run_dir / "model.keras")
    result["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(run_dir / "metrics.json", result)    # ghi CUỐI CÙNG = đánh dấu lần chạy hoàn tất

    del model
    keras.backend.clear_session()
    gc.collect()
    return {"model": model_name, "seed": seed, "status": "done", "run_dir": run_dir,
            "test_macro_f1": result["test"]["macro_f1"], "test_accuracy": result["test"]["accuracy"],
            "train_time_s": result["train_time_s"], "best_epoch": result["best_epoch"]}
