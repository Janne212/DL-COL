"""Chạy toàn bộ thực nghiệm của báo cáo: 12 mô hình × 3 seed -> checkpoints/.

Cách dùng (sau khi kích hoạt môi trường và đã chạy scripts/prepare_data.py):
    python scripts/run_experiments.py                          # tất cả mô hình, seed 42 43 44
    python scripts/run_experiments.py --models handcrafted     # một nhóm: handcrafted | cnn | transfer
    python scripts/run_experiments.py --models oralcnn_s,densenet121 --seeds 42
    python scripts/run_experiments.py --quick                  # chạy thử cực nhanh -> checkpoints/_smoke
    python scripts/run_experiments.py --list                   # liệt kê mô hình

Lần chạy đã xong (có metrics.json) được BỎ QUA -> chạy lại lệnh là tiếp tục từ chỗ dừng.
Dùng --overwrite để chạy lại. Chi tiết: INSTRUCTION_MODELS.md
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for stream in (sys.stdout, sys.stderr):        # in tiếng Việt an toàn khi chuyển hướng ra file
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from dlcol import PROJECT_ROOT, load_config  # noqa: E402


def load_experiment_config(path: str | None) -> dict:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "experiments.yaml"
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_models(arg: str, exp_cfg: dict) -> list[str]:
    from dlcol.models import model_spec

    groups = exp_cfg["groups"]
    names: list[str] = []
    for token in [t.strip() for t in arg.split(",") if t.strip()]:
        if token == "all":
            names += [m for g in groups.values() for m in g]
        elif token in groups:
            names += groups[token]
        else:
            model_spec(token)                  # báo lỗi nếu tên sai
            names.append(token)
    return list(dict.fromkeys(names))


def list_models(exp_cfg: dict) -> None:
    from dlcol.models import model_spec

    print(f"{'Nhóm':<12} {'Tên (--models)':<18} Mô hình")
    for group, names in exp_cfg["groups"].items():
        for name in names:
            print(f"{group:<12} {name:<18} {model_spec(name)['display']}")


def setup_tensorflow(deterministic: bool) -> None:
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    if deterministic:
        tf.config.experimental.enable_op_determinism()
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} — {'GPU: ' + ', '.join(g.name for g in gpus) if gpus else 'CPU (không thấy GPU)'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="all",
                        help="all | handcrafted | cnn | transfer | tên mô hình, phân tách bằng dấu phẩy")
    parser.add_argument("--seeds", default=None, help="vd. 42,43,44 (mặc định lấy trong experiments.yaml)")
    parser.add_argument("--config", default=None, help="file cấu hình thực nghiệm (mặc định configs/experiments.yaml)")
    parser.add_argument("--data-config", default=None, help="file cấu hình dữ liệu (mặc định configs/data.yaml)")
    parser.add_argument("--output-dir", default=None, help="thư mục kết quả (mặc định checkpoints/)")
    parser.add_argument("--epochs", type=int, default=None, help="ghi đè số epoch tối đa")
    parser.add_argument("--batch-size", type=int, default=None, help="ghi đè batch size")
    parser.add_argument("--patience", type=int, default=None, help="ghi đè patience của EarlyStopping")
    parser.add_argument("--img-size", type=int, default=None, help="ghi đè kích thước ảnh đầu vào")
    parser.add_argument("--weights", choices=["imagenet", "none"], default=None,
                        help="trọng số khởi tạo cho transfer learning")
    parser.add_argument("--finetune", action="store_true", help="bật giai đoạn tinh chỉnh backbone (transfer)")
    parser.add_argument("--overwrite", action="store_true", help="chạy lại cả những lần đã hoàn tất")
    parser.add_argument("--quick", action="store_true",
                        help="chạy thử: ít ảnh, 2 epoch, không tải trọng số ImageNet, ghi vào checkpoints/_smoke")
    parser.add_argument("--no-save-model", action="store_true", help="không lưu model.keras")
    parser.add_argument("--no-summary", action="store_true", help="không tổng hợp kết quả khi chạy xong")
    parser.add_argument("--no-plots", action="store_true", help="tổng hợp nhưng không vẽ biểu đồ")
    parser.add_argument("--deterministic", action="store_true",
                        help="bật tf op determinism (tái lập tuyệt đối, chậm hơn)")
    parser.add_argument("--stop-on-error", action="store_true", help="dừng ngay khi một lần chạy lỗi")
    parser.add_argument("--verbose", type=int, choices=[0, 1, 2], default=2,
                        help="Keras verbose: 0 im lặng, 1 thanh tiến trình, 2 một dòng/epoch")
    parser.add_argument("--list", action="store_true", help="liệt kê mô hình rồi thoát")
    args = parser.parse_args()

    exp_cfg = load_experiment_config(args.config)
    if args.list:
        list_models(exp_cfg)
        return 0

    data_cfg = load_config(args.data_config)
    tcfg = exp_cfg["train"]
    for key, value in (("epochs", args.epochs), ("batch_size", args.batch_size), ("img_size", args.img_size)):
        if value is not None:
            tcfg[key] = value
    if args.patience is not None:
        tcfg["early_stopping"]["patience"] = args.patience
    if args.weights is not None:
        exp_cfg["transfer"]["weights"] = args.weights
    if args.finetune:
        exp_cfg["transfer"]["finetune"]["enabled"] = True
    if args.quick and args.weights is None:
        exp_cfg["transfer"]["weights"] = "none"       # chạy thử không tải ~200 MB trọng số
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [int(s) for s in exp_cfg["seeds"]]
    exp_cfg["seeds"] = seeds
    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / exp_cfg["output"]["dir"]
    if args.quick and not args.output_dir:
        out_dir = out_dir / "_smoke"
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    models = resolve_models(args.models, exp_cfg)

    manifest_path = data_cfg["paths"]["processed_dir"] / "manifest.csv"
    if not manifest_path.is_file():
        print(f"Không thấy {manifest_path}. Chạy trước: python scripts/prepare_data.py")
        return 1
    manifest = pd.read_csv(manifest_path).reset_index(drop=True)
    missing = [p for p in manifest["processed_path"] if not (PROJECT_ROOT / p).is_file()]
    if missing:
        print(f"Thiếu {len(missing)} ảnh đã tiền xử lý (vd. {missing[0]}). Chạy: python scripts/prepare_data.py")
        return 1

    setup_tensorflow(args.deterministic)
    from dlcol.experiment import ExperimentContext, run_experiment
    from dlcol.results import write_summary

    ctx = ExperimentContext(data_cfg=data_cfg, exp_cfg=exp_cfg, manifest=manifest, out_dir=out_dir,
                            quick=args.quick, verbose=args.verbose,
                            save_model=exp_cfg["output"].get("save_model", True) and not args.no_save_model)
    total = len(models) * len(seeds)
    print(f"Kết quả -> {out_dir}")
    print(f"{len(models)} mô hình × {len(seeds)} seed = {total} lần chạy"
          + ("  [CHẠY THỬ --quick]" if args.quick else ""))

    done, failed, skipped = 0, [], 0
    t_all = time.perf_counter()
    for model_name in models:
        for seed in seeds:
            k = done + len(failed) + skipped + 1
            print(f"\n=== [{k}/{total}] {model_name} | seed {seed} ===", flush=True)
            try:
                res = run_experiment(ctx, model_name, seed, overwrite=args.overwrite)
            except KeyboardInterrupt:
                print("\nĐã dừng theo yêu cầu. Chạy lại lệnh để tiếp tục (lần chạy dở sẽ được làm lại).")
                return 130
            except Exception as exc:  # noqa: BLE001
                run_dir = out_dir / "runs" / model_name / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"LỖI: {exc!r} (chi tiết: {run_dir / 'error.txt'})")
                failed.append((model_name, seed))
                if args.stop_on_error:
                    raise
                continue
            if res["status"] == "skipped":
                skipped += 1
                print("Đã có kết quả (metrics.json) -> bỏ qua. Dùng --overwrite để chạy lại.")
            else:
                done += 1
                print(f"Xong: test acc {res['test_accuracy']:.4f} | test macro-F1 {res['test_macro_f1']:.4f} | "
                      f"best epoch {res['best_epoch']} | {res['train_time_s']:.0f}s")

    print(f"\nHoàn tất {done}, bỏ qua {skipped}, lỗi {len(failed)} — {time.perf_counter() - t_all:.0f}s")
    for model_name, seed in failed:
        print(f"  lỗi: {model_name} seed {seed}")
    if not args.no_summary:
        summary_dir = write_summary(out_dir, ctx.classes, exp_cfg, plots=not args.no_plots)
        if summary_dir:
            print((summary_dir / "summary_test.md").read_text(encoding="utf-8"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
