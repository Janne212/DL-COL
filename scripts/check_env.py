"""Kiểm tra môi trường Python của dự án DL-COL (CPU trên Windows hoặc GPU trên WSL2).

Cách dùng (sau khi đã kích hoạt môi trường):
    python scripts/check_env.py                # kiểm tra đầy đủ
    python scripts/check_env.py --quick        # bỏ qua bước train thử CNN (nhanh hơn)
    python scripts/check_env.py --require-gpu  # trả về lỗi (exit code 1) nếu không thấy GPU

Script kiểm tra:
    1. Phiên bản Python, hệ điều hành, đường dẫn interpreter.
    2. Các thư viện dùng chung (numpy, pandas, opencv, scikit-learn, ...).
    3. TensorFlow: phiên bản, bản build CUDA/cuDNN, danh sách GPU.
    4. Phép nhân ma trận và train thử một CNN nhỏ trên thiết bị tìm được
       (bước này xác nhận cuDNN/XLA hoạt động thật, không chỉ "nhìn thấy" GPU).
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
import time

# Giảm bớt log INFO/WARNING của TensorFlow cho dễ đọc (đặt trước khi import TF).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

COMMON_LIBS = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("scikit-learn", "sklearn"),
    ("opencv", "cv2"),
    ("pillow", "PIL"),
    ("pyyaml", "yaml"),
    ("tqdm", "tqdm"),
    ("ipykernel", "ipykernel"),
]


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def is_wsl() -> bool:
    try:
        with open("/proc/version", encoding="utf-8") as file:
            return "microsoft" in file.read().lower()
    except OSError:
        return False


def check_system() -> None:
    section("Hệ thống")
    where = "WSL2" if is_wsl() else platform.system()
    print(f"  Nền tảng   : {where} ({platform.platform()})")
    print(f"  Python     : {sys.version.split()[0]}")
    print(f"  Interpreter: {sys.executable}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"  Virtualenv : {'có — ' + sys.prefix if in_venv else 'KHÔNG (đang dùng Python hệ thống!)'}")


def check_common_libs() -> bool:
    section("Thư viện dùng chung")
    ok = True
    for label, module_name in COMMON_LIBS:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "?")
            print(f"  [OK]  {label:<13}{version}")
        except Exception as exc:  # noqa: BLE001 - muốn báo mọi lỗi import
            ok = False
            print(f"  [LỖI] {label:<13}{type(exc).__name__}: {exc}")
    return ok


def print_no_gpu_hint() -> None:
    if platform.system() == "Windows":
        print(
            "  -> Bình thường với môi trường CPU: TensorFlow >= 2.11 không hỗ trợ GPU trên\n"
            "     Windows native. Muốn dùng GPU hãy chạy trong WSL2 (Instruction.md, mục 4)."
        )
    else:
        print(
            "  -> Gợi ý: (1) đã 'source ~/venvs/dl-col-gpu/bin/activate' chưa? (activate\n"
            "     thêm LD_LIBRARY_PATH cho thư viện CUDA); (2) notebook có chọn đúng kernel\n"
            "     'Python (DL-COL GPU - WSL2)' không?; (3) 'nvidia-smi' có chạy không?\n"
            "     Xem Instruction.md, mục 8 (Xử lý sự cố)."
        )


def check_tensorflow(quick: bool) -> tuple[bool, bool]:
    """Trả về (tensorflow_ok, has_gpu)."""
    section("TensorFlow")
    try:
        import tensorflow as tf
    except Exception as exc:  # noqa: BLE001
        print(f"  [LỖI] Không import được TensorFlow: {type(exc).__name__}: {exc}")
        return False, False

    import keras
    import numpy as np

    build = tf.sysconfig.get_build_info()
    print(f"  TensorFlow : {tf.__version__}")
    print(f"  Keras      : {keras.__version__}")
    if build.get("is_cuda_build"):
        print(
            f"  Bản build  : CUDA {build.get('cuda_version', '?')}, "
            f"cuDNN {build.get('cudnn_version', '?')}"
        )
    else:
        print("  Bản build  : chỉ CPU (không có CUDA)")

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            # Cấp phát VRAM dần theo nhu cầu thay vì chiếm hết ngay từ đầu.
            tf.config.experimental.set_memory_growth(gpu, True)
            details = tf.config.experimental.get_device_details(gpu)
            capability = details.get("compute_capability")
            cc_text = f", compute capability {capability[0]}.{capability[1]}" if capability else ""
            print(f"  GPU        : {gpu.name} — {details.get('device_name', '?')}{cc_text}")
    else:
        print("  GPU        : không tìm thấy -> TensorFlow sẽ chạy bằng CPU")
        print_no_gpu_hint()

    device = "/GPU:0" if gpus else "/CPU:0"

    section(f"Chạy thử trên {device}")
    try:
        with tf.device(device):
            a = tf.random.normal((2048, 2048))
            b = tf.random.normal((2048, 2048))
            tf.matmul(a, b).numpy()  # khởi động (warm-up)
            start = time.perf_counter()
            for _ in range(10):
                c = tf.matmul(a, b)
            c.numpy()
            elapsed = time.perf_counter() - start
        print(f"  Nhân ma trận 2048x2048 x10 : {elapsed:.3f} s  (thiết bị: {c.device})")

        if not quick:
            rng = np.random.default_rng(42)
            x = rng.random((512, 64, 64, 3), dtype=np.float32)
            y = rng.integers(0, 3, size=512)
            model = keras.Sequential(
                [
                    keras.Input(shape=(64, 64, 3)),
                    keras.layers.Conv2D(16, 3, activation="relu"),
                    keras.layers.BatchNormalization(),
                    keras.layers.MaxPooling2D(),
                    keras.layers.Conv2D(32, 3, activation="relu"),
                    keras.layers.GlobalAveragePooling2D(),
                    keras.layers.Dense(3, activation="softmax"),
                ]
            )
            model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            # Epoch đầu gồm cả thời gian biên dịch (XLA / chọn thuật toán cuDNN) nên đo riêng.
            start = time.perf_counter()
            model.fit(x, y, epochs=1, batch_size=32, verbose=0)
            warmup = time.perf_counter() - start
            start = time.perf_counter()
            history = model.fit(x, y, epochs=3, batch_size=32, verbose=0)
            elapsed = time.perf_counter() - start
            loss = history.history["loss"][-1]
            print(f"  Train thử CNN — epoch đầu (gồm khởi tạo): {warmup:.2f} s")
            print(
                f"  Train thử CNN — 3 epoch tiếp theo (512 ảnh 64x64): {elapsed:.2f} s, "
                f"loss={loss:.4f}"
            )
    except Exception as exc:  # noqa: BLE001
        print(f"  [LỖI] Chạy thử thất bại: {type(exc).__name__}: {exc}")
        return False, bool(gpus)

    return True, bool(gpus)


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra môi trường Python của DL-COL.")
    parser.add_argument("--quick", action="store_true", help="Bỏ qua bước train thử CNN.")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Báo lỗi (exit code 1) nếu TensorFlow không thấy GPU.",
    )
    args = parser.parse_args()

    check_system()
    libs_ok = check_common_libs()
    tf_ok, has_gpu = check_tensorflow(args.quick)

    section("Kết quả")
    problems = []
    if not libs_ok:
        problems.append("thiếu/lỗi thư viện dùng chung")
    if not tf_ok:
        problems.append("TensorFlow lỗi")
    if args.require_gpu and not has_gpu:
        problems.append("không tìm thấy GPU (đã yêu cầu --require-gpu)")

    if problems:
        print("  CHƯA SẴN SÀNG: " + "; ".join(problems))
        return 1
    print(f"  SẴN SÀNG — TensorFlow chạy bằng {'GPU' if has_gpu else 'CPU'}.")
    return 0


if __name__ == "__main__":
    # Tránh UnicodeEncodeError khi in tiếng Việt trên console Windows.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    sys.exit(main())
