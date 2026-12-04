"""Chia tập (70:15:15 theo bệnh nhân) và tiền xử lý ảnh khoang miệng — chạy từ dòng lệnh.

Cách dùng (sau khi kích hoạt môi trường, tại thư mục gốc dự án):
    python scripts/prepare_data.py                 # chia tập + tiền xử lý (bỏ qua phần đã có)
    python scripts/prepare_data.py --overwrite     # làm lại từ đầu
    python scripts/prepare_data.py --steps split   # chỉ chia tập

Kết quả:
    data/{train,val,test}/<Nhãn>/   bản sao ảnh gốc theo tập
    data/splits.csv                 manifest (tập, nhãn, mã bệnh nhân, MD5, ...)
    data/excluded.csv               ảnh bị loại do xung đột nhãn
    data/processed/<split>/<Nhãn>/  ảnh đã tiền xử lý (PNG vuông, letterbox)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dlcol import load_config  # noqa: E402
from dlcol.data_split import run_split, split_summary, verify_split  # noqa: E402
from dlcol.preprocessing import run_preprocess  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="đường dẫn file YAML (mặc định configs/data.yaml)")
    parser.add_argument("--steps", default="split,preprocess", help="split, preprocess (phân tách bằng dấu phẩy)")
    parser.add_argument("--overwrite", action="store_true", help="làm lại kể cả khi đã có kết quả")
    args = parser.parse_args()
    steps = {s.strip() for s in args.steps.split(",")}

    cfg = load_config(args.config)
    manifest, excluded = run_split(cfg, overwrite=args.overwrite)
    if "split" in steps:
        print(f"Đã loại {len(excluded)} ảnh do xung đột nhãn/trùng lặp (xem {cfg['paths']['excluded'].name}).")
        print(split_summary(manifest, cfg["classes"]).to_string())
    checks = verify_split(manifest)
    for name, value in checks.items():
        print(f"  [{'OK ' if value == 0 else 'LỖI'}] {name}: {value}")
    if any(checks.values()):
        return 1

    if "preprocess" in steps:
        processed = run_preprocess(manifest, cfg["paths"]["processed_dir"], cfg["preprocess"],
                                   overwrite=args.overwrite)
        print(f"Đã tiền xử lý {len(processed)} ảnh -> {cfg['paths']['processed_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
