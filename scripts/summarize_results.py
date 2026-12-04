"""Tổng hợp kết quả đã có trong checkpoints/runs -> checkpoints/summary (bảng CSV/Markdown + biểu đồ).

Không cần TensorFlow, chạy được bất cứ lúc nào (kể cả khi mới xong một phần thực nghiệm):
    python scripts/summarize_results.py
    python scripts/summarize_results.py --output-dir checkpoints/_smoke --no-plots
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import yaml  # noqa: E402

from dlcol import PROJECT_ROOT, load_config  # noqa: E402
from dlcol.results import write_summary  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="checkpoints", help="thư mục chứa runs/ (mặc định checkpoints)")
    parser.add_argument("--config", default=None, help="configs/experiments.yaml (để lấy thứ tự mô hình)")
    parser.add_argument("--no-plots", action="store_true", help="chỉ ghi bảng, không vẽ biểu đồ")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir = out_dir if out_dir.is_absolute() else PROJECT_ROOT / out_dir
    with open(args.config or PROJECT_ROOT / "configs" / "experiments.yaml", encoding="utf-8") as file:
        exp_cfg = yaml.safe_load(file)
    summary_dir = write_summary(out_dir, load_config()["classes"], exp_cfg, plots=not args.no_plots)
    if summary_dir is None:
        return 1
    print((summary_dir / "summary_test.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
