"""Tiện ích dữ liệu cho dự án DL-COL — ảnh lâm sàng khoang miệng (Normal / OPMD / OC)."""

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """Đọc configs/data.yaml và đổi các đường dẫn tương đối thành tuyệt đối."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "data.yaml"
    with open(path, encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    cfg["paths"] = {key: PROJECT_ROOT / value for key, value in cfg["paths"].items()}
    return cfg
