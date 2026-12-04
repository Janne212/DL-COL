"""Quét, làm sạch và chia tập dữ liệu ảnh khoang miệng theo BỆNH NHÂN.

Nguyên tắc:
    1. Mọi ảnh của cùng một bệnh nhân nằm trong cùng một tập (train/val/test), kể cả khi
       bệnh nhân đó có ảnh ở nhiều nhãn (vd. vị trí niêm mạc bình thường + vị trí có OPMD).
       Nếu không, mô hình có thể "nhớ" bệnh nhân thay vì học đặc trưng tổn thương (rò rỉ dữ liệu).
    2. Ảnh giống hệt nhau (cùng MD5) bị gán nhiều nhãn -> giữ ở nhãn nặng nhất, loại ở nhãn còn lại.
    3. Tỷ lệ 70:15:15 được giữ cho TỪNG nhãn (phân tầng), quan trọng vì OC rất hiếm.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from . import PROJECT_ROOT

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")

_SMITA = re.compile(r"^SMITA[\s_-]*0*(\d+)", re.IGNORECASE)   # SMITA00012_W_LB3, SMITA000233_R_LB1
_NUM_SITE = re.compile(r"^(\d+)\s*-")                          # "5 - DT", "8 -UA"
_CASE = re.compile(r"^ca\s*(\d+)$", re.IGNORECASE)             # "Ca 2", "Ca3"
_NUM_ONLY = re.compile(r"^(\d+)$")                             # "6026"


def parse_patient_id(filename: str) -> str:
    """Suy ra mã bệnh nhân từ tên file.

    - ``SMITA00012_W_LB3.jpeg`` / ``SMITA000233_R_LB1`` -> ``SMITA00012`` / ``SMITA00233``
      (bỏ số 0 thừa: ``SMITA000233`` và ``SMITA00233`` là cùng một người).
    - ``5 - DT.jpg`` (mã số + vị trí chụp) -> ``P5``
    - ``Ca 2.jpg`` và ``Ca 2.png`` -> ``CA2`` (cùng ca bệnh, gộp chung cho an toàn)
    - ``6026.jpg`` -> ``ID6026``; tên khác -> chính tên file (mỗi ảnh một nhóm).
    """
    stem = Path(filename).stem.strip()
    if m := _SMITA.match(stem):
        return f"SMITA{int(m.group(1)):05d}"
    if m := _NUM_SITE.match(stem):
        return f"P{int(m.group(1))}"
    if m := _CASE.match(stem):
        return f"CA{int(m.group(1))}"
    if m := _NUM_ONLY.match(stem):
        return f"ID{int(m.group(1))}"
    return stem


def read_bytes_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def scan_images(raw_dir: Path, classes: list[str]) -> pd.DataFrame:
    """Liệt kê ảnh trong raw_dir/<nhãn>/ kèm mã bệnh nhân, MD5, kích thước, chế độ màu."""
    rows = []
    for label in classes:
        class_dir = Path(raw_dir) / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục nhãn {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if not (path.is_file() and path.suffix.lower() in IMAGE_EXTS):
                continue
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
                orientation = image.getexif().get(274, 1)
            if orientation in (5, 6, 7, 8):          # ảnh sẽ được xoay 90° khi đọc
                width, height = height, width
            rows.append({
                "label": label,
                "filename": path.name,
                "patient_id": parse_patient_id(path.name),
                "source_path": path.relative_to(PROJECT_ROOT).as_posix(),
                "ext": path.suffix.lower().lstrip(".").replace("jpeg", "jpg"),
                "mode": mode,
                "width": width,
                "height": height,
                "file_kb": round(path.stat().st_size / 1024, 1),
                "md5": read_bytes_md5(path),
            })
    if not rows:
        raise ValueError(f"Không tìm thấy ảnh trong {raw_dir}")
    return pd.DataFrame(rows)


def resolve_label_conflicts(df: pd.DataFrame, classes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ảnh trùng hệt (MD5) ở nhiều nhãn: giữ bản ở nhãn nặng nhất (thứ tự trong ``classes``).

    Ảnh trùng trong CÙNG nhãn cũng chỉ giữ một bản. Trả về (df_giữ_lại, df_bị_loại).
    """
    severity = {label: rank for rank, label in enumerate(classes)}
    ranked = df.assign(_sev=df["label"].map(severity)).sort_values(["md5", "_sev"], ascending=[True, False])
    keep_mask = ~ranked.duplicated("md5", keep="first")
    kept = ranked[keep_mask].drop(columns="_sev")
    dropped = ranked[~keep_mask].drop(columns="_sev").copy()
    kept_label = kept.set_index("md5")["label"]
    dropped["kept_as"] = dropped["md5"].map(kept_label)
    dropped["reason"] = np.where(
        dropped["kept_as"] == dropped["label"],
        "trùng lặp trong cùng nhãn",
        "trùng hệt ảnh nhãn nặng hơn (" + dropped["kept_as"] + ") — xung đột nhãn",
    )
    return kept.sort_index().reset_index(drop=True), dropped.reset_index(drop=True)


def _assign_groups(counts: np.ndarray, ratios: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Gán từng nhóm (bệnh nhân) vào một tập theo thuật toán tham lam phân tầng.

    counts: ma trận (số_nhóm, số_nhãn) — số ảnh mỗi nhãn của từng bệnh nhân.
    Nhóm chứa nhãn hiếm được xếp trước, nhóm lớn trước nhóm nhỏ; mỗi nhóm vào tập đang
    "thiếu" nhiều nhất so với mục tiêu, mỗi nhãn được tính theo tỉ lệ (không theo số ảnh tuyệt
    đối) để vài ảnh OPMD/OC của một bệnh nhân không bị lấn át bởi nhiều ảnh Normal của họ.
    """
    totals = counts.sum(0).astype(float)
    target = ratios[:, None] * totals[None, :]                     # (số_tập, số_nhãn)
    current = np.zeros_like(target)
    rarity = np.where(counts > 0, totals[None, :], np.inf).min(1)  # độ hiếm của nhãn hiếm nhất trong nhóm
    order = np.lexsort((rng.random(len(counts)), -counts.sum(1), rarity))
    assign = np.empty(len(counts), dtype=int)
    for g in order:
        # điểm = Σ_nhãn (phần của nhãn mà nhóm mang theo) × (mức thiếu tương đối của tập so với mục tiêu)
        score = ((counts[g] / totals) * (target - current) / np.maximum(target, 1e-9)).sum(1)
        # hoà điểm -> chọn tập còn thiếu nhiều nhất tính theo tổng số ảnh
        tie = (target.sum(1) - current.sum(1)) / target.sum(1)
        s = int(np.lexsort((-tie, -score))[0])
        assign[g] = s
        current[s] += counts[g]
    deviation = float((np.abs(current - target).sum(0) / totals).sum())
    return assign, deviation


def stratified_group_split(df: pd.DataFrame, ratios: dict[str, float], classes: list[str],
                           seed: int = 42, n_trials: int = 200) -> pd.Series:
    """Chia theo bệnh nhân, phân tầng theo nhãn. Thử ``n_trials`` thứ tự ngẫu nhiên (cố định
    theo ``seed``) và giữ phương án lệch ít nhất so với tỷ lệ mục tiêu."""
    split_names = list(ratios)
    r = np.array([ratios[s] for s in split_names], dtype=float)
    r = r / r.sum()
    table = pd.crosstab(df["patient_id"], df["label"]).reindex(columns=classes, fill_value=0)
    counts = table.to_numpy()
    rng = np.random.default_rng(seed)
    best_assign, best_dev = None, np.inf
    for _ in range(n_trials):
        assign, dev = _assign_groups(counts, r, rng)
        if dev < best_dev:
            best_assign, best_dev = assign, dev
    group_split = pd.Series(np.array(split_names)[best_assign], index=table.index)
    return df["patient_id"].map(group_split).rename("split")


def materialize_split(df: pd.DataFrame, split_root: Path, classes: list[str]) -> pd.DataFrame:
    """Sao chép ảnh gốc vào split_root/<split>/<nhãn>/ (xoá nội dung cũ của các thư mục này)."""
    split_root = Path(split_root)
    for split in SPLITS:
        for label in classes:
            target_dir = split_root / split / label
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    dest = []
    for row in df.itertuples():
        target = split_root / row.split / row.label / row.filename
        shutil.copy2(PROJECT_ROOT / row.source_path, target)
        dest.append(target.relative_to(PROJECT_ROOT).as_posix())
    df["split_path"] = dest
    return df


def verify_split(df: pd.DataFrame) -> dict[str, int]:
    """Kiểm tra rò rỉ: không bệnh nhân / không ảnh trùng MD5 nào xuất hiện ở hơn một tập."""
    patients_multi = (df.groupby("patient_id")["split"].nunique() > 1).sum()
    md5_multi = (df.groupby("md5")["split"].nunique() > 1).sum()
    missing = sum(not (PROJECT_ROOT / p).is_file() for p in df.get("split_path", []))
    return {
        "bệnh nhân nằm ở >1 tập": int(patients_multi),
        "ảnh trùng MD5 nằm ở >1 tập": int(md5_multi),
        "file thiếu trên đĩa": int(missing),
    }


def dhash(path: str | Path, size: int = 16) -> np.ndarray:
    """Difference-hash (size*size bit) để dò ảnh gần trùng (đã resize/nén lại)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_4)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def near_duplicate_pairs(df: pd.DataFrame, max_distance: int = 12, path_col: str = "source_path") -> pd.DataFrame:
    """Các cặp ảnh gần trùng (Hamming ≤ max_distance trên 256 bit) thuộc HAI BỆNH NHÂN khác nhau."""
    hashes = np.stack([dhash(PROJECT_ROOT / p) for p in df[path_col]])
    pairs = []
    for i in range(len(hashes) - 1):
        dist = (hashes[i + 1:] != hashes[i]).sum(1)
        for j in np.flatnonzero(dist <= max_distance) + i + 1:
            a, b = df.iloc[i], df.iloc[j]
            if a.patient_id != b.patient_id:
                pairs.append({"file_a": f"{a.label}/{a.filename}", "file_b": f"{b.label}/{b.filename}",
                              "patient_a": a.patient_id, "patient_b": b.patient_id,
                              "split_a": a.get("split"), "split_b": b.get("split"),
                              "hamming": int(dist[j - i - 1])})
    return pd.DataFrame(pairs, columns=["file_a", "file_b", "patient_a", "patient_b",
                                        "split_a", "split_b", "hamming"])


def run_split(cfg: dict, overwrite: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Toàn bộ quy trình chia tập. Nếu đã có manifest hợp lệ và ``overwrite=False`` thì đọc lại.

    Trả về (manifest, excluded). Ghi data/splits.csv và data/excluded.csv.
    """
    paths, classes = cfg["paths"], cfg["classes"]
    manifest_path, excluded_path = paths["manifest"], paths["excluded"]
    if not overwrite and manifest_path.is_file():
        manifest = pd.read_csv(manifest_path)
        excluded = pd.read_csv(excluded_path) if excluded_path.is_file() else pd.DataFrame()
        if verify_split(manifest)["file thiếu trên đĩa"] == 0:
            return manifest, excluded

    scanned = scan_images(paths["raw_dir"], classes)
    kept, excluded = resolve_label_conflicts(scanned, classes)
    kept["split"] = stratified_group_split(kept, cfg["split"]["ratios"], classes, seed=cfg["seed"])
    manifest = materialize_split(kept, paths["split_root"], classes)
    columns = ["split", "label", "patient_id", "filename", "source_path", "split_path",
               "ext", "mode", "width", "height", "file_kb", "md5"]
    manifest = manifest[columns].sort_values(["split", "label", "filename"]).reset_index(drop=True)
    manifest.to_csv(manifest_path, index=False, encoding="utf-8")
    excluded.to_csv(excluded_path, index=False, encoding="utf-8")
    return manifest, excluded


def split_summary(manifest: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Bảng số ảnh / số bệnh nhân / tỷ lệ theo nhãn × tập."""
    img = pd.crosstab(manifest["label"], manifest["split"]).reindex(index=classes, columns=list(SPLITS), fill_value=0)
    pat = (manifest.groupby(["label", "split"])["patient_id"].nunique().unstack(fill_value=0)
           .reindex(index=classes, columns=list(SPLITS), fill_value=0))
    out = pd.DataFrame(index=classes)
    for split in SPLITS:
        out[f"{split} (ảnh)"] = img[split]
        out[f"{split} (%)"] = (img[split] / img.sum(1) * 100).round(1)
        out[f"{split} (BN)"] = pat[split]
    out.loc["Tổng"] = [
        img[s].sum() if c.endswith("(ảnh)") else
        round(img[s].sum() / img.values.sum() * 100, 1) if c.endswith("(%)") else
        manifest.loc[manifest["split"] == s, "patient_id"].nunique()
        for c in out.columns for s in [c.split(" ")[0]]
    ]
    return out
