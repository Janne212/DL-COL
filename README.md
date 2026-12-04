# DL-COL — Phân loại ảnh lâm sàng khoang miệng (Normal / OPMD / OC)

Hướng dẫn cài môi trường CPU (Windows) / GPU (WSL2): xem [Instruction.md](Instruction.md).

Chạy thực nghiệm mô hình (12 mô hình × 3 seed, kết quả trong `checkpoints/`): xem [INSTRUCTION_MODELS.md](INSTRUCTION_MODELS.md).

Demo Gradio (mô hình tốt nhất + trực quan hoá quy trình dự đoán): `python demo/app.py`, xem [demo/README.md](demo/README.md).

## Sinh viên thực hiện
Họ và Tên: Phan Thị Thùy Trang

Gmail: phanthithuytrang2006a@gmail.com

## Kết quả thực nghiệm

Kết quả trên tập test, trung bình ± độ lệch chuẩn qua 3 seed (42, 43, 44). Mỗi seed có 342 ảnh test: 320 Normal, 19 OPMD, 3 OC.
Giá trị tốt nhất của mỗi cột được in đậm.

| Nhóm | Mô hình | Accuracy | F1 (macro) | AUC-ROC (macro) | Recall OPMD | Recall OC | Độ nhạy tổn thương | Độ đặc hiệu |
|---|---|---|---|---|---|---|---|---|
| Đặc trưng thủ công | HSV hist + Softmax | 0.896 ± 0.014 | 0.483 ± 0.058 | 0.839 ± 0.053 | 0.333 ± 0.061 | **0.333 ± 0.333** | 0.394 ± 0.139 | 0.934 ± 0.011 |
| | HSV hist + SVM | 0.896 ± 0.013 | 0.463 ± 0.058 | 0.777 ± 0.042 | 0.281 ± 0.080 | 0.222 ± 0.192 | 0.288 ± 0.105 | 0.939 ± 0.010 |
| | Lab moments + Softmax | 0.899 ± 0.012 | 0.448 ± 0.068 | 0.845 ± 0.056 | 0.263 ± 0.139 | 0.222 ± 0.192 | 0.303 ± 0.095 | 0.943 ± 0.008 |
| | Lab moments + SVM | 0.926 ± 0.004 | 0.358 ± 0.042 | 0.814 ± 0.044 | 0.018 ± 0.030 | 0.111 ± 0.192 | 0.045 ± 0.045 | 0.987 ± 0.005 |
| | HOG + Softmax | 0.704 ± 0.149 | 0.348 ± 0.049 | 0.661 ± 0.078 | 0.474 ± 0.053 | 0.000 ± 0.000 | 0.530 ± 0.069 | 0.724 ± 0.159 |
| | HOG + SVM | 0.726 ± 0.035 | 0.353 ± 0.028 | 0.613 ± 0.123 | 0.333 ± 0.030 | 0.222 ± 0.192 | 0.439 ± 0.026 | 0.754 ± 0.035 |
| | Kết hợp + Softmax | 0.731 ± 0.023 | 0.356 ± 0.015 | 0.699 ± 0.014 | 0.333 ± 0.061 | 0.222 ± 0.192 | 0.530 ± 0.105 | 0.759 ± 0.026 |
| | Kết hợp + SVM | 0.779 ± 0.034 | 0.367 ± 0.019 | 0.647 ± 0.056 | 0.368 ± 0.091 | 0.000 ± 0.000 | 0.515 ± 0.139 | 0.810 ± 0.039 |
| CNN tự thiết kế | OralCNN-S | 0.949 ± 0.002 | 0.534 ± 0.051 | 0.898 ± 0.041 | 0.404 ± 0.061 | 0.111 ± 0.192 | 0.364 ± 0.045 | **0.990 ± 0.004** |
| Transfer Learning | ConvNeXt-Tiny | 0.943 ± 0.020 | 0.505 ± 0.062 | 0.923 ± 0.063 | 0.474 ± 0.139 | 0.000 ± 0.000 | 0.424 ± 0.095 | 0.980 ± 0.014 |
| | **EfficientNet-B4** | **0.958 ± 0.016** | **0.693 ± 0.141** | 0.974 ± 0.010 | **0.667 ± 0.161** | **0.333 ± 0.333** | **0.636 ± 0.120** | 0.981 ± 0.008 |
| | DenseNet-121 | 0.949 ± 0.009 | 0.557 ± 0.102 | **0.975 ± 0.014** | 0.456 ± 0.061 | 0.111 ± 0.192 | 0.409 ± 0.079 | 0.986 ± 0.005 |

- *Độ nhạy tổn thương*: tỉ lệ ảnh OPMD/OC không bị đoán là Normal. *Độ đặc hiệu*: tỉ lệ ảnh Normal được đoán đúng.
- Accuracy không dùng để so sánh vì dữ liệu mất cân bằng nặng: luôn đoán Normal đã đạt 0.936. Chỉ số chính là F1 macro,
  AUC-ROC và độ nhạy tổn thương.
- Recall OC chỉ dựa trên 3 ảnh mỗi seed (mỗi ảnh = 0.333), nên độ lệch chuẩn rất lớn và cần đọc thận trọng.
- Các số trên dùng ngưỡng mặc định (argmax). Nếu chọn ngưỡng trên tập val để giữ độ đặc hiệu ≥ 90%, độ nhạy tổn thương trên test
  của EfficientNet-B4 và DenseNet-121 tăng lên 0.848.

Bảng đầy đủ (thêm balanced accuracy, precision, F1 weighted): [docs/tables/02_ket_qua_test.md](docs/tables/02_ket_qua_test.md).
Phân tích chi tiết (ma trận nhầm lẫn, mẫu sai, kiểm định thống kê): [notebooks/result_analysis.ipynb](notebooks/result_analysis.ipynb).

## Pipeline dữ liệu

```bash
python scripts/prepare_data.py              # chia tập 70:15:15 theo bệnh nhân + tiền xử lý
python scripts/prepare_data.py --overwrite  # làm lại từ đầu
```

Phân tích đầy đủ (thống kê, chia tập, tiền xử lý, tăng cường, tổng kết): [notebooks/dataset.ipynb](notebooks/dataset.ipynb).

| Đường dẫn | Nội dung |
|---|---|
| `data/raw/<Nhãn>/` | Ảnh gốc (không sửa) |
| `data/{train,val,test}/<Nhãn>/` | Bản sao ảnh gốc theo tập (70:15:15, theo bệnh nhân, phân tầng theo nhãn) |
| `data/splits.csv` | Manifest: tập, nhãn, mã bệnh nhân, MD5, kích thước |
| `data/excluded.csv` | 16 ảnh bị loại (trùng hệt giữa Normal và OPMD — xung đột nhãn) |
| `data/processed/<split>/<Nhãn>/` | Ảnh đã tiền xử lý: letterbox 512×512, PNG |
| `docs/figures/` | Hình cho báo cáo (200 dpi, theme teal) |
| `configs/data.yaml` | Mọi tham số: seed, tỷ lệ chia, tiền xử lý, tăng cường |
| `src/dlcol/` | `data_split.py`, `preprocessing.py`, `augmentation.py`, `theme.py` |

Tiền xử lý và tăng cường được thiết kế để **không làm mất đặc trưng vùng tổn thương** (màu, kết cấu, hình dạng):
không cắt / kéo giãn ảnh, không đổi hue / saturation, không blur, không cutout; tăng cường chỉ trên tập train.
