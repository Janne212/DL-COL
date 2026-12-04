# Hướng dẫn chạy thực nghiệm mô hình — DL-COL

Tài liệu này hướng dẫn chạy **toàn bộ thực nghiệm** trong mục *Phương pháp thực hiện* và
*Thiết kế thực nghiệm* của báo cáo: 3 nhóm phương pháp, **12 mô hình × 3 seed = 36 lần chạy**.
Toàn bộ lịch sử độ đo, kết quả cuối, dự đoán và **danh sách ảnh bị phân loại nhầm** của từng
mô hình trong từng lần chạy được ghi vào `checkpoints/` để vẽ biểu đồ thống kê so sánh.

> Cài môi trường CPU (Windows) / GPU (WSL2): xem [Instruction.md](Instruction.md).
> Chuẩn bị dữ liệu: xem [README.md](README.md).

---

## Mục lục

1. [Bắt đầu nhanh](#1-bắt-đầu-nhanh)
2. [Các mô hình được thực nghiệm](#2-các-mô-hình-được-thực-nghiệm)
3. [Thiết lập thực nghiệm (khớp với báo cáo)](#3-thiết-lập-thực-nghiệm-khớp-với-báo-cáo)
4. [Chuẩn bị trước khi chạy](#4-chuẩn-bị-trước-khi-chạy)
5. [Chạy thử nhanh (`--quick`)](#5-chạy-thử-nhanh---quick)
6. [Chạy toàn bộ thực nghiệm](#6-chạy-toàn-bộ-thực-nghiệm)
7. [Tham số dòng lệnh](#7-tham-số-dòng-lệnh)
8. [File cấu hình `configs/experiments.yaml`](#8-file-cấu-hình-configsexperimentsyaml)
9. [Kết quả trong `checkpoints/`](#9-kết-quả-trong-checkpoints)
10. [Tổng hợp kết quả và vẽ biểu đồ](#10-tổng-hợp-kết-quả-và-vẽ-biểu-đồ)
11. [Phân tích ảnh bị phân loại nhầm](#11-phân-tích-ảnh-bị-phân-loại-nhầm)
12. [Dùng lại mô hình đã huấn luyện (chuẩn bị demo Gradio)](#12-dùng-lại-mô-hình-đã-huấn-luyện-chuẩn-bị-demo-gradio)
13. [Thời gian chạy và tài nguyên](#13-thời-gian-chạy-và-tài-nguyên)
14. [Xử lý sự cố](#14-xử-lý-sự-cố)
15. [Các file code đã thêm](#15-các-file-code-đã-thêm)

---

## 1. Bắt đầu nhanh

**GPU — terminal Ubuntu 22.04 (WSL2), khuyến nghị cho lần chạy thật:**

```bash
cd /mnt/e/DL-COL
source ~/venvs/dl-col-gpu/bin/activate
python scripts/prepare_data.py                       # chỉ cần nếu chưa có data/processed/
python scripts/run_experiments.py --quick            # ~vài phút: kiểm tra pipeline chạy thông suốt
python scripts/run_experiments.py                    # TOÀN BỘ 36 lần chạy -> checkpoints/
python scripts/summarize_results.py                  # (tự chạy ở cuối lệnh trên) bảng + biểu đồ
```

**CPU — PowerShell tại `E:\DL-COL`** (đủ cho nhóm đặc trưng thủ công và OralCNN-S; transfer
learning trên CPU rất chậm):

```powershell
.\.venv\Scripts\Activate.ps1
python scripts\run_experiments.py --models handcrafted,cnn
```

Lệnh có thể **dừng bất cứ lúc nào** (Ctrl+C) rồi chạy lại: lần chạy đã xong được bỏ qua, lần
chạy dở được làm lại từ đầu.

---

## 2. Các mô hình được thực nghiệm

Liệt kê bằng `python scripts/run_experiments.py --list`.

| Nhóm (`--models`) | Tên mô hình | Mô hình | Mục trong báo cáo |
|---|---|---|---|
| `handcrafted` | `hsv_softmax` | Histogram HSV + Softmax Regression | Khai thác đặc trưng thủ công |
| | `hsv_svm` | Histogram HSV + SVM | |
| | `lab_softmax` | Moment màu Lab (9 số) + Softmax Regression | |
| | `lab_svm` | Moment màu Lab + SVM | |
| | `hog_softmax` | HOG + Softmax Regression | |
| | `hog_svm` | HOG + SVM | |
| | `combined_softmax` | HSV + Lab + HOG + Softmax Regression | |
| | `combined_svm` | HSV + Lab + HOG + SVM | |
| `cnn` | `oralcnn_s` | OralCNN-S (Bảng 2 — 299.123 tham số) | Mạng CNN huấn luyện từ đầu |
| `transfer` | `convnext_tiny` | ConvNeXt-Tiny (ImageNet) | Transfer Learning |
| | `efficientnet_b4` | EfficientNet-B4 (ImageNet) | |
| | `densenet121` | DenseNet-121 (ImageNet) | |

**Chi tiết cài đặt:**

- **Đặc trưng thủ công** (`src/dlcol/features.py`), tính trên ảnh 224×224:
  - *HSV*: histogram 3 chiều 16×4×4 = 256 bin (chuẩn hoá L1), chỉ tính trên vùng ảnh thật (bỏ
    viền đen letterbox để tỉ lệ khung hình của máy chụp không lọt vào đặc trưng).
  - *Lab*: 9 moment màu (trung bình, độ lệch chuẩn, căn bậc ba moment bậc 3 của L\*, a\*, b\*),
    cũng chỉ trên vùng ảnh thật.
  - *HOG*: ảnh xám, ô 16×16, khối 2×2 ô, 9 hướng, chuẩn hoá L2-Hys → 6.084 chiều. OpenCV 5 đã bỏ
    `cv2.HOGDescriptor` nên HOG được cài bằng NumPy (theo Dalal & Triggs).
  - *Kết hợp*: nối 3 vector trên (6.349 chiều).
- **Softmax Regression / SVM** (`src/dlcol/models.py`): chuẩn hoá z-score (mean/std học từ tập
  train, chặn trong [-5, 5]) → `Dense(3)`. Việc chặn cần thiết vì các bin HSV gần như rỗng ở tập
  train có độ lệch chuẩn ≈ 0 — không chặn thì giá trị ở val/test bị phóng đại hàng nghìn lần. Softmax Regression dùng softmax + cross-entropy; SVM là **SVM tuyến tính
  đa lớp** (hinge Crammer–Singer + L2), xác suất = softmax của điểm quyết định. Cả hai được huấn
  luyện bằng **cùng thiết lập** với mô hình học sâu (Adam, lr 0.001, batch 32, EarlyStopping) nên
  có lịch sử theo epoch để so sánh trên cùng biểu đồ.
- **OralCNN-S**: dựng bằng `src/oralcnn_s.py` (đúng Bảng 2: 5 khối Conv–BN–ReLU–MaxPool,
  Flatten, FC 64 + Dropout 0.3, Dense 3 softmax).
- **Transfer Learning**: backbone ImageNet (không có top) → GlobalAveragePooling → Dropout 0.3 →
  Dense(3, softmax). Mặc định **đóng băng backbone** và chỉ học phần head với lr 0.001 như thiết
  kế thực nghiệm. Có thể bật thêm giai đoạn tinh chỉnh (xem [mục 8](#8-file-cấu-hình-configsexperimentsyaml)).
- Mọi mô hình học sâu nhận ảnh có giá trị điểm ảnh gốc [0, 255] và **tự chuẩn hoá bên trong**
  (OralCNN-S: `Rescaling(1/255)` như Bảng 2; ConvNeXt/EfficientNet: lớp tiền xử lý có sẵn của
  Keras; DenseNet: chuẩn hoá mean/std ImageNet) → file `model.keras` dùng lại được ngay.

---

## 3. Thiết lập thực nghiệm (khớp với báo cáo)

| Thành phần | Giá trị | Ghi chú |
|---|---|---|
| Seed | 42, 43, 44 | Mỗi seed: chia lại tập + khởi tạo trọng số + thứ tự lấy mẫu/tăng cường |
| Chia tập | 70:15:15, theo **bệnh nhân**, phân tầng theo nhãn | Seed 42 trùng khớp `data/splits.csv` (Bảng 3); seed 43, 44 cho cùng số ảnh mỗi lớp nhưng khác ảnh. Lưu ở `checkpoints/splits/seed_<seed>.csv` |
| Đầu vào | 224×224×3, chuẩn hoá về [0, 1] | Ảnh letterbox 512 trong `data/processed/` được thu về 224 |
| Optimizer | Adam, learning rate 0.001 | Dùng chung cho mọi mô hình |
| Epoch / batch | tối đa 100 / 32 | |
| EarlyStopping | theo `val_loss`, patience 15, `restore_best_weights=True` | Trọng số tốt nhất được dùng để đánh giá và lưu |
| Cân bằng lớp (học sâu) | lấy mẫu ∝ √n_lớp + tăng cường an toàn cho tổn thương | `src/dlcol/augmentation.py`, `configs/data.yaml` (`augment.balance: sqrt`) |
| Cân bằng lớp (thủ công) | `class_weight` ∝ 1/√n_lớp | Cùng tác dụng kỳ vọng với bộ lấy mẫu √n |
| Độ đo | Accuracy, Precision, Recall, F1 (macro / weighted / từng lớp), AUC-ROC (OvR) | Thêm specificity từng lớp, *độ nhạy tổn thương* (OPMD/OC không bị đoán là Normal) |

---

## 4. Chuẩn bị trước khi chạy

1. **Kích hoạt môi trường** (xem [Instruction.md](Instruction.md)):
   - GPU: `source ~/venvs/dl-col-gpu/bin/activate`, kiểm tra `python scripts/check_env.py --quick`
     phải thấy GPU.
   - CPU: `.\.venv\Scripts\Activate.ps1`.
2. **Dữ liệu đã tiền xử lý**: cần `data/processed/manifest.csv` và ảnh trong `data/processed/`.
   Nếu chưa có: `python scripts/prepare_data.py`. Script thực nghiệm tự kiểm tra và báo lỗi nếu thiếu.
3. **Không cần cài thêm thư viện** — chỉ dùng TensorFlow/Keras, scikit-learn, OpenCV, pandas,
   matplotlib đã có trong `requirements*.txt`.
4. **Trọng số ImageNet** (~110 MB ConvNeXt-Tiny, ~70 MB EfficientNet-B4, ~30 MB DenseNet-121) được
   Keras tự tải ở lần chạy transfer đầu tiên vào `~/.keras/models/` (cần Internet một lần).

---

## 5. Chạy thử nhanh (`--quick`)

Nên chạy trước để chắc chắn mọi thứ thông suốt (khoảng vài phút trên CPU):

```bash
python scripts/run_experiments.py --quick                   # 12 mô hình × 3 seed, dữ liệu rất nhỏ
python scripts/run_experiments.py --quick --models cnn --seeds 42
```

Chế độ `--quick`: mỗi lớp chỉ lấy ≤ 24 ảnh train và ≤ 12 ảnh val/test, 2 epoch, patience 1,
transfer learning **không tải** trọng số ImageNet, kết quả ghi vào `checkpoints/_smoke/`
(không lẫn với kết quả thật). Kết quả `--quick` **không có ý nghĩa khoa học**; xoá thư mục
`checkpoints/_smoke/` sau khi kiểm tra xong.

---

## 6. Chạy toàn bộ thực nghiệm

### 6.1. Chạy tất cả (khuyến nghị: GPU trong WSL2)

```bash
cd /mnt/e/DL-COL
source ~/venvs/dl-col-gpu/bin/activate
python scripts/run_experiments.py
```

Thứ tự chạy: nhóm thủ công → OralCNN-S → ConvNeXt-Tiny → EfficientNet-B4 → DenseNet-121, mỗi
mô hình chạy đủ seed 42, 43, 44. Cuối lệnh tự gọi phần tổng hợp và in bảng kết quả test.

Chạy lâu nên để chạy nền và ghi log (đóng terminal vẫn chạy tiếp):

```bash
mkdir -p checkpoints
nohup python scripts/run_experiments.py > checkpoints/run_all.log 2>&1 &
tail -f checkpoints/run_all.log        # theo dõi; Ctrl+C chỉ thoát tail, không dừng huấn luyện
```

### 6.2. Chạy theo nhóm / mô hình / seed

```bash
python scripts/run_experiments.py --models handcrafted                 # nhóm 1 (8 mô hình)
python scripts/run_experiments.py --models cnn                         # nhóm 2
python scripts/run_experiments.py --models transfer                    # nhóm 3
python scripts/run_experiments.py --models densenet121,convnext_tiny   # chọn mô hình
python scripts/run_experiments.py --models oralcnn_s --seeds 42        # một lần chạy
```

Có thể chạy nhóm thủ công và OralCNN-S trên CPU (Windows), còn transfer trên GPU (WSL2) —
cả hai cùng ghi vào `checkpoints/` của cùng thư mục dự án. **Không** chạy hai lệnh cùng lúc cho
**cùng** một mô hình × seed.

### 6.3. Tiếp tục / chạy lại

- Lần chạy đã có `metrics.json` → **bỏ qua** (in `Đã có kết quả ... bỏ qua`).
- Lần chạy bị dừng giữa chừng (chưa có `metrics.json`) → làm lại từ đầu ở lần gọi sau.
- Chạy lại một mô hình đã xong: thêm `--overwrite`, vd.
  `python scripts/run_experiments.py --models hog_svm --overwrite`.
- Một lần chạy bị lỗi (vd. hết bộ nhớ GPU) **không làm dừng** cả loạt: lỗi được ghi vào
  `checkpoints/runs/<model>/seed_<seed>/error.txt`, cuối cùng in danh sách lần chạy lỗi. Muốn
  dừng ngay khi lỗi: `--stop-on-error`.

### 6.4. Các biến thể (ablation) tuỳ chọn

Kết quả mặc định khớp thiết kế trong báo cáo. Các biến thể dưới đây nên ghi vào **thư mục khác**
để không ghi đè kết quả chính:

```bash
# Transfer learning + tinh chỉnh backbone (giai đoạn 2, lr 1e-5)
python scripts/run_experiments.py --models transfer --finetune --output-dir checkpoints_finetune

# EfficientNet-B4 với kích thước gốc 380×380 (tốn bộ nhớ GPU hơn nhiều)
python scripts/run_experiments.py --models efficientnet_b4 --img-size 380 --output-dir checkpoints_380
```

---

## 7. Tham số dòng lệnh

`python scripts/run_experiments.py [tuỳ chọn]`

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--models` | `all` | `all`, tên nhóm (`handcrafted`, `cnn`, `transfer`) hoặc tên mô hình, phân tách bằng dấu phẩy |
| `--seeds` | `42,43,44` | Danh sách seed |
| `--epochs` | `100` | Số epoch tối đa |
| `--batch-size` | `32` | Batch size |
| `--patience` | `15` | Patience của EarlyStopping |
| `--img-size` | `224` | Kích thước ảnh đầu vào (cũng là kích thước ảnh để trích đặc trưng thủ công) |
| `--weights` | `imagenet` | `imagenet` hoặc `none` (khởi tạo ngẫu nhiên) cho transfer learning |
| `--finetune` | tắt | Bật giai đoạn tinh chỉnh backbone (transfer) |
| `--output-dir` | `checkpoints` | Thư mục ghi kết quả |
| `--overwrite` | tắt | Chạy lại cả lần chạy đã hoàn tất |
| `--quick` | tắt | Chạy thử nhanh (xem [mục 5](#5-chạy-thử-nhanh---quick)) |
| `--no-save-model` | tắt | Không lưu `model.keras` (tiết kiệm ~0,7 GB cho 36 lần chạy) |
| `--no-summary` / `--no-plots` | tắt | Không tổng hợp / tổng hợp nhưng không vẽ biểu đồ |
| `--deterministic` | tắt | Bật `tf.config.experimental.enable_op_determinism()` — tái lập tuyệt đối, chậm hơn |
| `--stop-on-error` | tắt | Dừng toàn bộ khi một lần chạy lỗi |
| `--verbose` | `2` | Keras: 0 im lặng, 1 thanh tiến trình, 2 một dòng mỗi epoch |
| `--config` / `--data-config` | `configs/experiments.yaml` / `configs/data.yaml` | File cấu hình |
| `--list` | | Liệt kê mô hình rồi thoát |

---

## 8. File cấu hình `configs/experiments.yaml`

Mọi siêu tham số nằm ở đây (dữ liệu, tiền xử lý, tăng cường vẫn ở `configs/data.yaml`):

| Khoá | Ý nghĩa |
|---|---|
| `seeds` | Danh sách seed |
| `train.*` | `img_size`, `batch_size`, `epochs`, `learning_rate`, `early_stopping` (monitor, patience, restore_best_weights) |
| `handcrafted.hsv_bins` | Số bin H × S × V của histogram HSV |
| `handcrafted.hog` | `cell`, `block`, `bins` của HOG |
| `handcrafted.l2` | Hệ số chính quy L2 của lớp tuyến tính (Softmax / SVM) |
| `handcrafted.zscore_clip` | Chặn z-score của đặc trưng trong [-c, c] (mặc định 5; 0 = tắt) |
| `handcrafted.balance` | `none` / `sqrt` / `full` — mức cân bằng lớp bằng `class_weight` |
| `cnn.use_bn`, `cnn.use_dropout` | Biến thể của OralCNN-S (mặc định đúng Bảng 2) |
| `transfer.weights` | `imagenet` / `none` |
| `transfer.freeze_backbone` | Đóng băng backbone ở giai đoạn 1 (mặc định `true`) |
| `transfer.head_dropout` | Dropout trước lớp Dense cuối |
| `transfer.finetune.*` | Giai đoạn 2 tuỳ chọn: `enabled`, `unfreeze_last_layers`, `learning_rate`, `epochs`, `patience`. BatchNorm luôn giữ đóng băng; nếu tinh chỉnh không làm `val_loss` tốt hơn thì giữ lại trọng số giai đoạn 1 |
| `transfer.img_size_override` | Kích thước ảnh riêng cho từng kiến trúc, vd. `efficientnet_b4: 380` |
| `groups` | Danh sách mô hình theo nhóm (cũng là thứ tự chạy và thứ tự trên biểu đồ) |
| `output.dir`, `output.save_model` | Thư mục kết quả, có lưu `model.keras` hay không |

> Đổi tham số đặc trưng thủ công (`hsv_bins`, `hog`, `img_size`) sẽ tự tạo file cache đặc trưng
> mới; nhớ dùng `--overwrite` hoặc `--output-dir` khác để không lẫn kết quả cũ.

---

## 9. Kết quả trong `checkpoints/`

```
checkpoints/
├── splits/
│   └── seed_42.csv, seed_43.csv, seed_44.csv     cách chia train/val/test của từng seed
├── features/
│   └── handcrafted_224px_<hash>.npz              cache đặc trưng thủ công (tính 1 lần cho mọi seed)
├── runs/
│   └── <model>/seed_<seed>/                      MỘT lần chạy (vd. runs/densenet121/seed_43/)
│       ├── config.json
│       ├── history.csv
│       ├── metrics.json
│       ├── confusion_matrix_val.csv, confusion_matrix_test.csv
│       ├── predictions_val.csv, predictions_test.csv
│       ├── misclassified_val.csv, misclassified_test.csv
│       ├── model.keras
│       └── error.txt                             chỉ có khi lần chạy bị lỗi
└── summary/                                      tổng hợp mọi lần chạy (mục 10)
```

### 9.1. `history.csv` — lịch sử độ đo theo epoch

Ghi **ngay sau mỗi epoch** (lần chạy bị dừng vẫn còn lịch sử). Mỗi dòng một epoch:

| Cột | Ý nghĩa |
|---|---|
| `epoch`, `stage` | Số epoch (đếm từ 1); `train` hoặc `finetune` (giai đoạn tinh chỉnh) |
| `loss`, `accuracy` | Loss / accuracy trên các batch huấn luyện (đã tăng cường + cân bằng lớp). SVM: hinge loss |
| `val_loss`, `val_accuracy` | Loss / accuracy trên tập val (Keras) — `val_loss` là đại lượng EarlyStopping theo dõi |
| `val_macro_precision`, `val_macro_recall`, `val_macro_f1`, `val_weighted_f1` | Độ đo macro / weighted trên val |
| `val_balanced_accuracy`, `val_auc_macro`, `val_lesion_sensitivity` | Balanced accuracy, AUC-ROC macro (OvR), độ nhạy tổn thương |
| `val_precision_<lớp>`, `val_recall_<lớp>`, `val_f1_<lớp>` | Từng lớp Normal / OPMD / OC |
| `lr`, `epoch_time_s` | Learning rate, thời gian của epoch (giây) |

### 9.2. `metrics.json` — kết quả cuối (trọng số tốt nhất)

File này được ghi **cuối cùng**, là dấu hiệu lần chạy đã hoàn tất. Gồm:

- Thông tin chung: `model`, `display`, `group`, `seed`, `best_epoch`, `best_val_loss`,
  `epochs_trained`, `stopped_early`, `train_time_s`, `n_params`, `n_trainable_params`, `finetune`.
- `val` và `test`: `accuracy`, `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`,
  `weighted_precision`, `weighted_recall`, `weighted_f1`, `auc_macro`, `lesion_sensitivity`,
  `lesion_specificity`, và với từng lớp `precision_<lớp>`, `recall_<lớp>`, `f1_<lớp>`,
  `specificity_<lớp>`, `auc_<lớp>`, `support_<lớp>`; `confusion_matrix` (hàng = nhãn thật,
  cột = nhãn dự đoán, thứ tự Normal, OPMD, OC).

> Tập val/test chỉ có **3 ảnh OC**: recall/F1/AUC của OC có phương sai rất lớn giữa các seed —
> luôn báo cáo kèm độ lệch chuẩn và đọc cùng ma trận nhầm lẫn.

### 9.3. `config.json`

Toàn bộ siêu tham số đã dùng, `class_weight` (nhóm thủ công), số chiều đặc trưng hoặc kích thước
ảnh, số ảnh mỗi lớp ở từng tập (`split_counts`), số tham số, phiên bản Python/TensorFlow/Keras và
GPU — đủ để tái lập và ghi vào báo cáo.

### 9.4. `predictions_*.csv` và `misclassified_*.csv`

`predictions_{val,test}.csv` có **mọi ảnh** của tập; `misclassified_{val,test}.csv` chỉ gồm
**ảnh bị phân loại nhầm**, sắp theo mức nghiêm trọng (bỏ sót tổn thương trước, rồi độ tự tin
giảm dần). Cột:

| Cột | Ý nghĩa |
|---|---|
| `filename` | **Tên file ảnh gốc** (trong `data/raw/<nhãn>/`) |
| `patient_id` | Mã bệnh nhân |
| `label`, `pred` | Nhãn thật, nhãn dự đoán |
| `correct` | Đúng / sai |
| `prob_Normal`, `prob_OPMD`, `prob_OC` | Xác suất từng lớp |
| `confidence`, `prob_true` | Xác suất của lớp dự đoán, xác suất của lớp đúng |
| `error_type` | Kiểu nhầm, vd. `OPMD→Normal` |
| `missed_lesion` | `True` nếu ảnh OPMD/OC bị đoán là Normal (lỗi nguy hiểm nhất khi sàng lọc) |
| `processed_path`, `source_path` | Đường dẫn ảnh đã tiền xử lý / ảnh gốc (tính từ thư mục dự án) |

> Thư mục con trong `processed_path` (`data/processed/train|val|test/...`) là cách chia của
> `prepare_data.py` (= seed 42), **không** phải tập của lần chạy hiện tại. Tập thật của mỗi seed
> nằm ở `checkpoints/splits/seed_<seed>.csv` (cột `split`); file `predictions_test.csv` luôn chỉ
> chứa ảnh thuộc tập test của đúng seed đó.

---

## 10. Tổng hợp kết quả và vẽ biểu đồ

`run_experiments.py` tự tổng hợp khi chạy xong. Có thể tổng hợp lại bất cứ lúc nào (kể cả khi mới
xong một phần), **không cần TensorFlow**:

```bash
python scripts/summarize_results.py                                   # checkpoints/summary/
python scripts/summarize_results.py --output-dir checkpoints/_smoke   # kết quả chạy thử
python scripts/summarize_results.py --no-plots                        # chỉ bảng
```

| File trong `checkpoints/summary/` | Nội dung |
|---|---|
| `runs_test.csv`, `runs_val.csv` | 1 dòng / (mô hình, seed), mọi độ đo cuối |
| `summary_test.csv`, `summary_val.csv` | 1 dòng / mô hình: `<độ đo>_mean`, `<độ đo>_std` qua các seed |
| `summary_test.md` | Bảng Markdown mean ± std các độ đo chính — dán thẳng vào báo cáo |
| `histories.csv` | Gộp `history.csv` của mọi lần chạy (thêm cột `model`, `display`, `group`, `seed`) |
| `confusion_matrices.csv` | Ma trận nhầm lẫn dạng dài: `model, seed, split, true, pred, count` |
| `misclassified_test_all.csv`, `misclassified_val_all.csv` | Gộp mọi ảnh bị nhầm của mọi mô hình × seed |
| `hard_images_test.csv` | Mỗi ảnh test bị nhầm ít nhất một lần: số lần được đánh giá, số lần nhầm, tỉ lệ nhầm, số mô hình nhầm, nhãn sai hay gặp, danh sách mô hình nhầm |
| `figures/01_test_metrics.png` | F1 macro, AUC, Recall OPMD, Recall OC trên test — thanh = trung bình, gạch = ±1 std, chấm = từng seed |
| `figures/02_learning_curves_loss.png` | Loss train/val theo epoch của từng mô hình (mỗi đường một seed) |
| `figures/03_val_macro_f1.png` | F1 macro trên val theo epoch (mỗi màu một seed) |
| `figures/04_confusion_matrices.png` | Ma trận nhầm lẫn test cộng dồn các seed (số ảnh + % theo hàng) |

### Tự vẽ biểu đồ khác từ dữ liệu đã lưu

```python
import pandas as pd
import matplotlib.pyplot as plt
import sys; sys.path.insert(0, "src")
from dlcol import theme
theme.apply_theme()

hist = pd.read_csv("checkpoints/summary/histories.csv")
# Recall OC trên val theo epoch của các mô hình transfer, trung bình 3 seed
sub = hist[hist["group"] == "transfer"]
curve = sub.groupby(["display", "epoch"])["val_recall_OC"].mean().unstack(0)
curve.plot(title="Recall OC trên val (trung bình 3 seed)"); plt.show()

runs = pd.read_csv("checkpoints/summary/runs_test.csv")
# So sánh 4 cách trích đặc trưng × 2 bộ phân loại (macro-F1 trung bình)
hc = runs[runs["group"] == "handcrafted"].copy()
hc[["feature", "clf"]] = hc["model"].str.rsplit("_", n=1, expand=True)
print(hc.pivot_table(index="feature", columns="clf", values="macro_f1", aggfunc=["mean", "std"]))
```

ROC từng lớp: lấy từ `predictions_test.csv` (cột `label` và `prob_<lớp>`) với
`sklearn.metrics.roc_curve(label == "OC", prob_OC)`.

---

## 11. Phân tích ảnh bị phân loại nhầm

```python
import pandas as pd
mis = pd.read_csv("checkpoints/summary/misclassified_test_all.csv")
print(mis.groupby(["display", "error_type"]).size().unstack(fill_value=0))   # kiểu nhầm theo mô hình
print(mis[mis["missed_lesion"]].groupby("display").size())                    # số ca bỏ sót tổn thương

hard = pd.read_csv("checkpoints/summary/hard_images_test.csv")
print(hard.head(20)[["filename", "label", "most_common_wrong_pred", "wrong_rate", "n_models_wrong"]])
```

Xem nhanh ảnh bị nhầm của một lần chạy:

```python
import matplotlib.pyplot as plt
from PIL import Image
mis = pd.read_csv("checkpoints/runs/densenet121/seed_42/misclassified_test.csv").head(8)
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, r in zip(axes.flat, mis.itertuples()):
    ax.imshow(Image.open(r.processed_path)); ax.axis("off")
    ax.set_title(f"{r.filename}\n{r.label}→{r.pred} ({r.confidence:.2f})", fontsize=9)
plt.show()
```

Lưu ý: mỗi seed có tập test khác nhau, nên một ảnh chỉ xuất hiện trong test ở một số seed —
`hard_images_test.csv` đã tính tỉ lệ nhầm trên đúng số lần ảnh đó được đánh giá (`n_evaluated`).

---

## 12. Dùng lại mô hình đã huấn luyện (chuẩn bị demo Gradio)

Mô hình học sâu nhận ảnh 224×224 RGB **giá trị [0, 255]** (đã letterbox như `data/processed/`):

```python
import sys; sys.path.insert(0, "src")
import numpy as np, keras
from dlcol.preprocessing import preprocess_image          # letterbox 512 như lúc huấn luyện
from dlcol import load_config
import cv2

cfg = load_config()
model = keras.models.load_model("checkpoints/runs/densenet121/seed_42/model.keras")
image, box = preprocess_image("duong_dan_anh.jpg", cfg["preprocess"])    # RGB uint8 512×512
x = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA).astype("float32")[None]
proba = model.predict(x)[0]                               # [p_Normal, p_OPMD, p_OC]
print(dict(zip(cfg["classes"], proba.round(3))))
```

Mô hình đặc trưng thủ công nhận vector đặc trưng; với SVM cần `import dlcol.models` trước khi
`load_model` (để Keras biết hàm `multiclass_hinge`) và lấy softmax của đầu ra:

```python
import dlcol.models as M
from dlcol.features import extract_features, content_mask, feature_matrix
import json
run = "checkpoints/runs/combined_svm/seed_42"
params = json.load(open(f"{run}/config.json", encoding="utf-8"))["feature_params"]
model = keras.models.load_model(f"{run}/model.keras")
img224 = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
h, w = box["h"], box["w"]                                  # kích thước vùng ảnh thật trong ảnh 512
feats = extract_features(img224, content_mask(h, w, 224), params)
x = feature_matrix({k: v[None] for k, v in feats.items()}, "combined")
proba = M.to_probabilities(model.predict(x), M.model_spec("combined_svm"))[0]
```

---

## 13. Thời gian chạy và tài nguyên

Ước lượng thô (RTX 4060 Laptop 8 GB; thời gian thực tế phụ thuộc số epoch trước khi EarlyStopping dừng):

| Phần | Ước lượng | Ghi chú |
|---|---|---|
| Trích đặc trưng thủ công | 1–2 phút (một lần) | Lưu cache `checkpoints/features/` |
| 8 mô hình thủ công × 3 seed | vài phút | Chạy tốt trên CPU |
| OralCNN-S × 3 seed | vài phút – vài chục phút | GPU; CPU chậm hơn nhiều |
| Mỗi mô hình transfer × 3 seed | vài chục phút – vài giờ | GPU; backbone vẫn chạy forward mỗi batch do tăng cường on-the-fly |

- **RAM**: ảnh đã giải mã được cache trong bộ nhớ (~1,4 GB ở 224×224 cho train+val+test).
- **Ổ đĩa**: `model.keras` ~0,7 GB tổng cho 36 lần chạy (ConvNeXt-Tiny ~110 MB/lần). Dùng
  `--no-save-model` nếu không cần lưu mô hình.
- **WSL2**: đọc ảnh từ `/mnt/e` chậm hơn ổ Linux; mỗi lần chạy chỉ đọc ảnh một lần (epoch đầu)
  rồi dùng cache trong RAM nên ảnh hưởng không lớn.

---

## 14. Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| `Không thấy .../manifest.csv` hoặc `Thiếu ... ảnh đã tiền xử lý` | Chạy `python scripts/prepare_data.py` |
| `TensorFlow ... — CPU (không thấy GPU)` trong WSL | Kích hoạt venv bằng `source ~/venvs/dl-col-gpu/bin/activate` (cần `LD_LIBRARY_PATH`), xem mục 4 & 8 của [Instruction.md](Instruction.md) |
| `ResourceExhaustedError` / OOM GPU | Đóng các tiến trình khác dùng GPU; đảm bảo không chạy 2 lệnh song song; nếu vẫn lỗi với EfficientNet-B4 ở 380 px thì dùng 224 px hoặc `--batch-size 16` (ghi rõ trong báo cáo nếu đổi) |
| Lỗi tải trọng số ImageNet (`URL fetch failure`) | Kiểm tra Internet/proxy; hoặc tải thủ công file `*_notop.h5` vào `~/.keras/models/` |
| `UnicodeEncodeError` khi in tiếng Việt | Các script đã tự cấu hình UTF-8; nếu dùng code riêng, chạy `$env:PYTHONIOENCODING="utf-8"` (PowerShell) trước |
| Kết quả hai lần chạy cùng seed khác nhau chút ít | Bình thường trên GPU (phép toán không tất định). Cần giống hệt: `--deterministic` (chậm hơn) |
| Một lần chạy lỗi | Xem `checkpoints/runs/<model>/seed_<seed>/error.txt`, sửa rồi chạy lại cùng lệnh (chỉ lần lỗi được chạy lại) |
| Muốn xoá kết quả một mô hình | Xoá thư mục `checkpoints/runs/<model>/` rồi chạy `python scripts/summarize_results.py` |

---

## 15. Các file code đã thêm

| File | Vai trò |
|---|---|
| `configs/experiments.yaml` | Cấu hình thực nghiệm (seed, thiết lập huấn luyện, đặc trưng, transfer, danh sách mô hình) |
| `src/dlcol/features.py` | Trích đặc trưng HSV / Lab / HOG + cache |
| `src/dlcol/models.py` | Định nghĩa 12 mô hình, hinge loss SVM, mở băng backbone |
| `src/dlcol/metrics.py` | Độ đo, callback ghi lịch sử theo epoch, bảng dự đoán / ảnh nhầm |
| `src/dlcol/experiment.py` | Chạy một lần (mô hình × seed): chia tập theo seed, huấn luyện, đánh giá, lưu kết quả |
| `src/dlcol/results.py` | Tổng hợp mọi lần chạy -> `checkpoints/summary/` |
| `src/dlcol/plots.py` | Biểu đồ so sánh (theme của dự án) |
| `scripts/run_experiments.py` | Dòng lệnh chạy thực nghiệm |
| `scripts/summarize_results.py` | Dòng lệnh tổng hợp + vẽ biểu đồ |

`src/oralcnn_s.py` (OralCNN-S) được dùng lại nguyên trạng.
