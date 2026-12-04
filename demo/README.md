# Demo Gradio — phân loại tổn thương khoang miệng

Tải một ảnh lâm sàng lên → demo trả về nhãn **Normal / OPMD / OC** kèm % xác suất (softmax) và
trực quan hoá từng bước dự đoán: ảnh gốc → letterbox 512 → đầu vào 224 → bản đồ đặc trưng →
xác suất softmax → Grad-CAM (vùng ảnh mô hình dựa vào) chiếu về ảnh gốc.

## Chạy

Cần chạy xong thực nghiệm trước (`python scripts/run_experiments.py`, xem `INSTRUCTION_MODELS.md`).
Tại thư mục gốc dự án, đã kích hoạt môi trường:

```bash
pip install "gradio>=6"          # chỉ lần đầu (đã có trong requirements.txt)
python demo/app.py               # mở http://127.0.0.1:7860
```

| Tham số | Ý nghĩa |
|---|---|
| `--run efficientnet_b4/seed_42` | Chỉ định mô hình (hoặc chỉ tên mô hình -> tự chọn seed) |
| `--metric macro_f1` | Độ đo để chọn mô hình tốt nhất (`auc_macro`, `lesion_sensitivity`, `accuracy`, ...) |
| `--split test` | Tập dùng để xếp hạng (`test` hoặc `val`) |
| `--checkpoints checkpoints` | Thư mục kết quả thực nghiệm |
| `--host 0.0.0.0 --port 7860` | Cho máy khác trong mạng LAN truy cập / đổi cổng |
| `--share` | Tạo link công khai tạm thời của Gradio (ảnh tải lên sẽ đi qua máy chủ Gradio) |

## Chọn mô hình tốt nhất

1. Với mỗi mô hình, lấy trung bình `--metric` trên `--split` qua các seed (mặc định F1 macro trên test).
2. Chọn mô hình có giá trị cao nhất (hoà thì xét độ nhạy tổn thương, rồi AUC).
3. Trong mô hình đó, dùng `model.keras` của seed có **F1 macro trên val** cao nhất (không dùng test để chọn seed).

Với kết quả hiện tại: **EfficientNet-B4, seed 42** (F1 macro test trung bình 0,693 ± 0,141).
Bảng xếp hạng đầy đủ nằm ở mục 03 của giao diện. Ảnh mẫu lấy từ tập test của đúng seed đó.

## File

| File | Vai trò |
|---|---|
| `app.py` | Giao diện Gradio, dòng lệnh |
| `predictor.py` | Chọn mô hình, quy trình dự đoán, Grad-CAM, bản đồ đặc trưng, minh hoạ HOG/màu (mô hình thủ công) |
| `style.css` | Màu và kiểu chữ theo slide thuyết trình (navy #0B1F4B, xanh #1F5FBF, #8CCFFF, Montserrat) |

Kết quả chỉ hỗ trợ sàng lọc, không thay thế chẩn đoán và sinh thiết của bác sĩ.
