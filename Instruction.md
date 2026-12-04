# Hướng dẫn môi trường Python — dự án DL-COL

Dự án có **hai môi trường Python** dùng chung một bộ code và cùng phiên bản thư viện:

| | Môi trường **CPU** | Môi trường **GPU** |
|---|---|---|
| Chạy trên | Windows (native) | WSL2 — Ubuntu 22.04 |
| Vị trí venv | `E:\DL-COL\.venv` | `~/venvs/dl-col-gpu` (trên ổ Linux của WSL) |
| Python | 3.11 | 3.11 |
| TensorFlow | 2.21.0 (chỉ CPU) | 2.21.0 + CUDA 12 / cuDNN 9 (cài qua pip) |
| Jupyter kernel | `Python (DL-COL CPU)` | `Python (DL-COL GPU - WSL2)` |
| Script cài đặt | `scripts\setup_cpu.ps1` | `scripts/setup_gpu_wsl.sh` |
| Dùng khi | EDA, tiền xử lý, viết/sửa code, thử nhanh | Huấn luyện mô hình, tăng cường dữ liệu số lượng lớn |

> **Vì sao GPU phải chạy qua WSL2?** Từ phiên bản 2.11, TensorFlow **không còn hỗ trợ GPU trên
> Windows native**. Cách chính thức để dùng GPU NVIDIA với TensorFlow trên Windows là chạy trong
> WSL2. Trong WSL2, GPU được dùng thông qua driver NVIDIA của **Windows** — không cần (và **không
> được**) cài driver NVIDIA cho Linux bên trong Ubuntu.

---

## Mục lục

1. [Bắt đầu nhanh](#1-bắt-đầu-nhanh)
2. [Các file đã thêm vào dự án](#2-các-file-đã-thêm-vào-dự-án)
3. [Môi trường CPU (Windows)](#3-môi-trường-cpu-windows)
4. [Môi trường GPU (WSL2 Ubuntu 22.04)](#4-môi-trường-gpu-wsl2-ubuntu-2204)
5. [Kiểm tra môi trường — `check_env.py`](#5-kiểm-tra-môi-trường--check_envpy)
6. [Viết code chạy được trên cả CPU và GPU](#6-viết-code-chạy-được-trên-cả-cpu-và-gpu)
7. [Quản lý thư viện](#7-quản-lý-thư-viện)
8. [Xử lý sự cố](#8-xử-lý-sự-cố)
9. [Bảng lệnh tóm tắt](#9-bảng-lệnh-tóm-tắt)

---

## 1. Bắt đầu nhanh

> ✅ **Trên máy này cả hai môi trường đã được tạo và kiểm thử xong** (03/12/2026). Chỉ cần làm
> bước *kích hoạt* bên dưới; bước *setup* dùng khi cài lại, cập nhật thư viện hoặc cài trên máy khác.

**CPU — mở PowerShell tại `E:\DL-COL`:**

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_cpu.ps1   # chỉ chạy lần đầu
.\.venv\Scripts\Activate.ps1                                      # mỗi lần làm việc
python scripts\check_env.py
```

**GPU — mở terminal Ubuntu 22.04 (gõ `wsl -d Ubuntu-22.04` trong PowerShell, hoặc mở app "Ubuntu 22.04"):**

```bash
cd /mnt/e/DL-COL
bash scripts/setup_gpu_wsl.sh               # chỉ chạy lần đầu
source ~/venvs/dl-col-gpu/bin/activate      # mỗi lần làm việc
python scripts/check_env.py --require-gpu
```

Cả hai script đều **chạy lại được nhiều lần an toàn**: lần sau chỉ cài bổ sung / cập nhật cho khớp
với các file `requirements*.txt`.

---

## 2. Các file đã thêm vào dự án

```
DL-COL/
├── requirements.txt          # thư viện DÙNG CHUNG (numpy, pandas, opencv, sklearn, jupyter, ...)
├── requirements-cpu.txt      # = requirements.txt + tensorflow==2.21.0            (Windows/CPU)
├── requirements-gpu.txt      # = requirements.txt + tensorflow[and-cuda]==2.21.0  (WSL2/GPU)
├── requirements-lock-cpu.txt # phiên bản CHÍNH XÁC đã kiểm thử của môi trường CPU (pip freeze)
├── requirements-lock-gpu.txt # phiên bản CHÍNH XÁC đã kiểm thử của môi trường GPU (pip freeze)
├── scripts/
│   ├── setup_cpu.ps1         # tạo môi trường CPU trên Windows
│   ├── setup_gpu_wsl.sh      # tạo môi trường GPU trong WSL2 Ubuntu 22.04
│   └── check_env.py          # kiểm tra môi trường (thư viện, TensorFlow, GPU, train thử)
├── .gitattributes            # giữ file .sh ở dạng LF (tránh lỗi $'\r' trong WSL)
├── .gitignore                # bỏ qua .venv/, __pycache__/, .ipynb_checkpoints/
└── Instruction.md            # tài liệu này
```

Đường dẫn của cùng một thư mục dự án nhìn từ hai phía:

| Windows | WSL2 (Ubuntu) |
|---|---|
| `E:\DL-COL` | `/mnt/e/DL-COL` |
| `E:\DL-COL\data\raw` | `/mnt/e/DL-COL/data/raw` |

Ngược lại, từ Windows có thể mở thư mục nhà của Ubuntu tại `\\wsl$\Ubuntu-22.04\home\<tên-user>`.

---

## 3. Môi trường CPU (Windows)

### 3.1. Yêu cầu

- Windows 10/11 64-bit.
- **Python 3.11** cài trên Windows, gọi được bằng Python Launcher: `py -3.11 --version`.
  Nếu chưa có: `winget install -e --id Python.Python.3.11` rồi mở lại terminal.
  > Lưu ý: máy có thể có nhiều bản Python (vd. 3.14). TensorFlow 2.21 chỉ hỗ trợ Python
  > 3.10–3.13, nên script luôn chọn đích danh **3.11** qua `py -3.11`.

### 3.2. Tạo môi trường

Mở PowerShell (hoặc terminal trong VS Code) tại thư mục dự án:

```powershell
cd E:\DL-COL
powershell -ExecutionPolicy Bypass -File scripts\setup_cpu.ps1
```

Script sẽ lần lượt:

1. Tìm Python 3.11 qua `py -3.11`.
2. Tạo virtualenv tại `E:\DL-COL\.venv` (nếu đã có thì dùng lại).
3. Nâng cấp `pip`, cài `requirements-cpu.txt`.
4. Đăng ký Jupyter kernel **`Python (DL-COL CPU)`**.
5. Chạy `scripts\check_env.py` — cuối cùng in ra `SẴN SÀNG — TensorFlow chạy bằng CPU.`

Tham số tuỳ chọn:

| Tham số | Ý nghĩa |
|---|---|
| `-Recreate` | Xoá `.venv` cũ và tạo lại từ đầu |
| `-PythonVersion 3.12` | Dùng phiên bản Python khác (mặc định `3.11`) |
| `-VenvDir .venv-cpu` | Đổi tên/vị trí thư mục venv (tính từ thư mục dự án) |
| `-NoKernel` | Không đăng ký Jupyter kernel |
| `-SkipCheck` | Bỏ qua bước chạy `check_env.py` |

### 3.3. Sử dụng hằng ngày

```powershell
cd E:\DL-COL
.\.venv\Scripts\Activate.ps1      # đầu dòng lệnh sẽ hiện (.venv)
python scripts\prepare_data.py    # chia tập + tiền xử lý dữ liệu
jupyter lab                        # mở JupyterLab trên trình duyệt (tuỳ chọn)
deactivate                         # thoát môi trường
```

- Nếu `Activate.ps1` báo *"running scripts is disabled on this system"*, chạy một lần:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (xem [mục 8](#8-xử-lý-sự-cố)).
- Dùng **Command Prompt (cmd)** thì kích hoạt bằng `.venv\Scripts\activate.bat`.
- Không muốn kích hoạt? Gọi thẳng interpreter: `.\.venv\Scripts\python.exe scripts\check_env.py`.

### 3.4. Dùng trong VS Code (Windows)

1. Cài extension **Python** và **Jupyter** (của Microsoft).
2. `File → Open Folder…` → chọn `E:\DL-COL`.
3. `Ctrl+Shift+P` → **Python: Select Interpreter** → chọn `.\.venv\Scripts\python.exe`.
   Terminal mới mở trong VS Code sẽ tự kích hoạt `.venv`.
4. Với notebook (`notebooks/*.ipynb`): bấm **Select Kernel** (góc trên bên phải) →
   **Jupyter Kernel…** → **Python (DL-COL CPU)** (hoặc **Python Environments…** → `.venv`).

---

## 4. Môi trường GPU (WSL2 Ubuntu 22.04)

### 4.1. Chuẩn bị (chỉ làm một lần cho mỗi máy)

> Máy hiện tại **đã có sẵn** WSL2 + Ubuntu 22.04 + Python 3.11 + driver NVIDIA 560.94
> (GPU RTX 4060 Laptop 8 GB) — có thể bỏ qua sang [mục 4.2](#42-tạo-môi-trường). Các bước dưới đây
> dành cho máy mới / máy của thành viên khác trong nhóm.

**Bước 1 — Driver NVIDIA trên Windows.** Cài driver mới nhất (Game Ready hoặc Studio) từ
<https://www.nvidia.com/Download/index.aspx>. Kiểm tra trong PowerShell: `nvidia-smi`.

**Bước 2 — Cài WSL2 và Ubuntu 22.04** (PowerShell chạy bằng quyền Administrator):

```powershell
wsl --install -d Ubuntu-22.04     # cài WSL2 + Ubuntu 22.04, khởi động lại máy nếu được yêu cầu
wsl --set-default Ubuntu-22.04
wsl --update                       # cập nhật nhân WSL (cần cho GPU)
wsl -l -v                          # cột VERSION phải là 2
```

Lần đầu mở Ubuntu sẽ được yêu cầu tạo **username/password** Linux (password dùng cho `sudo`).

**Bước 3 — Kiểm tra GPU từ bên trong Ubuntu:**

```bash
nvidia-smi        # phải thấy tên GPU. Nếu lỗi: xem mục 8
```

> ⚠️ **Không** chạy `sudo apt install nvidia-driver-*` hay cài CUDA Toolkit bằng `apt` trong WSL —
> sẽ ghi đè thư viện driver mà Windows cung cấp và làm hỏng GPU trong WSL. CUDA/cuDNN được
> TensorFlow cài sẵn dưới dạng gói pip (`tensorflow[and-cuda]`).

**Bước 4 — Cài Python 3.11** (Ubuntu 22.04 mặc định chỉ có 3.10):

```bash
sudo apt update && sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3.11-dev
python3.11 --version
```

> Không muốn cài 3.11? Có thể dùng Python 3.10 có sẵn:
> `PYTHON_BIN=python3.10 bash scripts/setup_gpu_wsl.sh` (TensorFlow 2.21 vẫn hỗ trợ 3.10).

### 4.2. Tạo môi trường

Mở terminal Ubuntu (gõ `wsl -d Ubuntu-22.04` trong PowerShell, mở app *Ubuntu 22.04*, hoặc
terminal của VS Code khi đang ở chế độ WSL):

```bash
cd /mnt/e/DL-COL
bash scripts/setup_gpu_wsl.sh
```

Script sẽ lần lượt:

1. Kiểm tra đang ở WSL2, Ubuntu 22.04, `nvidia-smi` hoạt động, có Python 3.11 + `venv`.
2. Tạo virtualenv tại **`~/venvs/dl-col-gpu`** (nếu đã có thì dùng lại).
3. Cài `requirements-gpu.txt` — lần đầu tải khoảng 3 GB (TensorFlow + CUDA + cuDNN), mất 5–15 phút.
4. **Vá file `~/venvs/dl-col-gpu/bin/activate`** để thêm `LD_LIBRARY_PATH` trỏ tới các thư viện
   CUDA (xem giải thích bên dưới). `deactivate` sẽ khôi phục lại giá trị cũ.
5. Đăng ký Jupyter kernel **`Python (DL-COL GPU - WSL2)`** (có sẵn `LD_LIBRARY_PATH` trong kernel).
6. Chạy `check_env.py --require-gpu` — cuối cùng in ra `SẴN SÀNG — TensorFlow chạy bằng GPU.`

Tham số / biến môi trường tuỳ chọn:

| Tuỳ chọn | Ý nghĩa |
|---|---|
| `--recreate` | Xoá venv cũ và tạo lại từ đầu |
| `--no-kernel` | Không đăng ký Jupyter kernel |
| `--skip-check` | Bỏ qua bước kiểm tra |
| `PYTHON_BIN=python3.10` | Dùng interpreter khác (mặc định `python3.11`) |
| `VENV_DIR=~/venvs/ten-khac` | Đổi vị trí venv (mặc định `~/venvs/dl-col-gpu`) |

Ví dụ: `PYTHON_BIN=python3.10 bash scripts/setup_gpu_wsl.sh --recreate`

> **Vì sao venv nằm ở `~/venvs/…` chứ không nằm trong `/mnt/e/DL-COL`?** Ổ Windows (`/mnt/e`)
> được WSL truy cập qua giao thức mạng 9P nên đọc hàng nghìn file nhỏ của thư viện rất chậm
> (`import tensorflow` có thể mất cả phút). Đặt venv trên ổ Linux của WSL nhanh hơn nhiều, và cũng
> tránh đụng với `.venv` của Windows.

> **Vì sao cần `LD_LIBRARY_PATH`?** TensorFlow bản pip không tự tìm được một vài thư viện CUDA
> mà chính nó cài (cụ thể là `libcusolver.so.11`). Khi thiếu, TensorFlow chỉ in cảnh báo
> *"Cannot dlopen some GPU libraries… Skipping registering GPU devices"* rồi **lặng lẽ chạy bằng
> CPU**. Script đã xử lý việc này tự động qua `activate` và kernel Jupyter — vì vậy **luôn kích hoạt
> venv bằng `source …/activate`** hoặc chọn đúng kernel `Python (DL-COL GPU - WSL2)`.

### 4.3. Sử dụng hằng ngày

```bash
cd /mnt/e/DL-COL
source ~/venvs/dl-col-gpu/bin/activate     # đầu dòng lệnh hiện (dl-col-gpu)
python scripts/check_env.py --quick        # (tuỳ chọn) xác nhận thấy GPU
python scripts/prepare_data.py             # chia tập + tiền xử lý dữ liệu
deactivate                                 # thoát môi trường
```

> ⚠️ Đừng gọi thẳng `~/venvs/dl-col-gpu/bin/python script.py` khi **chưa** kích hoạt venv: cách
> này bỏ qua `activate` nên thiếu `LD_LIBRARY_PATH` và TensorFlow sẽ **không thấy GPU** (đã kiểm
> chứng trên máy này). Luôn `source …/activate` trước, hoặc dùng kernel Jupyter đã đăng ký.

Mẹo: thêm alias vào `~/.bashrc` để kích hoạt nhanh:

```bash
echo "alias dlcol='cd /mnt/e/DL-COL && source ~/venvs/dl-col-gpu/bin/activate'" >> ~/.bashrc
source ~/.bashrc
dlcol        # từ giờ chỉ cần gõ lệnh này
```

Chạy một lệnh trong môi trường GPU ngay từ PowerShell (không cần mở Ubuntu):

```powershell
wsl -d Ubuntu-22.04 -e bash -lc "cd /mnt/e/DL-COL && source ~/venvs/dl-col-gpu/bin/activate && python scripts/check_env.py"
```

Theo dõi GPU khi đang train (mở thêm một terminal): `watch -n 1 nvidia-smi` (trong Ubuntu) hoặc
`nvidia-smi -l 1` (trong PowerShell).

### 4.4. Dùng trong VS Code (chế độ WSL)

1. Trên Windows, cài extension **WSL** (`ms-vscode-remote.remote-wsl`).
2. Mở dự án trong WSL bằng **một** trong hai cách:
   - Trong terminal Ubuntu: `cd /mnt/e/DL-COL && code .`
   - Hoặc trong VS Code: `Ctrl+Shift+P` → **WSL: Open Folder in WSL…** → chọn `E:\DL-COL`.

   Góc dưới bên trái VS Code sẽ hiện **`WSL: Ubuntu-22.04`**.
3. Cài extension **Python** và **Jupyter** *phía WSL* (trong tab Extensions bấm
   **Install in WSL: Ubuntu-22.04**).
4. `Ctrl+Shift+P` → **Python: Select Interpreter** → nhập đường dẫn
   `~/venvs/dl-col-gpu/bin/python` (chọn *Enter interpreter path…* nếu không thấy trong danh sách).
5. Với notebook: **Select Kernel** → **Jupyter Kernel…** → **Python (DL-COL GPU - WSL2)**.
   > Nên chọn qua **Jupyter Kernel…** vì kernel này đã được cấu hình sẵn `LD_LIBRARY_PATH`
   > (đã kiểm chứng: chạy notebook qua kernel này thấy GPU kể cả khi chưa kích hoạt venv).
   > Nếu chọn qua *Python Environments…*, VS Code thường tự chạy `activate` nên vẫn có GPU, nhưng hãy
   > kiểm tra ngay ô đầu tiên bằng `tf.config.list_physical_devices("GPU")` — nếu ra `[]` thì đổi
   > sang kernel ở trên.

Muốn quay lại làm việc ở chế độ Windows (CPU): `File → Open Folder…` với đường dẫn `E:\DL-COL`
trong cửa sổ VS Code thường, hoặc bấm vào ô `WSL: Ubuntu-22.04` → **Reopen Folder in Windows**.

### 4.5. JupyterLab chạy trong WSL, mở bằng trình duyệt Windows

```bash
source ~/venvs/dl-col-gpu/bin/activate
cd /mnt/e/DL-COL
jupyter lab --no-browser
```

Copy đường link dạng `http://localhost:8888/lab?token=…` trong terminal và dán vào trình duyệt
trên Windows. Khi tạo notebook mới, chọn kernel **Python (DL-COL GPU - WSL2)**.

### 4.6. Tốc độ đọc dữ liệu từ `/mnt/e`

Dữ liệu ảnh nằm trên ổ Windows nên khi đọc từ WSL sẽ chậm hơn đọc trên ổ Linux. Với bộ dữ liệu
hiện tại (~2.300 ảnh) vẫn chấp nhận được; khi huấn luyện nhiều epoch nên:

- Dùng `tf.data` với `.cache()` để chỉ đọc ảnh từ đĩa ở epoch đầu tiên, ví dụ:
  `ds = ds.map(load_fn, num_parallel_calls=tf.data.AUTOTUNE).cache().prefetch(tf.data.AUTOTUNE)`
- Hoặc sao chép dữ liệu sang ổ Linux và trỏ code vào đó:

  ```bash
  mkdir -p ~/dl-col-data && rsync -a --info=progress2 /mnt/e/DL-COL/data/ ~/dl-col-data/
  ```

### 4.7. Giới hạn RAM/CPU của WSL (tuỳ chọn)

Mặc định WSL2 được dùng tối đa 50% RAM của Windows. Nếu bị *Killed* khi load dữ liệu lớn, tạo file
`C:\Users\<tên-user>\.wslconfig`:

```ini
[wsl2]
memory=12GB       # RAM tối đa cho WSL
processors=8      # số luồng CPU
swap=8GB
```

Sau đó chạy `wsl --shutdown` trong PowerShell rồi mở lại Ubuntu.

---

## 5. Kiểm tra môi trường — `check_env.py`

Chạy sau khi đã kích hoạt môi trường (CPU hoặc GPU):

```bash
python scripts/check_env.py                 # kiểm tra đầy đủ (có train thử CNN nhỏ)
python scripts/check_env.py --quick         # bỏ qua bước train thử
python scripts/check_env.py --require-gpu   # exit code 1 nếu không thấy GPU
```

Script in ra: phiên bản Python & đường dẫn interpreter, có đang ở trong virtualenv không, phiên bản
các thư viện chung, TensorFlow/Keras, bản build CUDA/cuDNN, GPU tìm được, thời gian nhân ma trận
2048×2048 và thời gian train thử một CNN nhỏ (xác nhận cuDNN/XLA chạy được thật).

Kết quả thực tế khi kiểm thử trên máy này (03/12/2026, RTX 4060 Laptop 8 GB, driver 560.94):

| Hạng mục | CPU — Windows (`.venv`) | GPU — WSL2 (`~/venvs/dl-col-gpu`) |
|---|---|---|
| Python | 3.11.9 | 3.11.18 |
| TensorFlow / Keras | 2.21.0 / 3.15.1 | 2.21.0 / 3.15.1 |
| Bản build | chỉ CPU | CUDA 12.5.1, cuDNN 9 (pip: cuDNN 9.28, CUDA libs 12.9) |
| Thiết bị | `/CPU:0` | `/GPU:0` — RTX 4060 Laptop, compute capability 8.9 |
| Nhân ma trận 2048×2048 ×10 | 0,246 s | 0,022 s (~11× nhanh hơn) |
| Train CNN — epoch đầu (gồm khởi tạo) | 1,05 s | 3,59 s |
| Train CNN — 3 epoch tiếp theo | 0,65 s | 0,22 s |
| Kết quả | `SẴN SÀNG — TensorFlow chạy bằng CPU.` | `SẴN SÀNG — TensorFlow chạy bằng GPU.` |

> Epoch đầu trên GPU chậm hơn CPU là bình thường: TensorFlow phải biên dịch XLA và chọn thuật toán
> cuDNN một lần. Từ epoch thứ hai trở đi GPU mới thể hiện tốc độ; với mô hình/ảnh thật (vd. 224×224)
> chênh lệch sẽ lớn hơn nhiều so với bài test nhỏ này.

---

## 6. Viết code chạy được trên cả CPU và GPU

TensorFlow **tự động dùng GPU nếu có**, nên cùng một đoạn code chạy được ở cả hai môi trường.
Nên đặt đoạn sau ở đầu notebook / script huấn luyện:

```python
import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # bỏ comment để ÉP chạy CPU (phải đặt TRƯỚC import tensorflow)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # bớt log của TensorFlow

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    # Chỉ cấp phát VRAM khi cần, tránh TensorFlow chiếm hết 8 GB ngay từ đầu
    tf.config.experimental.set_memory_growth(gpu, True)
print("Đang chạy bằng:", "GPU" if gpus else "CPU", gpus)
```

Một số lưu ý:

- **Đường dẫn:** không viết cứng `E:\DL-COL\...` (WSL không hiểu). Dùng đường dẫn tương đối với
  `pathlib`, ví dụ trong notebook ở thư mục `notebooks/`:

  ```python
  from pathlib import Path
  PROJECT_ROOT = Path.cwd().parent          # notebooks/ -> DL-COL/
  # trong file .py: PROJECT_ROOT = Path(__file__).resolve().parents[1]
  DATA_DIR = PROJECT_ROOT / "data"
  TRAIN_DIR, TEST_DIR = DATA_DIR / "train", DATA_DIR / "test"
  ```

- **Mixed precision** (tăng tốc ~1,5–2× và tiết kiệm VRAM trên GPU RTX; chỉ bật khi có GPU):

  ```python
  import keras
  if gpus:
      keras.mixed_precision.set_global_policy("mixed_float16")
  # Lớp output nên để float32: keras.layers.Dense(3, activation="softmax", dtype="float32")
  ```

- **Chọn thiết bị cho một đoạn code cụ thể:**

  ```python
  with tf.device("/CPU:0"):
      ...   # chạy bằng CPU dù đang có GPU
  ```

- **Hết VRAM** (`ResourceExhaustedError` / `OOM`): giảm `batch_size`, giảm kích thước ảnh, bật
  mixed precision. GPU 8 GB thường chạy tốt batch 32 với ảnh 224×224 cho các mô hình cỡ
  ResNet50/EfficientNetB0.

---

## 7. Quản lý thư viện

### 7.1. Thêm thư viện mới

1. Thêm tên gói vào file phù hợp:
   - Dùng cho cả hai môi trường → `requirements.txt` (thường là trường hợp này).
   - Chỉ dùng cho một bên → `requirements-cpu.txt` hoặc `requirements-gpu.txt`.
2. Chạy lại script cài đặt ở **cả hai** môi trường (chỉ cài phần còn thiếu):

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup_cpu.ps1 -SkipCheck     # Windows
   ```

   ```bash
   bash scripts/setup_gpu_wsl.sh --skip-check                                   # WSL
   ```

   Hoặc cài trực tiếp khi đã kích hoạt môi trường: `pip install -r requirements-cpu.txt`
   (Windows) / `pip install -r requirements-gpu.txt` (WSL).

> Nên thêm vào file requirements thay vì chỉ `pip install <gói>`, để người khác (và chính bạn trên
> máy khác) tạo lại được đúng môi trường.

### 7.2. Đổi phiên bản TensorFlow

Sửa số phiên bản ở **cả hai** file `requirements-cpu.txt` và `requirements-gpu.txt` (giữ giống
nhau), sau đó chạy lại hai script cài đặt. Xem các phiên bản có sẵn: `pip index versions tensorflow`.
TensorFlow 2.21 hỗ trợ Python 3.10–3.13.

### 7.3. File lock — chốt phiên bản đang chạy tốt

`requirements*.txt` chỉ ghim TensorFlow, các thư viện khác lấy bản mới nhất tương thích. Hai file
**lock** ghi lại phiên bản *chính xác* của mọi gói trong môi trường đã kiểm thử thành công
(03/12/2026), dùng khi cần tạo lại môi trường y hệt (máy khác, thành viên khác, nộp bài):

```bash
pip install -r requirements-lock-gpu.txt   # trong WSL, sau khi đã kích hoạt venv GPU
```

```powershell
pip install -r requirements-lock-cpu.txt   # trên Windows, sau khi đã kích hoạt .venv
```

Sau khi thêm/nâng cấp thư viện và kiểm tra ổn, cập nhật lại file lock:

```bash
pip freeze > requirements-lock-gpu.txt                                  # trong WSL
```

```powershell
pip freeze | Out-File -Encoding utf8 requirements-lock-cpu.txt          # trên Windows
```

> Trên Windows PowerShell 5.1, `>` ghi file dạng UTF-16 nên dùng `Out-File -Encoding utf8`.

### 7.4. Xoá / tạo lại môi trường

| | Windows (CPU) | WSL (GPU) |
|---|---|---|
| Tạo lại từ đầu | `setup_cpu.ps1 -Recreate` | `setup_gpu_wsl.sh --recreate` |
| Xoá venv | `Remove-Item -Recurse -Force .venv` | `rm -rf ~/venvs/dl-col-gpu` |
| Xoá kernel Jupyter | `jupyter kernelspec uninstall dl-col-cpu` | `jupyter kernelspec uninstall dl-col-gpu` |
| Liệt kê kernel | `jupyter kernelspec list` | `jupyter kernelspec list` |
| Dọn cache pip | `pip cache purge` | `pip cache purge` |

---

## 8. Xử lý sự cố

| Triệu chứng | Nguyên nhân & cách xử lý |
|---|---|
| `…Activate.ps1 cannot be loaded because running scripts is disabled on this system` | Chạy một lần: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Với script cài đặt có thể dùng `powershell -ExecutionPolicy Bypass -File …`. |
| `Không tìm thấy Python 3.11` (setup_cpu.ps1) | `winget install -e --id Python.Python.3.11`, mở lại terminal, kiểm tra `py -0p`. |
| `$'\r': command not found` hoặc `bad interpreter` khi chạy `.sh` | File bị đổi sang xuống dòng kiểu Windows (CRLF). Sửa: `sed -i 's/\r$//' scripts/setup_gpu_wsl.sh`. |
| `nvidia-smi` lỗi / không tìm thấy trong Ubuntu | Cập nhật driver NVIDIA trên **Windows**; trong PowerShell chạy `wsl --update` rồi `wsl --shutdown`, mở lại Ubuntu. Không cài driver Linux trong WSL. |
| `tf.config.list_physical_devices("GPU")` trả về `[]` trong WSL | (1) Chưa `source ~/venvs/dl-col-gpu/bin/activate`; (2) notebook đang dùng sai kernel — chọn **Python (DL-COL GPU - WSL2)**; (3) đang chạy nhầm Python hệ thống — kiểm tra `which python` phải là `~/venvs/dl-col-gpu/bin/python`; (4) kiểm tra `echo $LD_LIBRARY_PATH` có các thư mục `.../site-packages/nvidia/*/lib`. Nếu vẫn lỗi: `bash scripts/setup_gpu_wsl.sh` để vá lại. |
| Log có `Cannot dlopen some GPU libraries` hoặc `Could not load dynamic library 'libcusolver.so.11'` | Thiếu `LD_LIBRARY_PATH` (xem dòng trên). Đây cũng là lý do các venv cũ `~/venvs/tf-gpu` và `~/venvs/keyfacial-gpu` trên máy này **không nhận GPU**. |
| Trên Windows, check_env báo không có GPU, hoặc có dòng `WARNING:tensorflow:TensorFlow GPU support is not available on native Windows…` | Bình thường — môi trường Windows chỉ chạy CPU. Muốn dùng GPU hãy dùng WSL ([mục 4](#4-môi-trường-gpu-wsl2-ubuntu-2204)). |
| Ô code trong notebook không chạy được / không có màu cú pháp, góc dưới ô ghi **Plain Text** | Ô đang bị đặt ngôn ngữ "plaintext" (các ô trong `notebooks/dataset.ipynb` hiện đang như vậy). Bấm chữ **Plain Text** ở góc dưới bên phải ô → chọn **Python**. |
| `ResourceExhaustedError` / `OOM when allocating tensor` | Hết VRAM: giảm `batch_size`/kích thước ảnh, bật `set_memory_growth` và mixed precision ([mục 6](#6-viết-code-chạy-được-trên-cả-cpu-và-gpu)). Đóng các notebook khác đang giữ GPU (xem `nvidia-smi`). |
| Tiến trình trong WSL bị `Killed` | Hết RAM của WSL — tăng `memory` trong `.wslconfig` ([mục 4.7](#47-giới-hạn-ramcpu-của-wsl-tuỳ-chọn)) hoặc giảm lượng dữ liệu load vào RAM cùng lúc. |
| `import tensorflow` trong WSL rất chậm | Venv đang nằm trên `/mnt/...`. Tạo lại venv trong `~` (mặc định của script). |
| VS Code (WSL) không thấy kernel `Python (DL-COL GPU - WSL2)` | Đảm bảo đã cài extension Jupyter **phía WSL**; `Ctrl+Shift+P` → **Developer: Reload Window**; kiểm tra bằng `jupyter kernelspec list` trong venv. |
| Nhiều dòng log `oneDNN`, `cpu_feature_guard`, `absl::InitializeLog` | Chỉ là thông tin, không phải lỗi. Ẩn bớt: `TF_CPP_MIN_LOG_LEVEL=2`. |
| pip báo lỗi mạng / timeout | Chạy lại script (pip dùng cache, phần đã tải không phải tải lại). |

---

## 9. Bảng lệnh tóm tắt

| Việc cần làm | Windows (CPU) — PowerShell | WSL2 (GPU) — bash |
|---|---|---|
| Vào thư mục dự án | `cd E:\DL-COL` | `cd /mnt/e/DL-COL` |
| Tạo / cập nhật môi trường | `powershell -ExecutionPolicy Bypass -File scripts\setup_cpu.ps1` | `bash scripts/setup_gpu_wsl.sh` |
| Tạo lại từ đầu | `… setup_cpu.ps1 -Recreate` | `bash scripts/setup_gpu_wsl.sh --recreate` |
| Kích hoạt | `.\.venv\Scripts\Activate.ps1` | `source ~/venvs/dl-col-gpu/bin/activate` |
| Thoát | `deactivate` | `deactivate` |
| Kiểm tra | `python scripts\check_env.py` | `python scripts/check_env.py --require-gpu` |
| JupyterLab | `jupyter lab` | `jupyter lab --no-browser` |
| Kernel cho notebook | `Python (DL-COL CPU)` | `Python (DL-COL GPU - WSL2)` |
| Xem GPU | — | `nvidia-smi` |
| Mở VS Code | mở thư mục `E:\DL-COL` | `code .` (trong `/mnt/e/DL-COL`) |
| Vào Ubuntu từ PowerShell | — | `wsl -d Ubuntu-22.04` |
| Tắt hẳn WSL (giải phóng RAM) | `wsl --shutdown` | — |
