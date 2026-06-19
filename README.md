# XLA-TGMT — Hệ thống phát hiện tài xế sử dụng điện thoại khi lái xe

## Giới thiệu

Dự án sử dụng **YOLOv8** kết hợp **MediaPipe** để phát hiện tài xế đang cầm/dùng điện thoại khi lái xe thông qua camera.

Hệ thống gồm 3 phần chính:

| Phần | Công nghệ | Chức năng |
|------|-----------|-----------|
| `ai_training/` | Python, YOLOv8, MediaPipe | Huấn luyện & đánh giá model, pipeline phát hiện 3 giai đoạn |
| `backend/` | FastAPI, OpenCV | API nhận ảnh/webcam, chạy inference, trả kết quả |
| `frontend/` | React + Vite | Giao diện web upload ảnh & xem camera stream |

### Pipeline phát hiện 3 giai đoạn (Phương án C)

1. **YOLOv8** — Phát hiện người & điện thoại trong khung hình
2. **MediaPipe Hands** — Phát hiện bàn tay, khớp bàn tay
3. **Rule-based fusion** — Xác định trạng thái: `using_phone` / `safe_driving` / `possible_phone`

---

## Cấu trúc thư mục

```
XLA-TGMT/
├── ai_training/                    # Huấn luyện & pipeline
│   ├── train.py                    # Train cơ bản
│   ├── train_enhanced.py           # Train nâng cao (augment, AdamW, cosine LR)
│   ├── start_train.py              # Launcher: patch numpy + lọc dataset + train
│   ├── evaluate.py                 # Đánh giá model trên test set
│   ├── pipeline_stage3.py          # Pipeline 3 giai đoạn (YOLO + MediaPipe + rule)
│   ├── test_pipeline.py            # Test pipeline
│   ├── auto_label.py               # Auto-label cho ảnh/video/YouTube
│   ├── augment_data.py             # Augment dataset
│   ├── remap_classes.py            # Chuyển đổi nhãn
│   ├── test.py / test_image.py     # Test nhanh
│   ├── test_images/                # Ảnh mẫu để test
│   └── test_results_pipeline/      # Kết quả test pipeline
│
├── backend/                        # FastAPI server
│   ├── main.py                     # Entry point FastAPI, định nghĩa endpoints
│   ├── stream_handler.py           # Xử lý camera stream, inference, pipeline
│   └── models/
│       └── yolo_driver_detection.pt # Model YOLO đã train (~12MB)
│
├── frontend/                       # React UI
│   ├── src/
│   │   ├── App.jsx                 # Component chính
│   │   └── App.css                 # Style
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
│
├── datasets/                       # Dataset định dạng YOLO
│   ├── phone-using-detection/
│   │   ├── data.yaml
│   │   ├── train/
│   │   ├── valid/
│   │   └── test/
│   └── phone-using-detection-augmented/
│
├── requirements.txt                # Python dependencies (root)
├── yolov8n.pt                      # Base model YOLOv8n cho transfer learning
└── README.md
```

---

## Yêu cầu hệ thống

- **Hệ điều hành:** Windows 10/11 (khuyến nghị), Linux hoặc macOS
- **Python:** 3.10 – 3.13 (khuyến nghị 3.13 cho ultralytics/opencv/numpy)
- **Node.js:** >= 18
- **RAM:** >= 8GB
- **GPU (khuyến nghị):** NVIDIA GPU >= 6GB VRAM (cho training), có CUDA
- **Webcam:** (cho tính năng camera stream)

---

## Hướng dẫn cài đặt & chạy

### 1. Clone dự án

```bash
git clone <url-của-repo>
cd E:\XLA-TGMT
```

### 2. Cài đặt Python backend

```bash
# Tạo virtual environment
py -3.13 -m venv .venv

# Kích hoạt (Windows)
.\.venv\Scripts\activate

# Kích hoạt (Linux/macOS)
# source .venv/bin/activate

# Nâng cấp pip
python -m pip install --upgrade pip

# Cài dependencies
pip install -r requirements.txt
```

> **Lưu ý:** File `requirements.txt` ở thư mục gốc đã bao gồm tất cả dependencies cho cả backend và training.
> MediaPipe sẽ được cài tự động, cần thiết cho pipeline 3 giai đoạn.

### 3. Kiểm tra model

Đảm bảo file model tồn tại:

```bash
ls backend/models/yolo_driver_detection.pt
```

File này (~12MB) đã được đính kèm trong repo. Nếu thiếu, bạn cần chạy training lại.

### 4. Chạy Backend (FastAPI)

```bash
# Kích hoạt venv trước nếu chưa
.\.venv\Scripts\activate

# Chạy từ thư mục gốc project (E:\XLA-TGMT)
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000


**Các URL hữu ích:**
- API Base: `http://127.0.0.1:8000`
- Swagger UI (documentation): `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### 5. Chạy Frontend (React + Vite)


```bash
cd frontend
npm install
npm run dev
```

Mở trình duyệt tại `http://localhost:5173`.

Trên giao diện:
1. Nhập backend URL (mặc định `http://127.0.0.1:8000`)
2. **Upload Image:** Chọn ảnh → bấm "Run Detection" → xem kết quả JSON + ảnh đã annotated
3. **Camera Stream:** Bấm "Start Stream" → xem realtime detection từ webcam

---

## API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|------|
| `GET` | `/` | Health check |
| `POST` | `/predict/image` | Upload ảnh → JSON kết quả detection |
| `POST` | `/predict/image/annotated` | Upload ảnh → ảnh đã vẽ bounding box |
| `GET` | `/camera/stream` | MJPEG stream realtime từ webcam |

### Parameters

| Parameter | Vị trí | Mặc định | Mô tả |
|-----------|--------|----------|------|
| `file` | Body (form-data) | — | File ảnh (cho POST) |
| `conf` | Query | `0.45` | Ngưỡng confidence [`0.01` – `0.99`] |
| `iou` | Query | `0.5` | Ngưỡng IoU cho NMS [`0.01` – `0.99`] |
| `alarm_threshold` | Query | `5` | Số frame liên tiếp để báo động (cho camera stream) [`1` – `60`] |

### Response mẫu (`/predict/image`)

```json
{
  "detected": true,
  "count": 1,
  "state": "using_phone",
  "confidence": 0.8712,
  "predictions": [
    {
      "class_id": 1,
      "class_name": "using_phone",
      "confidence": 0.8712,
      "bbox_xyxy": [320, 240, 480, 360]
    }
  ]
}
```

Nếu pipeline 3 giai đoạn không khả dụng, response fallback về YOLO-only:

```json
{
  "detected": true,
  "count": 2,
  "predictions": [
    {
      "class_id": 1,
      "class_name": "using_phone",
      "confidence": 0.87,
      "bbox_xyxy": [100, 200, 300, 400]
    }
  ]
}
```

---

## Huấn luyện model (Training)

### Dataset

Dataset được lấy từ Roboflow:
- **Workspace:** nguyen-viet-doanh
- **Project:** [Phone Using Detection](https://universe.roboflow.com/nguyen-viet-doanh/phone-using-detection-c784v)
- **Classes:** `safe_driving` (0), `using_phone` (1)

### Các cách train

**Cách 1 — Train cơ bản:**
```bash
python ai_training/train.py
```

**Cách 2 — Train nâng cao** (augment, AdamW, cosine LR schedule, FP16):
```bash
python ai_training/start_train.py
```
Script này sẽ tự động:
- Patch `numpy.trapz` → `numpy.trapezoid` (tránh lỗi tương thích)
- Lọc ảnh lỗi / label rỗng khỏi dataset
- Chạy `train_enhanced.py` với các tham số nâng cao

**Các tham số train nâng cao:**
- Model: `yolov8s.pt` (11.2M params)
- Epochs: 200 (early stop patience: 30)
- Image size: 640
- Batch: 8
- Mixed precision (FP16) để tiết kiệm VRAM
- Data augmentation mạnh: mosaic, mixup, rotation, shear, perspective, HSV
- Optimizer: AdamW + Cosine LR scheduler
- Label smoothing

### Công cụ hỗ trợ

**Tự động gán nhãn cho ảnh/video mới:**
```bash
# Từ ảnh
python ai_training/auto_label.py --input path/to/images/ --output datasets/new_data

# Từ video (trích frame mỗi 30 frame)
python ai_training/auto_label.py --input path/to/video.mp4 --output datasets/new_data --video

# Từ YouTube
python ai_training/auto_label.py --input "https://youtu.be/..." --output datasets/new_data --youtube
```

**Augment dataset (tăng dung lượng dữ liệu):**
```bash
python ai_training/augment_data.py --input datasets/phone-using-detection --output datasets/phone-using-detection-augmented
```

**Test pipeline 3 giai đoạn:**
```bash
python ai_training/test_pipeline.py
```

---



