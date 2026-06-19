from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Prediction:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]


# ============================================================
# Add project root to sys.path để import ai_training.pipeline_stage3
# ============================================================
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# ============================================================
# Try to import the 3-stage pipeline; fallback to YOLO-only if unavailable
# ============================================================
try:
    from ai_training.pipeline_stage3 import PhoneDetectionPipeline, DriverState

    PIPELINE_AVAILABLE = True
    print("[stream_handler] 3-stage pipeline loaded (YOLOv8 + MediaPipe + Rules)")
except ImportError as e:
    PIPELINE_AVAILABLE = False
    print(f"[stream_handler] 3-stage pipeline not available ({e}). Using YOLO-only fallback.")
except Exception as e:
    PIPELINE_AVAILABLE = False
    print(f"[stream_handler] 3-stage pipeline init failed ({e}). Using YOLO-only fallback.")

# Global pipeline instance (lazy init)
_pipeline_instance = None


def get_pipeline(model_path: str, yolo_conf: float = 0.45, yolo_iou: float = 0.5,
                 temporal_window: int = 5, alarm_threshold: int = 5):
    """Get or create the pipeline singleton."""
    global _pipeline_instance
    if _pipeline_instance is None and PIPELINE_AVAILABLE:
        try:
            _pipeline_instance = PhoneDetectionPipeline(
                model_path=model_path,
                yolo_conf=yolo_conf,
                yolo_iou=yolo_iou,
                temporal_window=temporal_window,
                alarm_threshold=alarm_threshold
            )
            print("[stream_handler] Pipeline instance created successfully.")
        except Exception as e:
            print(f"[stream_handler] Failed to create pipeline: {e}")
    return _pipeline_instance


def open_working_camera(max_index: int = 4) -> Optional[cv2.VideoCapture]:
    backends = [
        ("DSHOW", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
        ("ANY", cv2.CAP_ANY),
    ]

    # Start from index 1 first, fallback to 0
    for index in [1, 0, 2, 3, 4][:max_index + 1]:
        for backend_name, backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            ok, _ = cap.read()
            if ok:
                print(f"Using camera index={index}, backend={backend_name}")
                return cap

            cap.release()

    return None


def decode_upload_image(raw_bytes: bytes) -> Optional[np.ndarray]:
    np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    return image


def extract_predictions(result) -> List[Prediction]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    predictions = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = str(result.names[class_id])
        predictions.append(
            Prediction(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=(x1, y1, x2, y2),
            )
        )

    return predictions


def draw_predictions(frame: np.ndarray, predictions: List[Prediction]) -> np.ndarray:
    annotated = frame.copy()
    for prediction in predictions:
        x1, y1, x2, y2 = prediction.bbox_xyxy
        color = (0, 0, 255) if prediction.class_name == "using_phone" else (255, 0, 0)
        label = f"{prediction.class_name} {prediction.confidence:.2f}"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
    return annotated


def predict_all(model: YOLO, frame: np.ndarray, conf: float = 0.45, iou: float = 0.5) -> List[Prediction]:
    results = model(frame, conf=conf, iou=iou, agnostic_nms=True, verbose=False)
    return extract_predictions(results[0])


def generate_camera_stream(
    model: YOLO,
    conf: float = 0.45,
    iou: float = 0.5,
    alarm_threshold: int = 5,
) -> Generator[bytes, None, None]:
    cap = open_working_camera()
    if cap is None:
        raise RuntimeError("No working camera found.")

    # Try using the 3-stage pipeline
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "models", "yolo_driver_detection.pt")
    pipeline = get_pipeline(
        model_path=model_path,
        yolo_conf=conf,
        yolo_iou=iou,
        temporal_window=alarm_threshold,
        alarm_threshold=alarm_threshold
    )

    phone_frame_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if pipeline is not None:
                # ====== USE 3-STAGE PIPELINE ======
                annotated, result = pipeline.process_frame(frame)

                # Determine if alarm should trigger based on temporal state
                is_using_phone = result.state in (DriverState.USING_PHONE, DriverState.POSSIBLE_PHONE)
            else:
                # ====== FALLBACK: YOLO-ONLY ======
                predictions = predict_all(model=model, frame=frame, conf=conf, iou=iou)
                annotated = draw_predictions(frame, predictions)
                is_using_phone = any(pred.class_name == "using_phone" for pred in predictions)

            # Temporal smoothing for alarm
            if is_using_phone:
                phone_frame_count += 1
            else:
                phone_frame_count = max(0, phone_frame_count - 1)

            # Pipeline's _annotate already draws the warning overlay

            ok, buffer = cv2.imencode(".jpg", annotated)
            if not ok:
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        cap.release()


def _prediction_to_dict(prediction: Prediction) -> Dict:
    return {
        "class_id": prediction.class_id,
        "class_name": prediction.class_name,
        "confidence": round(prediction.confidence, 4),
        "bbox_xyxy": list(prediction.bbox_xyxy),
    }


def predictions_to_dict(predictions: List[Prediction]) -> Dict:
    return {
        "detected": len(predictions) > 0,
        "count": len(predictions),
        "predictions": [_prediction_to_dict(prediction) for prediction in predictions],
    }
