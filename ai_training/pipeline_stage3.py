"""
Three-stage Detection Pipeline (Phương án C)
===========================================
Stage 1: YOLOv8m - Detect person & phone in the frame
Stage 2: MediaPipe Hands - Detect hand landmarks
Stage 3: Rule-based fusion - Determine if driver is USING_PHONE or SAFE_DRIVING

Logic:
- Person detected → crop driver region → hand detection via MediaPipe
- Phone detected → check spatial relationship with hands
  - If phone overlaps with hand → USING_PHONE (high confidence)
  - If phone detected but no hand contact → POSSIBLE_PHONE (medium confidence)
  - If phone not detected but hand near face → SUSPICIOUS (need more frames)
  - If nothing suspicious → SAFE_DRIVING
- Temporal smoothing: require N consecutive frames of USING_PHONE to trigger alarm
"""

import os
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from enum import Enum

class DriverState(Enum):
    SAFE_DRIVING = "safe_driving"
    USING_PHONE = "using_phone"
    POSSIBLE_PHONE = "possible_phone"
    SUSPICIOUS = "suspicious"


@dataclass
class PredictionResult:
    state: DriverState
    confidence: float
    phone_bbox: Optional[Tuple[int, int, int, int]] = None
    person_bbox: Optional[Tuple[int, int, int, int]] = None
    hand_landmarks: Optional[List] = None
    hand_phone_distance: Optional[float] = None

class YOLODetector:
    """Stage 1: YOLOv8 - detect people and phones."""

    MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               '../backend/models/yolo_driver_detection.pt')

    def __init__(self, model_path: str = MODEL_PATH, conf: float = 0.45, iou: float = 0.5):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        # Class mapping: we need to know which class is 'using_phone'
        # From dataset: 0=safe_driving, 1=using_phone
        self.phone_class_id = 1
        self.person_class_id = 0  # safe_driving (person/driver)

    def detect(self, frame: np.ndarray):
        results = self.model(frame, conf=self.conf, iou=self.iou, verbose=False)[0]
        phone_boxes = []
        person_boxes = []

        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                if cls_id == self.phone_class_id:
                    phone_boxes.append((x1, y1, x2, y2, conf_val))
                elif cls_id == self.person_class_id:
                    person_boxes.append((x1, y1, x2, y2, conf_val))

        return phone_boxes, person_boxes


class HandDetector:
    """Stage 2: MediaPipe Tasks API - detect hand landmarks."""

    MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), 'backend', 'models', 'hand_landmarker.task')

    def __init__(self, model_path: str = MODEL_PATH):
        self.hands = None
        self.available = False
        self._init_mediapipe(model_path)

    def _init_mediapipe(self, model_path: str):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python.vision import (
                HandLandmarker, HandLandmarkerOptions, RunningMode
            )
            from mediapipe.tasks.python import BaseOptions

            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    f"Hand model not found at {model_path}. "
                    "Download from: https://storage.googleapis.com/mediapipe-models/"
                    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.hands = HandLandmarker.create_from_options(options)
            self.mp = mp
            self.available = True
            print(f"[HandDetector] OK (model: {os.path.basename(model_path)})")
        except Exception as e:
            print(f"[HandDetector] Init failed: {e}")
            print("Hand detection disabled. Using YOLO-only fallback.")
            self.available = False
            self.hands = None

    def detect(self, frame: np.ndarray, person_bbox: Optional[Tuple] = None):
        if not self.available:
            return []

        from mediapipe.tasks.python.vision.core.image import Image as MpImage
        if person_bbox is not None:
            x1, y1, x2, y2 = person_bbox[:4]
            h, w = frame.shape[:2]
            margin_x = int((x2 - x1) * 0.2)
            margin_y = int((y2 - y1) * 0.2)
            crop_x1 = max(0, x1 - margin_x)
            crop_y1 = max(0, y1 - margin_y)
            crop_x2 = min(w, x2 + margin_x)
            crop_y2 = min(h, y2 + margin_y)
            analyze_frame = frame[crop_y1:crop_y2, crop_x1:crop_x2]
            offset_x, offset_y = crop_x1, crop_y1
        else:
            analyze_frame = frame
            offset_x, offset_y = 0, 0

        rgb = cv2.cvtColor(analyze_frame, cv2.COLOR_BGR2RGB)
        mp_image = MpImage(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.hands.detect(mp_image)

        hands = []
        if result.hand_landmarks:
            h_im, w_im = analyze_frame.shape[:2]
            for landmarks in result.hand_landmarks:
                pts = [(int(lm.x * w_im + offset_x),
                        int(lm.y * h_im + offset_y)) for lm in landmarks]
                hands.append(pts)
        return hands

class RuleEngine:
    """Stage 3: Rule-based fusion logic."""

    # MediaPipe hand landmark indices for fingertips
    FINGERTIPS = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
    WRIST = 0

    @staticmethod
    def _distance(p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    @staticmethod
    def _iou(box1, box2):
        xa = max(box1[0], box2[0])
        ya = max(box1[1], box2[1])
        xb = min(box1[2], box2[2])
        yb = min(box1[3], box2[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        if inter == 0:
            return 0.0
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        return inter / (area1 + area2 - inter)

    @staticmethod
    def _hand_near_face(hand_landmarks, person_bbox, frame_h, frame_w):
        if not hand_landmarks:
            return False
        xs = [hand_landmarks[i][0] for i in [RuleEngine.WRIST] + RuleEngine.FINGERTIPS]
        ys = [hand_landmarks[i][1] for i in [RuleEngine.WRIST] + RuleEngine.FINGERTIPS]
        hand_cx = sum(xs) // len(xs)
        hand_cy = sum(ys) // len(ys)
        if person_bbox:
            _, y1, _, y2 = person_bbox[:4]
            person_height = y2 - y1
            upper_threshold = y1 + person_height * 0.35
            return hand_cy < upper_threshold
        return hand_cy < frame_h * 0.35

    @staticmethod
    def _hand_phone_overlap(hand_landmarks, phone_bbox, threshold=0.05):
        if not hand_landmarks or phone_bbox is None:
            return False, 1.0

        px1, py1, px2, py2 = phone_bbox[:4]

        for idx in RuleEngine.FINGERTIPS:
            if idx < len(hand_landmarks):
                fx, fy = hand_landmarks[idx]
                if px1 <= fx <= px2 and py1 <= fy <= py2:
                    return True, 0.0  

        if RuleEngine.WRIST < len(hand_landmarks):
            wx, wy = hand_landmarks[RuleEngine.WRIST]
            if px1 <= wx <= px2 and py1 <= wy <= py2:
                return True, 0.0

        if hand_landmarks and len(hand_landmarks) >= 5:
            hx = [p[0] for p in hand_landmarks]
            hy = [p[1] for p in hand_landmarks]
            hand_box = (min(hx), min(hy), max(hx), max(hy))
            iou = RuleEngine._iou(hand_box, phone_bbox[:4])
            if iou > threshold:
                return True, 0.0

        min_dist = float('inf')
        phone_cx, phone_cy = (px1 + px2) // 2, (py1 + py2) // 2
        phone_size = max(px2 - px1, py2 - py1, 1)
        for idx in RuleEngine.FINGERTIPS:
            if idx < len(hand_landmarks):
                fx, fy = hand_landmarks[idx]
                dist = RuleEngine._distance((fx, fy), (phone_cx, phone_cy))
                norm_dist = dist / phone_size
                min_dist = min(min_dist, norm_dist)

        return min_dist < 0.5, min_dist

    @staticmethod
    def evaluate(phone_boxes, person_boxes, hand_data, frame_shape) -> PredictionResult:
        frame_h, frame_w = frame_shape[:2]

        # --- Case 1: Phone NOT detected → always SAFE_DRIVING ---
        # (Hand near face is NOT enough to flag as suspicious)
        if not phone_boxes:
            return PredictionResult(
                state=DriverState.SAFE_DRIVING,
                confidence=0.95 if not hand_data else 0.85,
                person_bbox=person_boxes[0][:4] if person_boxes else None,
                hand_landmarks=hand_data[0] if hand_data else None
            )

        # --- Case 2: Phone detected ---
        phone_bbox = phone_boxes[0]  # Take highest confidence phone
        phone_conf = phone_bbox[4]

        # Check hand-phone relationship
        overlap, min_dist = RuleEngine._hand_phone_overlap(
            hand_data[0] if hand_data else None,
            phone_bbox
        )

        if overlap:
            # Hand is touching/holding the phone → USING_PHONE
            confidence = max(0.85, phone_conf)
            return PredictionResult(
                state=DriverState.USING_PHONE,
                confidence=confidence,
                phone_bbox=phone_bbox[:4],
                person_bbox=person_boxes[0][:4] if person_boxes else None,
                hand_landmarks=hand_data[0] if hand_data else None,
                hand_phone_distance=min_dist
            )
        else:
            # Phone detected but not touching hand → possible phone use
            return PredictionResult(
                state=DriverState.POSSIBLE_PHONE,
                confidence=phone_conf * 0.8,
                phone_bbox=phone_bbox[:4],
                person_bbox=person_boxes[0][:4] if person_boxes else None,
                hand_landmarks=hand_data[0] if hand_data else None,
                hand_phone_distance=min_dist
            )

class TemporalSmoother:
    """Apply temporal smoothing to reduce false positives."""

    def __init__(self, window_size: int = 5, alarm_threshold: int = 3):
        self.window_size = window_size
        self.alarm_threshold = alarm_threshold
        self.state_buffer = []
        self.consecutive_phone_frames = 0

    def update(self, result: PredictionResult) -> Tuple[DriverState, bool]:
        """Update with new prediction. Returns (smoothed_state, is_alarm)."""
        self.state_buffer.append(result.state)
        if len(self.state_buffer) > self.window_size:
            self.state_buffer.pop(0)

        # Count occurrences of each state in buffer
        phone_count = sum(1 for s in self.state_buffer
                         if s in (DriverState.USING_PHONE, DriverState.POSSIBLE_PHONE))
        suspicious_count = sum(1 for s in self.state_buffer
                              if s == DriverState.SUSPICIOUS)
        safe_count = sum(1 for s in self.state_buffer
                        if s == DriverState.SAFE_DRIVING)

        # Determine smoothed state
        if phone_count >= self.window_size * 0.6:
            smoothed = DriverState.USING_PHONE
            self.consecutive_phone_frames += 1
        elif safe_count >= self.window_size * 0.8:
            smoothed = DriverState.SAFE_DRIVING
            self.consecutive_phone_frames = max(0, self.consecutive_phone_frames - 2)
        else:
            smoothed = DriverState.SUSPICIOUS
            self.consecutive_phone_frames = max(0, self.consecutive_phone_frames - 1)

        # Alarm if consecutive phone frames exceed threshold
        is_alarm = self.consecutive_phone_frames >= self.alarm_threshold

        return smoothed, is_alarm

    def reset(self):
        """Reset temporal state (for independent image testing)."""
        self.state_buffer = []
        self.consecutive_phone_frames = 0


class PhoneDetectionPipeline:
    """Complete 3-stage pipeline for phone-while-driving detection."""

    def __init__(self,
                 model_path: str = YOLODetector.MODEL_PATH,
                 yolo_conf: float = 0.45,
                 yolo_iou: float = 0.5,
                 temporal_window: int = 5,
                 alarm_threshold: int = 3):

        # Stage 1
        self.yolo = YOLODetector(model_path, conf=yolo_conf, iou=yolo_iou)

        # Stage 2
        self.hand_detector = HandDetector()

        # Temporal smoother
        self.temporal = TemporalSmoother(
            window_size=temporal_window,
            alarm_threshold=alarm_threshold
        )
        self._smoothing_enabled = True

    def disable_smoothing(self):
        """Disable temporal smoothing (for testing single images)."""
        self._smoothing_enabled = False
        self.temporal.reset()

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, PredictionResult]:
        """Process a single frame through the full pipeline.

        Returns:
            annotated_frame: Frame with visualizations
            prediction: PredictionResult with all details
        """
        # Stage 1: YOLO detection
        phone_boxes, person_boxes = self.yolo.detect(frame)

        # Stage 2: Hand detection
        person_bbox = person_boxes[0] if person_boxes else None
        hand_data = self.hand_detector.detect(frame, person_bbox)

        # Stage 3: Rule-based fusion
        result = RuleEngine.evaluate(phone_boxes, person_boxes, hand_data, frame.shape)

        # Temporal smoothing (only if enabled)
        if self._smoothing_enabled:
            smoothed_state, is_alarm = self.temporal.update(result)
            result.state = smoothed_state
        else:
            is_alarm = result.state in (DriverState.USING_PHONE, DriverState.POSSIBLE_PHONE)

        # Annotate frame
        annotated = self._annotate(frame, result, is_alarm)

        return annotated, result

    def _annotate(self, frame: np.ndarray, result: PredictionResult, is_alarm: bool) -> np.ndarray:
        """Draw bounding boxes, landmarks, and status on frame."""
        annotated = frame.copy()
        h, w = frame.shape[:2]

        # Draw person bbox
        if result.person_bbox:
            x1, y1, x2, y2 = result.person_bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2)

        # Draw phone bbox
        if result.phone_bbox:
            x1, y1, x2, y2 = result.phone_bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(annotated, "Phone", (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Draw hand landmarks
        if result.hand_landmarks:
            fingertips_indices = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
            wrist_idx = 0
            for i, (x, y) in enumerate(result.hand_landmarks):
                if i in fingertips_indices:  # fingertips
                    cv2.circle(annotated, (x, y), 8, (0, 255, 0), -1)
                elif i == wrist_idx:  # wrist
                    cv2.circle(annotated, (x, y), 6, (255, 0, 0), -1)
                else:
                    cv2.circle(annotated, (x, y), 3, (255, 255, 0), -1)

        # Draw status overlay
        state_colors = {
            DriverState.SAFE_DRIVING: (0, 255, 0),
            DriverState.USING_PHONE: (0, 0, 255),
            DriverState.POSSIBLE_PHONE: (0, 165, 255),
            DriverState.SUSPICIOUS: (255, 165, 0),
        }
        color = state_colors.get(result.state, (255, 255, 255))

        # Semi-transparent header bar
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        annotated = cv2.addWeighted(overlay, 0.3, annotated, 0.7, 0)

        # Status text
        status_text = f"Status: {result.state.value.replace('_', ' ').title()}"
        cv2.putText(annotated, status_text, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        confidence_text = f"Conf: {result.confidence:.2f}"
        cv2.putText(annotated, confidence_text, (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Alarm overlay
        if is_alarm:
            # Red border
            cv2.rectangle(annotated, (0, 0), (w-1, h-1), (0, 0, 255), 8)
            # Warning text at center
            text = "WARNING: DISTRACTED DRIVING!"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            tx = (w - text_size[0]) // 2
            ty = h // 2
            cv2.putText(annotated, text, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        return annotated


if __name__ == '__main__':
    import sys
    from pathlib import Path

    # --- Test on test_images ---
    test_dir = Path(__file__).parent / 'test_images'
    output_dir = Path(__file__).parent / 'test_results_pipeline'
    output_dir.mkdir(exist_ok=True)

    pipeline = PhoneDetectionPipeline(
        model_path=str(Path(__file__).parent.parent / 'backend/models/yolo_driver_detection.pt'),
        yolo_conf=0.45,
        yolo_iou=0.5,
        temporal_window=3,
        alarm_threshold=2
    )

    image_extensions = ['*.jpg', '*.jpeg', '*.png']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(test_dir.glob(ext)))

    if not image_files:
        print(f"No test images found in {test_dir}")
        sys.exit(0)

    print(f"Found {len(image_files)} images. Running pipeline...")
    for img_path in sorted(image_files):
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        annotated, pred = pipeline.process_frame(frame)
        out_path = str(output_dir / f"pipeline_{img_path.name}")
        cv2.imwrite(out_path, annotated)
        print(f"[{pred.state.value:20s}] conf={pred.confidence:.3f} | {img_path.name}")

    print(f"Done. Results saved to {output_dir}/")
