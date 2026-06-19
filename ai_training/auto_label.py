

import os
import sys
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from ultralytics import YOLO


DEFAULT_MODEL = project_root / 'backend' / 'models' / 'yolo_driver_detection.pt'
DEFAULT_CONF = 0.4        
DEFAULT_IOU = 0.5
DEFAULT_FRAME_INTERVAL = 15  


class AutoLabeler:

    def __init__(self, model_path: str = str(DEFAULT_MODEL),
                 conf: float = DEFAULT_CONF,
                 iou: float = DEFAULT_IOU):
        print(f"Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.class_names = {0: 'safe_driving', 1: 'using_phone'}

    def label_image(self, image_path: str, output_dir: str = None, dry_run: bool = False):
        img = cv2.imread(image_path)
        if img is None:
            print(f"  [SKIP] Cannot read: {image_path}")
            return None

        results = self.model(img, conf=self.conf, iou=self.iou, verbose=False)[0]
        h, w = img.shape[:2]

        labels = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())

            cx = ((x1 + x2) / 2) / w
            cy = ((y1 + y2) / 2) / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h

            cx, cy = max(0, min(1, cx)), max(0, min(1, cy))
            bw, bh = max(0, min(1, bw)), max(0, min(1, bh))

            labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if dry_run:
            status = "DETECTED" if labels else "NO_DETECTION"
            print(f"  [{status}] {Path(image_path).name}: {len(labels)} objects")
            for l in labels:
                print(f"           {l}")
            return None

        if output_dir:
            os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
            os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

            img_out = os.path.join(output_dir, 'images', Path(image_path).name)
            label_out = os.path.join(output_dir, 'labels',
                                      Path(image_path).stem + '.txt')

            cv2.imwrite(img_out, img)
            with open(label_out, 'w') as f:
                f.write('\n'.join(labels))

            return img_out, label_out, len(labels)

        return None

    def label_images(self, input_dir: str, output_dir: str, dry_run: bool = False):
        image_exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        files = []
        for ext in image_exts:
            files.extend(glob.glob(os.path.join(input_dir, ext)))

        if not files:
            print(f"No images found in {input_dir}")
            return []

        print(f"Found {len(files)} images in {input_dir}")
        results_list = []
        for f in files:
            result = self.label_image(f, output_dir, dry_run)
            if result:
                results_list.append(result)

        detected = sum(1 for r in results_list if r and r[2] > 0)
        print(f"\nSummary: {detected}/{len(results_list)} images had detections")
        return results_list

    def label_video(self, video_path: str, output_dir: str,
                    frame_interval: int = DEFAULT_FRAME_INTERVAL,
                    dry_run: bool = False):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Cannot open video: {video_path}")
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        duration = total_frames / fps if fps > 0 else 0
        print(f"Video: {Path(video_path).name} ({total_frames} frames, {duration:.1f}s)")

        results_list = []
        frame_idx = 0
        saved_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_interval == 0:
                if not dry_run:
                    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
                    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)

                img_name = f"frame_{saved_idx:06d}.jpg"
                img_path = os.path.join(output_dir, 'images', img_name)

                if not dry_run:
                    cv2.imwrite(img_path, frame)

                result = self.label_image(img_path, output_dir, dry_run=False)
                if result:
                    results_list.append(result)
                    saved_idx += 1

                if saved_idx % 20 == 0 and not dry_run:
                    print(f"  Processed {saved_idx} frames...")

            frame_idx += 1

        cap.release()
        print(f"\nExtracted {saved_idx} frames from video")
        return results_list

    def label_youtube(self, youtube_url: str, output_dir: str, dry_run: bool = False):
        try:
            import yt_dlp
        except ImportError:
            print("YouTube download requires yt-dlp: pip install yt-dlp")
            print("Download the video manually first, then use --input with the local file")
            return []

        print(f"Downloading from YouTube: {youtube_url}")
        video_dir = Path(output_dir) / '_source_video'
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = str(video_dir / '%(title)s.%(ext)s')

        ydl_opts = {
            'format': 'best[height<=720]',
            'outtmpl': video_path,
            'quiet': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=not dry_run)
            downloaded_path = ydl.prepare_filename(info)

        if dry_run:
            print(f"  Would download: {info['title']}")
            return []

        video_files = list(video_dir.glob('*'))
        if not video_files:
            print("Download failed or file not found")
            return []

        actual_path = str(video_files[0])
        print(f"Downloaded: {actual_path}")
        return self.label_video(actual_path, output_dir, dry_run=False)


def merge_datasets(source_dir: str, target_dir: str, min_objects: int = 0):
    source = Path(source_dir)
    target = Path(target_dir)

    data_yaml = target / 'data.yaml'
    if data_yaml.exists():
        print(f"Target dataset: {target_dir}")
    else:
        print(f"Warning: {data_yaml} not found. Target may be invalid.")

    train_img_dir = target / 'train' / 'images'
    train_lbl_dir = target / 'train' / 'labels'
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_lbl_dir.mkdir(parents=True, exist_ok=True)

    existing = set(f.stem for f in train_img_dir.glob('*'))

    new_images = list((source / 'images').glob('*'))
    added = 0
    for img_path in new_images:
        lbl_path = source / 'labels' / (img_path.stem + '.txt')

        if not lbl_path.exists():
            continue
        if img_path.stem in existing:
            continue

        with open(lbl_path) as f:
            label_lines = [l.strip() for l in f if l.strip()]
        if len(label_lines) < min_objects:
            continue

        img_dest = train_img_dir / img_path.name
        lbl_dest = train_lbl_dir / (img_path.stem + '.txt')

        import shutil
        shutil.copy2(str(img_path), str(img_dest))
        shutil.copy2(str(lbl_path), str(lbl_dest))
        added += 1

    print(f"\nAdded {added} new images to {target_dir}/train/")
    print(f"Total train images now: {len(list(train_img_dir.glob('*')))}")
    return added


def review_labels(data_dir: str, max_samples: int = 20):
    import shutil
    data_dir = Path(data_dir)
    img_dir = data_dir / 'images'
    lbl_dir = data_dir / 'labels'
    keep_dir = data_dir / '_reviewed_keep'
    delete_dir = data_dir / '_reviewed_delete'

    images = sorted(img_dir.glob('*'))
    if not images:
        print("No images to review")
        return

    print(f"Reviewing {len(images)} images (max {max_samples})...")
    print("  Press 'y' → keep    'n' → delete    'q' → quit")
    print("  Press SPACE → next (no action)")

    reviewed = 0
    for img_path in images:
        if reviewed >= max_samples:
            break

        lbl_path = lbl_dir / (img_path.stem + '.txt')
        if not lbl_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id, cx, cy, bw, bh = map(float, parts)
                    x1 = int((cx - bw/2) * w)
                    y1 = int((cy - bh/2) * h)
                    x2 = int((cx + bw/2) * w)
                    y2 = int((cy + bh/2) * h)
                    color = (0, 0, 255) if int(cls_id) == 1 else (0, 255, 0)
                    label = f"phone" if int(cls_id) == 1 else "safe"
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(img, label, (x1, max(20, y1-5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Review Auto-Labels (y=keep, n=delete, q=quit)", img)
        key = cv2.waitKey(0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('y'):
            keep_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(img_path), str(keep_dir / img_path.name))
            shutil.copy2(str(lbl_path), str(keep_dir / (img_path.stem + '.txt')))
            print(f"  [KEEP] {img_path.name}")
            reviewed += 1
        elif key == ord('n'):
            delete_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(img_path), str(delete_dir / img_path.name))
            shutil.move(str(lbl_path), str(delete_dir / (img_path.stem + '.txt')))
            print(f"  [DEL]  {img_path.name}")
            reviewed += 1
        else:
            print(f"  [SKIP] {img_path.name}")

    cv2.destroyAllWindows()
    print(f"\nReviewed {reviewed} images")
    keep_count = len(list((keep_dir).glob('*'))) if keep_dir.exists() else 0
    delete_count = len(list((delete_dir).glob('*'))) if delete_dir.exists() else 0
    if keep_count:
        print(f"  Kept:   {keep_count//2} images (in {keep_dir})")
    if delete_count:
        print(f"  Deleted: {delete_count//2} images (in {delete_dir})")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Auto-label tool for phone-using detection')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input path: image dir / video file / YouTube URL')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output directory for labeled data')
    parser.add_argument('--model', '-m', type=str, default=str(DEFAULT_MODEL),
                        help=f'Model path (default: {DEFAULT_MODEL})')
    parser.add_argument('--conf', '-c', type=float, default=DEFAULT_CONF,
                        help=f'Confidence threshold (default: {DEFAULT_CONF})')
    parser.add_argument('--video', '-v', action='store_true',
                        help='Input is a video file')
    parser.add_argument('--youtube', '-yt', action='store_true',
                        help='Input is a YouTube URL')
    parser.add_argument('--frame-interval', '-f', type=int, default=DEFAULT_FRAME_INTERVAL,
                        help=f'Frame interval for video (default: {DEFAULT_FRAME_INTERVAL})')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Dry run: show detections without saving')
    parser.add_argument('--merge', action='store_true',
                        help='Merge results into existing dataset')
    parser.add_argument('--review', action='store_true',
                        help='Review auto-labeled images manually')
    parser.add_argument('--merge-target', type=str,
                        default=str(project_root / 'datasets' / 'phone-using-detection'),
                        help='Target dataset for merge')
    parser.add_argument('--min-objects', type=int, default=1,
                        help='Min objects per image for merge (default: 1)')

    args = parser.parse_args()

    labeler = AutoLabeler(model_path=args.model, conf=args.conf, iou=DEFAULT_IOU)

    if args.youtube:
        results = labeler.label_youtube(args.input, args.output, dry_run=args.dry_run)
    elif args.video:
        results = labeler.label_video(args.input, args.output,
                                       frame_interval=args.frame_interval,
                                       dry_run=args.dry_run)
    else:
        results = labeler.label_images(args.input, args.output, dry_run=args.dry_run)

    if not args.dry_run and results:
        print(f"\nTotal: {len(results)} labeled images saved to {args.output}")

    if args.review:
        review_labels(args.output)

    if args.merge and not args.dry_run:
        merge_datasets(args.output, args.merge_target, min_objects=args.min_objects)

    print("\nDone!")
