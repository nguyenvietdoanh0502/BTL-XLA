

import os
import sys
import argparse
import glob
import random
import shutil
from pathlib import Path
import cv2
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))



def read_yolo_label(label_path: str, img_w: int, img_h: int):
    """Read YOLO label file, return list of (cls_id, x1, y1, x2, y2) in pixel coords."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = int((cx - bw / 2) * img_w)
            y1 = int((cy - bh / 2) * img_h)
            x2 = int((cx + bw / 2) * img_w)
            y2 = int((cy + bh / 2) * img_h)
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def write_yolo_label(boxes, label_path: str, img_w: int, img_h: int):
    """Write YOLO label file from pixel boxes."""
    lines = []
    for cls_id, x1, y1, x2, y2 in boxes:
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        bw = (x2 - x1) / img_w
        bh = (y2 - y1) / img_h
        cx = max(0, min(1, cx))
        cy = max(0, min(1, cy))
        bw = max(0.001, min(1, bw))
        bh = max(0.001, min(1, bh))
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    with open(label_path, 'w') as f:
        f.write('\n'.join(lines))


def box_in_image(x1, y1, x2, y2, w, h, margin=0):
    """Check if box is within image bounds (with optional margin)."""
    return (x1 >= -margin and y1 >= -margin and x2 < w + margin and y2 < h + margin)


def augment_brightness_contrast(img, boxes):
    """Random brightness and contrast."""
    alpha = 1.0 + random.uniform(-0.3, 0.3)  
    beta = random.randint(-40, 40)            
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return img, boxes


def augment_hsv(img, boxes):
    """Random HSV shift."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 0] += random.uniform(-30, 30)  
    hsv[:, :, 1] *= random.uniform(0.5, 1.5) 
    hsv[:, :, 2] *= random.uniform(0.6, 1.4) 
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return img, boxes


def augment_fliplr(img, boxes):

    h, w = img.shape[:2]
    img = cv2.flip(img, 1)
    flipped = []
    for cls_id, x1, y1, x2, y2 in boxes:
        new_x1 = w - x2
        new_x2 = w - x1
        flipped.append((cls_id, new_x1, y1, new_x2, y2))
    return img, flipped


def augment_gaussian_blur(img, boxes):

    ksize = random.choice([3, 5, 7])
    img = cv2.GaussianBlur(img, (ksize, ksize), 0)
    return img, boxes


def augment_noise(img, boxes):

    noise = np.random.randn(*img.shape) * random.randint(5, 25)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, boxes


def augment_rotate(img, boxes, max_angle=10):

    h, w = img.shape[:2]
    angle = random.uniform(-max_angle, max_angle)
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    rotated = []
    for cls_id, x1, y1, x2, y2 in boxes:
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        ones = np.ones((4, 1))
        corners_h = np.hstack([corners, ones])
        new_corners = M @ corners_h.T
        new_corners = new_corners.T

        new_x1 = max(0, int(np.min(new_corners[:, 0])))
        new_y1 = max(0, int(np.min(new_corners[:, 1])))
        new_x2 = min(w, int(np.max(new_corners[:, 0])))
        new_y2 = min(h, int(np.max(new_corners[:, 1])))

        if new_x2 > new_x1 and new_y2 > new_y1:
            rotated.append((cls_id, new_x1, new_y1, new_x2, new_y2))

    return img, rotated


def augment_crop(img, boxes, crop_ratio=(0.7, 0.95)):

    h, w = img.shape[:2]
    scale = random.uniform(*crop_ratio)
    new_w, new_h = int(w * scale), int(h * scale)
    x_offset = random.randint(0, w - new_w) if w > new_w else 0
    y_offset = random.randint(0, h - new_h) if h > new_h else 0

    img = img[y_offset:y_offset + new_h, x_offset:x_offset + new_w]

    cropped = []
    for cls_id, x1, y1, x2, y2 in boxes:
        nx1 = x1 - x_offset
        ny1 = y1 - y_offset
        nx2 = x2 - x_offset
        ny2 = y2 - y_offset
        if nx2 > 0 and ny2 > 0 and nx1 < new_w and ny1 < new_h:
            nx1 = max(0, nx1)
            ny1 = max(0, ny1)
            nx2 = min(new_w, nx2)
            ny2 = min(new_h, ny2)
            if nx2 > nx1 and ny2 > ny1 and (nx2 - nx1) * (ny2 - ny1) > 100:
                cropped.append((cls_id, nx1, ny1, nx2, ny2))

    return img, cropped



AUGMENTATIONS = [
    ("brightness_contrast", augment_brightness_contrast),
    ("hsv_shift", augment_hsv),
    ("fliplr", augment_fliplr),
    ("gaussian_blur", augment_gaussian_blur),
    ("noise", augment_noise),
    ("rotate", augment_rotate),
    ("crop", augment_crop),
]


def augment_image(image_path: str, label_path: str, output_dir: str,
                  aug_list: list = None, num_variants: int = 3):

    if aug_list is None:
        aug_list = AUGMENTATIONS

    img = cv2.imread(image_path)
    if img is None:
        return []
    h, w = img.shape[:2]

    boxes = read_yolo_label(label_path, w, h)
    if not boxes:
        return []

    stem = Path(image_path).stem
    results = []

    for variant in range(num_variants):
        aug_img = img.copy()
        aug_boxes = boxes.copy()


        selected = random.sample(aug_list, random.randint(2, 3))
        aug_names = []
        for name, func in selected:
            try:
                aug_img, aug_boxes = func(aug_img, aug_boxes)
                aug_names.append(name)
            except Exception as e:
                pass

        if not aug_boxes:
            continue


        new_stem = f"{stem}_aug_{variant}_{'_'.join(aug_names)}"
        img_out = os.path.join(output_dir, 'images', f"{new_stem}.jpg")
        lbl_out = os.path.join(output_dir, 'labels', f"{new_stem}.txt")

        cv2.imwrite(img_out, aug_img)
        write_yolo_label(aug_boxes, lbl_out, aug_img.shape[1], aug_img.shape[0])
        results.append((img_out, lbl_out, len(aug_boxes)))

    return results


def augment_split(split_dir: str, output_split_dir: str,
                  aug_list: list = None, num_variants: int = 3,
                  balance: bool = False):

    img_dir = Path(split_dir) / 'images'
    lbl_dir = Path(split_dir) / 'labels'
    out_img = Path(output_split_dir) / 'images'
    out_lbl = Path(output_split_dir) / 'labels'
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob('*'))
    total_new = 0

    print(f"  Processing {len(images)} images...")


    if balance:
        class_counts = {0: 0, 1: 0}
        for img_path in images:
            lbl_path = lbl_dir / (img_path.stem + '.txt')
            if lbl_path.exists():
                with open(lbl_path) as f:
                    for line in f:
                        if line.strip():
                            cls_id = int(line.strip().split()[0])
                            class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
        max_count = max(class_counts.values()) if class_counts else 0
        print(f"  Class distribution: {class_counts}")

    for img_path in images:
        lbl_path = lbl_dir / (img_path.stem + '.txt')

        if balance:

            cls_count = 0
            if lbl_path.exists():
                with open(lbl_path) as f:
                    cls_count = sum(1 for l in f if l.strip())
            if cls_count > 0 and max_count > 0:
                var_count = max(num_variants,
                                int(num_variants * max_count / (cls_count + 1)))
            else:
                var_count = num_variants
        else:
            var_count = num_variants

        results = augment_image(str(img_path), str(lbl_path),
                                 str(output_split_dir), aug_list, var_count)
        total_new += len(results)

    return total_new



def main():
    parser = argparse.ArgumentParser(description='Augment YOLO dataset')
    parser.add_argument('--input', '-i', required=True,
                        help='Input dataset directory (with train/valid/test)')
    parser.add_argument('--output', '-o', required=True,
                        help='Output dataset directory')
    parser.add_argument('--splits', '-s', nargs='+', default=['train'],
                        help='Splits to augment (default: train)')
    parser.add_argument('--num-variants', '-n', type=int, default=3,
                        help='Number of augmented variants per image (default: 3)')
    parser.add_argument('--balance', '-b', action='store_true',
                        help='Balance classes by augmenting rare class more')
    parser.add_argument('--list', action='store_true',
                        help='List available augmentations and exit')

    args = parser.parse_args()

    if args.list:
        print("Available augmentations:")
        for name, _ in AUGMENTATIONS:
            print(f"  - {name}")
        return

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    for split_name in args.splits:
        split_in = input_dir / split_name
        split_out = output_dir / split_name

        if not split_in.exists():
            print(f"Split '{split_name}' not found in {input_dir}, skipping")
            continue

        print(f"Augmenting split: {split_name}")
        total = augment_split(str(split_in), str(split_out),
                              num_variants=args.num_variants,
                              balance=args.balance)

        for ext in ['*.jpg', '*.jpeg', '*.png']:
            for f in (split_in / 'images').glob(ext):
                shutil.copy2(str(f), str(split_out / 'images' / f.name))
        for f in (split_in / 'labels').glob('*.txt'):
            shutil.copy2(str(f), str(split_out / 'labels' / f.name))

        orig_count = len(list((split_in / 'images').glob('*')))
        final_count = len(list((split_out / 'images').glob('*')))
        print(f"  Original: {orig_count} → Final: {final_count} (+{total} augmented)")

    for split_name in ['valid', 'test']:
        if (input_dir / split_name).exists():
            split_out = output_dir / split_name
            if not split_out.exists():
                shutil.copytree(str(input_dir / split_name), str(split_out))

    if (input_dir / 'data.yaml').exists():
        shutil.copy2(str(input_dir / 'data.yaml'), str(output_dir / 'data.yaml'))

    print(f"\nDone! Augmented dataset saved to {output_dir}")


if __name__ == '__main__':
    main()
