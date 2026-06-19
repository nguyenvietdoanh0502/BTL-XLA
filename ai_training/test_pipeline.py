
import sys
import os
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai_training.pipeline_stage3 import PhoneDetectionPipeline
import cv2

def main():
    current_dir = Path(__file__).parent
    model_path = current_dir.parent / 'backend' / 'models' / 'yolo_driver_detection.pt'
    input_folder = current_dir / 'test_images'
    output_folder = current_dir / 'test_results_pipeline'

    output_folder.mkdir(exist_ok=True)

    print(f"Model: {model_path}")
    print(f"Input: {input_folder}")
    print(f"Output: {output_folder}")


    pipeline = PhoneDetectionPipeline(
        model_path=str(model_path),
        yolo_conf=0.45,
        yolo_iou=0.5,
        temporal_window=3,
        alarm_threshold=2
    )
    pipeline.disable_smoothing() 

    image_extensions = ['*.jpg', '*.jpeg', '*.png']
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(input_folder.glob(ext)))

    if not image_files:
        print(f"No test images found in {input_folder}")
        print("Please add images and run again.")
        return

    print(f"Found {len(image_files)} images. Running pipeline...")

    for img_path in sorted(image_files):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Cannot read file: {img_path.name}")
            continue


        annotated, pred = pipeline.process_frame(frame)


        out_path = output_folder / f"pipeline_{img_path.name}"
        cv2.imwrite(str(out_path), annotated)

        state_str = pred.state.value.replace('_', ' ').title()
        print(f"[{state_str:20s}] conf={pred.confidence:.3f} | {img_path.name}")

    print(f"\nDone! Results saved to: {output_folder}/")

if __name__ == '__main__':
    main()
