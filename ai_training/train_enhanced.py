

import os
import sys
import torch
from ultralytics import YOLO

current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.abspath(os.path.join(current_dir,
    '../datasets/phone-using-detection-augmented/data.yaml'))

def main():
    print(f"Loading data from: {data_path}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")


    model = YOLO('yolov8s.pt')
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")


    results = model.train(
        data=data_path,
        epochs=200,
        imgsz=640,
        batch=8,
        patience=30,
        device=0,
        workers=4,
        amp=True,                         


        augment=True,
        mosaic=1.0,
        mixup=0.5,
        degrees=15.0,
        scale=0.5,
        shear=10.0,
        perspective=0.0005,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,


        optimizer='AdamW',
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        cos_lr=True,

        label_smoothing=0.05,


        project='runs',
        name='model_v2_enhanced',
        exist_ok=False,
        val=True,
    )


    best_model_path = os.path.join('runs', 'model_v2_enhanced', 'weights', 'best.pt')
    if os.path.exists(best_model_path):
        print(f"\nBest model saved at: {best_model_path}")
        onnx_path = model.export(format='onnx', imgsz=640)
        print(f"Exported to ONNX: {onnx_path}")

if __name__ == '__main__':
    main()
