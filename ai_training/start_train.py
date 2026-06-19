
import os, sys, warnings
warnings.filterwarnings('ignore')


import numpy as np
if not hasattr(np, 'trapz'):
    np.trapz = np.trapezoid
    print('[PATCH] numpy.trapz -> trapezoid')

def clean_dataset(data_dir):
    """Remove images without valid labels and empty labels."""
    for split in ['train', 'valid', 'test']:
        img_dir = os.path.join(data_dir, split, 'images')
        lbl_dir = os.path.join(data_dir, split, 'labels')
        removed = 0
        if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
            continue
        for fname in os.listdir(img_dir):
            stem = os.path.splitext(fname)[0]
            img_path = os.path.join(img_dir, fname)
            lbl_path = os.path.join(lbl_dir, stem + '.txt')
            if not os.path.exists(lbl_path):
                os.remove(img_path)
                removed += 1
                continue
            with open(lbl_path) as f:
                content = f.read().strip()
            if not content:
                os.remove(img_path)
                os.remove(lbl_path)
                removed += 1
        count = len(os.listdir(img_dir))
        print(f'  [{split}] {count} images, {removed} removed')

    yaml_path = os.path.join(data_dir, 'data.yaml')
    if not os.path.exists(yaml_path):
        with open(yaml_path, 'w') as f:
            f.write("train: train/images\n")
            f.write("val: valid/images\n")
            f.write("test: test/images\n")
            f.write("nc: 2\n")
            f.write("names: ['safe_driving', 'using_phone']\n")
        print(f'  [INFO] Created {yaml_path}')

for d in ['datasets/phone-using-detection',
          'datasets/phone-using-detection-augmented']:
    path = os.path.join(os.path.dirname(__file__), '..', d)
    if os.path.isdir(path):
        print(f'Cleaning: {d}')
        clean_dataset(path)

print('\nStarting training...')
exec(open(os.path.join(os.path.dirname(__file__), 'train_enhanced.py')).read())
