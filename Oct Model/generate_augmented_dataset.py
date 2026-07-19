"""
generate_augmented_dataset.py
------------------------------
Generates a 6x augmented dataset from the original 303 OCT images,
matching the paper's augmentation specification exactly:
  - Rotation: ±20°
  - Zoom: ±15%
  - Shear: ±10°
  - Translation: 15% horizontal, 10% vertical
  - Brightness: 85–115%
  - Horizontal flip
  - Channel shift: ±10

Original:  303 images (100 Control + 203 Glaucoma)
Output:  1,818 images (303 × 6) — 1 original + 5 augmented per image

Run this once from your terminal (with glaucoma_env activated):
  cd "/home/kartikey/Downloads/Glaucoma Thesis"
  python3 generate_augmented_dataset.py
"""

import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, array_to_img

# ── Paths ──────────────────────────────────────────────────────────────────────
THESIS_ROOT   = "/home/kartikey/Downloads/Glaucoma Thesis"
CONTROL_SRC   = os.path.join(THESIS_ROOT, "Control")
GLAUCOMA_SRC  = os.path.join(THESIS_ROOT, "Glaucoma")
AUG_ROOT      = os.path.join(THESIS_ROOT, "Augmented")
CONTROL_OUT   = os.path.join(AUG_ROOT, "Control")
GLAUCOMA_OUT  = os.path.join(AUG_ROOT, "Glaucoma")

# ── Create output folders ──────────────────────────────────────────────────────
os.makedirs(CONTROL_OUT,  exist_ok=True)
os.makedirs(GLAUCOMA_OUT, exist_ok=True)

# ── Augmentation pipeline (exact paper spec) ───────────────────────────────────
aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    shear_range=10,
    width_shift_range=0.15,
    height_shift_range=0.10,
    brightness_range=[0.85, 1.15],
    channel_shift_range=10,
    horizontal_flip=True,
    fill_mode='nearest'
)

AUGMENTATIONS_PER_IMAGE = 5   # 1 original + 5 augmented = 6x total
IMG_SIZE = (512, 512)         # Save at 512x512 (paper spec); model will resize to 224

def augment_folder(src_folder, out_folder, folder_label):
    files = [f for f in os.listdir(src_folder) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    print(f"\n[{folder_label}] Found {len(files)} original images → generating {len(files) * 6} total")

    for idx, fname in enumerate(files):
        src_path = os.path.join(src_folder, fname)
        img = cv2.imread(src_path)
        if img is None:
            print(f"  ⚠ Could not read: {fname}, skipping.")
            continue

        # Resize to 512x512
        img = cv2.resize(img, IMG_SIZE)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 1. Save the original image
        base_name = os.path.splitext(fname)[0]
        orig_out = os.path.join(out_folder, f"{base_name}_orig.jpg")
        cv2.imwrite(orig_out, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

        # 2. Generate 5 augmented versions
        img_array = img_to_array(img_rgb)
        img_array = np.expand_dims(img_array, axis=0)   # (1, H, W, 3)

        aug_iter = aug.flow(img_array, batch_size=1)
        for aug_idx in range(AUGMENTATIONS_PER_IMAGE):
            aug_img = next(aug_iter)[0].astype(np.uint8)
            aug_out = os.path.join(out_folder, f"{base_name}_aug{aug_idx+1}.jpg")
            cv2.imwrite(aug_out, cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))

        if (idx + 1) % 20 == 0 or (idx + 1) == len(files):
            print(f"  Processed {idx+1}/{len(files)} images...")

    final_count = len([f for f in os.listdir(out_folder) if f.endswith('.jpg')])
    print(f"  Done. {out_folder} now has {final_count} images.")

# ── Run augmentation ───────────────────────────────────────────────────────────
print("=" * 60)
print("Augmented Dataset Generator")
print("Paper spec: 1 original + 5 augmented = 6x per image")
print("=" * 60)

augment_folder(CONTROL_SRC,  CONTROL_OUT,  "Control")
augment_folder(GLAUCOMA_SRC, GLAUCOMA_OUT, "Glaucoma")

# ── Summary ────────────────────────────────────────────────────────────────────
ctrl_total  = len(os.listdir(CONTROL_OUT))
glauc_total = len(os.listdir(GLAUCOMA_OUT))
print("\n" + "=" * 60)
print("DONE")
print(f"  Augmented/Control  : {ctrl_total}  images  (expect 600)")
print(f"  Augmented/Glaucoma : {glauc_total} images  (expect 1218)")
print(f"  Total              : {ctrl_total + glauc_total} images  (expect 1818)")
print(f"\nNext step:")
print(f"  Update CONTROL_PATH and GLAUCOMA_PATH in my_binary_unet.ipynb")
print(f"  to point to:")
print(f"    {CONTROL_OUT}")
print(f"    {GLAUCOMA_OUT}")
print("=" * 60)
