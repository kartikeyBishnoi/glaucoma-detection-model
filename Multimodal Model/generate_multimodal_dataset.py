"""
generate_multimodal_dataset.py
-------------------------------
Generates an augmented dataset from the raw multimodal images
in the 'images/Glaucoma AI Project 1' folder.

What this script does:
  - Reads Fundus images (Mild, Moderate, Severe) from the images folder
  - Reads HVF images (Mild, Moderate, Severe) from the images folder
  - Copies the RNFL and GCC Excel file across
  - Augments each class to 630 images (1 original + augmented copies)
    to balance the classes before training on Kaggle

Output folder structure (upload the whole 'Augmented_Multimodal' folder to Kaggle):
  Augmented_Multimodal/
    Fundus/
      Mild/      (630 images)
      Moderate/  (630 images)
      Severe/    (630 images)
    HVF/
      Mild/      (630 images)
      Moderate/  (630 images)
      Severe/    (630 images)
    RNFL_GCC/
      Glaucoma AI.xlsx

Run this once from your terminal with glaucoma_env activated:
  cd "/home/kartikey/Downloads/Glaucoma Thesis/Multimodal Model"
  conda activate glaucoma_env
  python3 generate_multimodal_dataset.py
"""

import os
import shutil
import cv2
import numpy as np
import pydicom
import fitz  # PyMuPDF
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array

# ── Source paths ───────────────────────────────────────────────────────────────
ROOT = "/home/kartikey/Downloads/Glaucoma Thesis/Multimodal Model"
IMAGES_ROOT = os.path.join(ROOT, "images", "Glaucoma AI Project 1")

FUNDUS_SRC = os.path.join(IMAGES_ROOT, "Fundus image")
HVF_SRC    = os.path.join(IMAGES_ROOT, "HVF ")   # note the trailing space in folder name
RNFL_SRC   = os.path.join(IMAGES_ROOT, "RNFL and GCC data", "Glaucoma AI.xlsx")

# ── Output paths ───────────────────────────────────────────────────────────────
AUG_ROOT    = os.path.join(ROOT, "Augmented_Multimodal")
FUNDUS_OUT  = os.path.join(AUG_ROOT, "Fundus")
HVF_OUT     = os.path.join(AUG_ROOT, "HVF")
RNFL_OUT    = os.path.join(AUG_ROOT, "RNFL_GCC")

CLASSES = ["Mild", "Moderate", "Severe"]

TARGET_PER_CLASS = 630   # how many images per class after augmentation
IMG_SIZE = (224, 224)    # resize all images to 224x224 for the model

# ── Augmentation pipeline ──────────────────────────────────────────────────────
# These transforms are chosen carefully for medical fundus and HVF images.
# No vertical flip - it is not clinically valid for these image types.
# No aggressive colour jitter - colour carries diagnostic information.
aug = ImageDataGenerator(
    rotation_range=15,
    zoom_range=0.10,
    width_shift_range=0.10,
    height_shift_range=0.10,
    brightness_range=[0.90, 1.10],
    horizontal_flip=True,
    fill_mode='reflect'
)

# ── Helper functions ───────────────────────────────────────────────────────────
def make_dirs():
    for cls in CLASSES:
        os.makedirs(os.path.join(FUNDUS_OUT, cls), exist_ok=True)
        os.makedirs(os.path.join(HVF_OUT, cls),    exist_ok=True)
    os.makedirs(RNFL_OUT, exist_ok=True)

def load_source_image(file_path):
    # Support loading both standard images and encapsulated DICOM PDFs
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.dcm':
        try:
            ds = pydicom.dcmread(file_path)
            pdf_data = ds.EncapsulatedDocument
            doc = fitz.open(stream=pdf_data, filetype='pdf')
            page = doc.load_page(0)
            pix = page.get_pixmap()
            img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            return img_bgr
        except Exception as e:
            print(f"  Error loading DICOM file {file_path}: {e}")
            return None
    else:
        return cv2.imread(file_path)

def augment_folder(src_folder, out_folder, class_name, modality_label):
    src = os.path.join(src_folder, class_name)
    out = os.path.join(out_folder, class_name)

    if not os.path.exists(src):
        print(f"  Warning: source folder not found: {src}")
        return

    # Look for both standard images and DICOM files
    files = [f for f in os.listdir(src) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.dcm'))]
    n_orig = len(files)

    if n_orig == 0:
        print(f"  Warning: no images found in {src}")
        return

    print(f"\n  [{modality_label} / {class_name}] Found {n_orig} original images")

    written = 0

    # First: copy all originals as they are (resized)
    for fname in files:
        img = load_source_image(os.path.join(src, fname))
        if img is None:
            continue
        img = cv2.resize(img, IMG_SIZE)
        out_name = os.path.join(out, f"orig_{os.path.splitext(fname)[0]}.jpg")
        cv2.imwrite(out_name, img)
        written += 1

    # Then: generate augmented copies until we reach TARGET_PER_CLASS
    aug_counter = 0
    all_paths = [os.path.join(src, f) for f in files]

    while written < TARGET_PER_CLASS:
        src_path = all_paths[aug_counter % n_orig]
        img = load_source_image(src_path)
        if img is None:
            aug_counter += 1
            continue

        img = cv2.resize(img, IMG_SIZE)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_array = np.expand_dims(img_to_array(img_rgb), axis=0)

        aug_img = next(aug.flow(img_array, batch_size=1))[0].astype(np.uint8)
        aug_bgr = cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR)

        out_name = os.path.join(out, f"aug_{written:04d}.jpg")
        cv2.imwrite(out_name, aug_bgr)
        written += 1
        aug_counter += 1

    final = len([f for f in os.listdir(out) if f.endswith('.jpg')])
    print(f"    {n_orig} original -> {final} total (target was {TARGET_PER_CLASS})")

# ── Run ────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Multimodal Dataset Augmentation")
print(f"Target: {TARGET_PER_CLASS} images per class per modality")
print("=" * 60)

make_dirs()

# Augment Fundus images
print("\nProcessing Fundus images...")
for cls in CLASSES:
    augment_folder(FUNDUS_SRC, FUNDUS_OUT, cls, "Fundus")

# Augment HVF images
print("\nProcessing HVF images...")
for cls in CLASSES:
    augment_folder(HVF_SRC, HVF_OUT, cls, "HVF")

# Copy the RNFL/GCC Excel file as-is (not augmented, it is numerical data)
print("\nCopying RNFL and GCC data...")
if os.path.exists(RNFL_SRC):
    shutil.copy2(RNFL_SRC, os.path.join(RNFL_OUT, "Glaucoma AI.xlsx"))
    print(f"  Copied Glaucoma AI.xlsx to {RNFL_OUT}")
else:
    print(f"  Warning: RNFL file not found at {RNFL_SRC}")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DONE")
total = 0
for modality, out_dir in [("Fundus", FUNDUS_OUT), ("HVF", HVF_OUT)]:
    for cls in CLASSES:
        folder = os.path.join(out_dir, cls)
        count = len(os.listdir(folder)) if os.path.exists(folder) else 0
        total += count
        print(f"  {modality}/{cls}: {count} images")

print(f"\n  Total image files: {total}")
print(f"\nNext step:")
print(f"  Zip the Augmented_Multimodal folder and upload it")
print(f"  to Kaggle as a new private dataset.")
print(f"  The Kaggle notebook will read from /kaggle/input/glaucoma-multimodal/")
print("=" * 60)
