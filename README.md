# Multimodal glaucoma classification

Faculty-supervised research project at BML Munjal University, March to July 2026.

The goal is to grade glaucoma (mild, moderate, severe) for a patient using four kinds of clinical data
together: fundus photographs, OCT scans, visual-field reports and RNFL/GCC thickness measurements.
The dataset has 171 patients.

## What is here

| Folder | Contents |
|---|---|
| `Multimodal Model/` | The four-branch model. `generate_multimodal_dataset.py` builds the dataset; `program/build_multimodal_model.py` and `program/multimodal_model.ipynb` train and evaluate it. `external resources/dataset_links.md` lists the public datasets used for pre-training the image branches. |
| `Oct Model/` | OCT-only models: `binary-class-unet-model.ipynb` (glaucoma or not) and `multi-class-unet-model.ipynb` (severity). `generate_augmented_dataset.py` augments the training images only. |

Patient data is not included.

## Results

The first version scored very high, and that turned out to be a leak: augmented copies of the same
patient's images were landing in both the training and the test set. After splitting strictly by patient
and keeping augmentation inside the training set only:

| Model | Test accuracy, 29 held-out patients |
|---|---|
| End-to-end neural model | 66% |
| Random Forest on the same features | 72% |
| Final model: network as feature extractor + gradient-boosted trees | **79%** |

The neural model reached about 92% on validation but 66% on unseen patients, so the final model uses the
network only to extract features and lets a tree-based classifier make the decision.

## Limitations

Small dataset from one source, no external validation set, no explainability analysis yet.
This is a research prototype, not a clinical tool.

## Running

The notebooks were run on Kaggle with a T4 GPU. Install `Oct Model/requirements.txt`, point the data
paths at your copy of the dataset, and run the notebooks top to bottom.
