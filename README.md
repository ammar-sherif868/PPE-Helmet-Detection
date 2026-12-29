# PPE Helmet Detection (Construction Site Safety)

Deep learning pipeline for detecting Personal Protective Equipment (hard-hat / helmet compliance) on construction sites using binary image classification (`helmet` vs. `no_helmet`).

## Dataset

- **Raw source (`dataset_raw/`)**: 5,000 images with Pascal VOC XML annotations (25,502 bounding boxes: 18,966 `helmet`, 5,785 `head` → `no_helmet`, 751 `person` ignored).
- **Cropped objects (`dataset_processed/`)**: **17,078** valid crops (≥ 20×20 px) — **13,443** `helmet` (78.7%) and **3,635** `no_helmet` (21.3%), a **~3.7:1 class imbalance**.
- **Leak-free splitting & augmentation (`dataset_split/`)**:
  - Crops are grouped **globally by source image** before splitting 70% / 15% / 15% (verified **0 source-image overlap** across train, validation, and test).
  - Offline augmentation (horizontal flip, brightness jitter, rotation) is applied **only to the training split's minority class** (`no_helmet`), bringing training balance from 2,475 → 9,900 `no_helmet` vs. 9,356 `helmet`.

| Split | `helmet` | `no_helmet` | Total Images | Unique Source Photos |
| :--- | ---: | ---: | ---: | ---: |
| **Train** (after minority aug) | 9,356 | 9,900 *(2,475 base)* | **19,256** | 3,252 |
| **Validation** | 2,045 | 624 | **2,669** | 697 |
| **Test** | 2,042 | 536 | **2,578** | 698 |

## Model Results (Leak-Free Test Set, n = 2,578, 5 Epochs)

Positive class for Precision / Recall / F1 is `no_helmet` (safety violation detection):

| Model | Parameters | Accuracy | Precision | Recall | F1-Score (`no_helmet`) | Macro F1 | ROC AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MobileNetV2 (Transfer Learning)** | 2.43M | 94.41% | 81.72% | 94.22% | 87.52% | 0.92 | 0.9884 |
| **Custom CNN (Scratch)** | 11.18M | 95.31% | 87.25% | 90.67% | 88.93% | 0.93 | 0.9875 |

> MobileNetV2 uses ~4.6× fewer parameters than the custom CNN and achieves higher recall on `no_helmet` violations (94.22% vs. 90.67%) plus higher ROC AUC (0.9884), making it well-suited for real-time webcam/edge deployment (`deployment/webcam_demo.py`).

## Project Structure

```text
PPE_Project/
├── preprocessing/
│   ├── clean_dataset.py          # Validate raw image/XML pairs & class counts
│   ├── parse_xml.py              # Pascal VOC XML parser utility
│   ├── visualize_annotations.py  # Draw bounding boxes on a sample image
│   ├── crop_objects.py           # Crop helmet/head regions deterministically
│   ├── normalize_images.py       # Resize crops to 224x224
│   ├── split_dataset.py          # Global source-image 70/15/15 split (before aug)
│   ├── augmentation.py           # Training-only augmentation for minority class
│   ├── build_final_dataset.py    # Optional merged dataset builder
│   └── validate_dataset.py       # Check for corrupted images
├── models/
│   ├── mobilenet_transfer.py     # MobileNetV2 transfer learning
│   └── CNN_scratch.py            # 3-block custom CNN from scratch
├── evaluation/
│   └── evaluate_all_models.py    # Metrics, confusion matrices, ROC curves, reports
├── deployment/
│   └── webcam_demo.py            # Real-time OpenCV webcam inference (RGB)
├── saved_models/                 # Trained .keras checkpoints
├── outputs/                      # Confusion matrices, ROC curves, text reports
└── requirements.txt
```

## Setup & Usage

```bash
pip install -r requirements.txt
```

### 1. Data Preparation (Leak-Free Pipeline)
```bash
python preprocessing/clean_dataset.py
python preprocessing/crop_objects.py
python preprocessing/normalize_images.py
python preprocessing/split_dataset.py
python preprocessing/augmentation.py
python preprocessing/validate_dataset.py
```

### 2. Model Training
```bash
python models/mobilenet_transfer.py
python models/CNN_scratch.py
```

### 3. Evaluation
```bash
python evaluation/evaluate_all_models.py
```

### 4. Real-Time Webcam Demo
```bash
python deployment/webcam_demo.py
```
Press `q` to quit the webcam window.
