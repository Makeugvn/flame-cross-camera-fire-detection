# Cross-Camera UAV Fire Detection on the FLAME Benchmark

Training and evaluation notebook accompanying the paper:

> **Cross-camera fire detection from UAV imagery with compact convolutional networks: scene confounding, label ambiguity and operating limits in the FLAME benchmark**  
> Mark Giovani Medaraluase, Abshan Ghaniya Mukti, Abdel Nabil Isra, Rayhan Ahmad Darmawan, Ardra Aghfarrel Setiyono, Haidar Rahman, and Nazrul Effendy  
> Faculty of Engineering, Universitas Gadjah Mada, Yogyakarta, Indonesia

## Contents

- `train_eval_flame.ipynb`: End-to-end Google Colab notebook (PyTorch) covering data extraction, class distribution checks, sample visualization, preprocessing, multi-block temporal splitting, fine-tuning of ResNet18 and MobileNetV3-Large, cross-camera test evaluation, confusion matrix plots, and qualitative error inspection.
- `LICENSE`: MIT License.

## Dataset

This notebook uses the public **FLAME** (*Fire Luminosity Airborne-based Machine learning Evaluation*) classification subset from IEEE DataPort (DOI: `10.21227/qad6-r683`):

- Source: [IEEE DataPort (FLAME Dataset)](https://ieee-dataport.org/open-access/flame-dataset-aerial-imagery-pile-burn-detection-using-drones-uavs)
- `Training.zip`: 39,375 frames (25,018 `Fire`, 14,357 `No_Fire`) from the Zenmuse X4S camera
- `Test.zip`: 8,617 frames (5,137 `Fire`, 3,480 `No_Fire`) from a separate Phantom drone camera

Raw dataset archives and trained `.pt` checkpoints are not stored in this repository.

## Experimental Setup

- **Preprocessing:** Resize to `224x224` and normalize with ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Training Augmentation (on-the-fly):** `RandomHorizontalFlip`, `RandomRotation(15)`, and `ColorJitter(0.2, 0.2)`. Validation and test sets are not augmented.
- **Validation Split:** Frames in each training class are sorted numerically by frame number and partitioned into 10 contiguous blocks. Two non-adjacent blocks (0-indexed blocks `2` and `7`, 20% total) form the validation set; the remaining 8 blocks (80%) form the training set.
- **Models & Training:** ImageNet-pretrained `ResNet18` (11.18M parameters) and `MobileNetV3-Large` (4.20M parameters) fine-tuned for 5 epochs with `AdamW` (`lr=1e-4`), batch size 64, and class-weighted `CrossEntropyLoss` (`w_fire=1.0`, `w_nofire=1.743`). Best checkpoints are selected by validation macro-F1.

## Cross-Camera Test Results (8,617 Frames)

| Model | Params (2-class) | Test Accuracy | Fire Precision | Fire Recall | No_Fire Recall | Macro-F1 | FN / FP |
|-------|------------------|---------------|----------------|-------------|----------------|----------|---------|
| **ResNet18** | 11.18M | **85.52%** | **90.65%** | **84.41%** | **87.16%** | **85.18%** | **801 / 447** |
| **MobileNetV3-Large** | **4.20M** | 80.97% | 86.80% | 80.28% | 81.98% | 80.54% | 1,013 / 627 |
| Xception (FLAME baseline, 40 epochs) | 20.81M | 76.23% | - | - | - | - | - |

## How to Run (Google Colab)

1. Download `Training.zip` and `Test.zip` from IEEE DataPort and upload them to `MyDrive/UAS-PMSF/` in Google Drive.
2. Open `train_eval_flame.ipynb` in Google Colab and select a GPU runtime (`T4 GPU`).
3. Run the cells in order from Section 1 to Section 7.

## License

This repository is released under the [MIT License](LICENSE). The FLAME dataset remains subject to its original license on IEEE DataPort.
