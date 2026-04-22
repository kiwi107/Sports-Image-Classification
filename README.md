#  Sports Image Classification

A deep learning project that classifies sports images into 7 categories using a custom CNN built with TensorFlow/Keras. The project includes extensive hyperparameter tuning, data augmentation, and systematic model evaluation.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Pipeline](#project-pipeline)
- [Model Architecture](#model-architecture)
- [Hyperparameter Tuning](#hyperparameter-tuning)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [How to Run](#how-to-run)

---

## Project Overview

This project tackles a **multi-class image classification** problem — given a photo, the model must identify which of 7 sports it depicts. The project was built from scratch, covering every stage of a real ML pipeline: data exploration, preprocessing, augmentation, architecture design, tuning, and evaluation.

**Final validation accuracy: 91.57%**

---

## Dataset

The dataset contains **8,227 labeled training images** and **2,056 test images** across 7 sport categories:

| Class | Samples |
|---|---|
| Cricket | 1,556 |
| Wrestling | 1,471 |
| Tennis | ~1,200 |
| Badminton | ~1,150 |
| Soccer | ~900 |
| Swimming | ~600 |
| Karate | ~350 |

### Class Distribution
![Distribution](images/output.png)

### Sample Images from Each Class
![Samples](images/output1.png)


---

## Project Pipeline

```
Raw Images → EDA → Preprocessing → Augmentation → Model Training → Hyperparameter Tuning → Evaluation
```

### 1. Exploratory Data Analysis
- Checked dataset shape, class distribution, null values, and duplicates
- Visualized sample images for every class
- Analyzed per-channel (RGB) color correlations across sport classes

### 2. Preprocessing
- All images resized to **64×64 pixels**
- Compared **normalization** (divide by 255) vs. **standardization** (zero-mean, unit-variance) — standardization gave better results
- Applied **per-dataset mean/std standardization** to training and validation sets

### 3. Data Augmentation
To combat class imbalance and improve generalization, images were augmented with a factor of 3× using:
- Horizontal & vertical flips (50% probability each)
- Random rotation (±15°)
- Brightness adjustment via HSV color space
- Random translation shifts (up to 10%)

This expanded the training set from **8,227 → ~24,681 images** (80/20 train/val split: 19,744 train, 4,937 val).

---

## Model Architecture

A custom **Sequential CNN** with configurable depth:

```
Input (64×64×3)
  ↓
Conv2D(32) → BatchNorm → MaxPool
Conv2D(64) → BatchNorm → MaxPool
Conv2D(128) → BatchNorm → MaxPool
Conv2D(256) → BatchNorm → MaxPool   ← Best depth = 4 layers
  ↓
GlobalAveragePooling2D
  ↓
Dense(128, ReLU) → Dropout
  ↓
Dense(7, Softmax)
```

**Total parameters: 424,135 (~1.62 MB)**

Key design choices:
- **BatchNormalization** after every conv block for training stability
- **GlobalAveragePooling2D** instead of Flatten — reduces parameters and overfitting
- **Mixed precision (float16)** enabled for GPU efficiency (Tesla P100)
- **EarlyStopping + ReduceLROnPlateau** callbacks

---

## Hyperparameter Tuning

Each hyperparameter was tuned independently in sequence, with the best value carried forward to the next experiment:

| Hyperparameter | Values Tested | Best Value | Best Val Accuracy |
|---|---|---|---|
| Data Preprocessing | Normalized vs Standardized | Standardized | — |
| Batch Size | 16, 32, 64 | **16** | 82.84% |
| Number of Conv Layers | 2, 3, 4 | **4** | 84.87% |
| Dropout Rate | 0.3, 0.5, 0.7 | **0.3** | 86.27% |
| Optimizer | SGD, Adam, RMSprop | **Adam** | 84.46% |
| Weight Decay | 0.0, 0.001, 0.01 | **0.001** | 86.71% |
| Learning Rate | 0.01, 0.001, 0.0001 | **0.001** | 83.19% |
| LR Scheduler | With / Without | **With** | 85.11% |

### Final Best Hyperparameters

```python
{
  "batch_size": 16,
  "num_layers": 4,
  "dropout_rate": 0.3,
  "optimizer": "adam",
  "weight_decay": 0.001,
  "learning_rate": 0.001,
  "use_scheduler": True
}
```

### Final Model Training History (30 Epochs)
![model](images/output2.png)
---

## Results

The final model was trained for **30 epochs** with the best hyperparameters found.

### Validation Performance

| Metric | Value |
|---|---|
| **Validation Accuracy** | **91.57%** |
| **Validation Loss** | **0.3769** |

### Per-Class Classification Report

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Badminton | 0.93 | 0.94 | 0.93 |
| Cricket | 0.90 | 0.94 | 0.92 |
| Karate | 0.89 | 0.88 | 0.88 |
| Soccer | 0.91 | 0.84 | 0.88 |
| Swimming | 0.96 | 0.96 | 0.96 |
| Tennis | 0.89 | 0.89 | 0.89 |
| Wrestling | 0.94 | 0.95 | 0.94 |

### Confusion Matrix

![Confusion Matrix](images/output3.png)

---



### Per-Class Accuracy

![Accuracy](images/output4.png)

---





### Sample Predictions on Test Set

![Predictions](images/output5.png)

---

## Technologies Used

| Tool | Purpose |
|---|---|
| Python | Core language |
| TensorFlow / Keras | Model building & training |
| OpenCV | Image loading & augmentation |
| NumPy / Pandas | Data manipulation |
| Scikit-learn | Label encoding, metrics |
| Matplotlib / Seaborn | Visualization |
| Kaggle (Tesla P100 GPU) | Training hardware |

---

## How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/kiwi107/Sports-Image-Classification
   ```

2. Install dependencies
   ```bash
    pip install -r requirements.txt
   ```

3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/sidharkal/sports-image-classification) and place it at:
   ```
   dataset/
   ├── train/
   ├── test/
   ├── train.csv
   └── test.csv
   ```

4. Run the notebook
   ```bash
   jupyter notebook sports_image_classification.ipynb
   ```

---

> Dataset source: [Sports Image Classification — Kaggle](https://www.kaggle.com/datasets/sidharkal/sports-image-classification)
