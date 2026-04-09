# NeuroVision: Deep Learning–Based Glaucoma Detection from Retinal Fundus Images

NeuroVision is an end-to-end deep learning project for automatic glaucoma detection from retinal fundus images. The project leverages transfer learning and a custom CNN to classify images into **Glaucoma** and **Normal** with a target accuracy above 90%.

## 1. Problem Statement

Glaucoma is a leading cause of irreversible blindness worldwide. Early diagnosis using retinal fundus images can significantly reduce vision loss, but manual assessment is time-consuming and subjective. This project aims to build an automated, reliable, and reproducible glaucoma detection system using deep learning.

## 2. Dataset

You can use any publicly available glaucoma fundus dataset such as:

- REFUGE
- ACRIMA (recommended as a simple binary glaucoma/normal dataset)
- ORIGA
- RIM-ONE

Expected directory structure (after download and manual organization) is:

```text
dataset/
  raw/
    glaucoma/
      img_001.png
      ...
    normal/
      img_201.png
      ...
  splits/
    train/
      glaucoma/
      normal/
    val/
      glaucoma/
      normal/
    test/
      glaucoma/
      normal/
```

If your downloaded dataset uses different folder names, update the paths in `training/config.py`.

Train/validation/test split is 70/15/15, performed in `training/split_dataset.py`.

Class imbalance (e.g. more normal than glaucoma) is handled via:

- Extensive data augmentation during training
- Optional class weighting in the loss function

## 3. Methodology

### Preprocessing

- Resize images to 224×224 pixels
- Normalize pixel values to \[0, 1\]
- Apply on-the-fly data augmentation:
  - Random rotation
  - Horizontal/vertical flip
  - Random zoom
  - Random brightness/contrast (via custom preprocessing)

### Models

We implement and compare:

- **Transfer learning models**
  - `ResNet50` (ImageNet-pretrained)
  - `EfficientNetB0`
  - `VGG16` (as a baseline/comparison model)
- **Custom CNN**
  - Stacked convolutional layers with batch normalization
  - MaxPooling for spatial down-sampling
  - Dropout for regularization
  - Fully connected layers with ReLU
  - Final softmax layer for 2-class output

All transfer learning models:

- Use ImageNet weights
- Replace the top classifier with a custom head (GlobalAveragePooling + dense layers)
- Optionally fine-tune deeper layers after initial training

### Training Configuration

- Framework: TensorFlow/Keras
- Loss: Categorical cross-entropy
- Optimizer: Adam
- Initial learning rate: 1e-4 (configurable)
- Learning rate scheduler: `ReduceLROnPlateau`
- Early stopping based on validation loss
- Batch size: 16 or 32 (configurable)
- Epochs: 30–50 (with early stopping)
- GPU usage: Enabled automatically by TensorFlow if a compatible GPU is available

### High-accuracy training (DenseNet121 + ImageNet, two-phase fine-tuning)

For the best chance of **high test accuracy** (many projects reach 90%+ on balanced fundus data; exact results depend on your images and labels):

```bash
python -m training.train_high_accuracy
```

This script:

- Uses **DenseNet121** with **ImageNet** weights and correct `preprocess_input`
- **Phase 1:** trains the classification head with the backbone frozen
- **Phase 2:** fine-tunes the last layers of DenseNet with a lower learning rate
- Uses **label smoothing**, **class weights**, **early stopping**, and **weight-only checkpoints** (reliable on Windows)

After training, export a full model for the Streamlit app:

```bash
python -m training.export_high_accuracy_model
```

Weights and history are saved under `saved_models/` (`densenet121_high_acc_*.weights.h5`, `densenet121_high_acc_history.json`).

**Note:** 92% accuracy is **not guaranteed** — it requires sufficient, balanced, correctly labeled data. If accuracy is low, add more images per class and verify labels.

## 4. Evaluation

Metrics computed in `evaluation/evaluate_model.py`:

- Accuracy
- Precision
- Recall (Sensitivity)
- F1-score
- ROC-AUC
- Confusion matrix

Visualization:

- Training/validation accuracy and loss curves
- ROC curve
- Confusion matrix heatmap

## 5. Results & Model Selection

`training/train_all_models.py` trains:

- ResNet50-based classifier
- EfficientNetB0-based classifier
- VGG16-based classifier
- Custom CNN

After training, metrics for all models are saved as CSV/JSON and summarized. The best-performing model is selected based on validation ROC-AUC and F1-score (with overall accuracy as a secondary criterion). In practice, EfficientNet or ResNet50 typically provide the best trade-off between performance and efficiency on retinal fundus images.

## 6. Model Saving & Inference

- Trained models are saved in `saved_models/` as `.h5` files.
- `app/inference.py` provides:
  - Model loading
  - Preprocessing for a single retinal image
  - Prediction with human-readable output:
    - "Glaucoma Detected"
    - "Normal Eye"
  - Confidence scores for each class

## 7. Deployment (Streamlit App)

`app/streamlit_app.py` provides a simple web interface:

- Upload a retinal fundus image
- Display the image
- Run inference using the best-performing saved model
- Show:
  - Predicted class
  - Confidence score

Run the app with:

```bash
streamlit run app/streamlit_app.py
```

## 8. Project Structure

```text
dataset/
  raw/
  splits/

preprocessing/
  __init__.py
  preprocessing_utils.py

models/
  __init__.py
  base_models.py
  custom_cnn.py

training/
  __init__.py
  config.py
  split_dataset.py
  train_utils.py
  train_single_model.py
  train_all_models.py

evaluation/
  __init__.py
  evaluation_metrics.py
  plot_utils.py
  evaluate_model.py

app/
  __init__.py
  inference.py
  streamlit_app.py

requirements.txt
README.md
```

## 9. How to Run

1. **Create environment & install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare dataset**

   - Download ACRIMA / REFUGE / ORIGA / RIM-ONE.
   - Place images as:
     - `dataset/raw/glaucoma/`
     - `dataset/raw/normal/`
   - Adjust paths in `training/config.py` if needed.

3. **Create train/val/test splits**

   ```bash
   python -m training.split_dataset
   ```

4. **Train models**

   Train a single model (e.g., EfficientNetB0):

   ```bash
   python -m training.train_single_model --model efficientnetb0
   ```

   Or train all configured models:

   ```bash
   python -m training.train_all_models
   ```

5. **Evaluate best model**

   ```bash
   python -m evaluation.evaluate_model --model_path saved_models/best_model.h5
   ```

6. **Run web app**

   ```bash
   streamlit run app/streamlit_app.py
   ```

## 10. Documentation for Final Year Project / Research Presentation

This repository contains:

- **Well-structured code** with modular components for preprocessing, modeling, training, evaluation, and deployment.
- **Extensive comments** explaining:
  - Deep learning concepts (transfer learning, CNNs, regularization)
  - Medical imaging considerations (class imbalance, evaluation metrics)
- **Visualization scripts** for:
  - Training/validation curves
  - ROC curves
  - Confusion matrices
- **Config-driven design**: Easily adjust image size, batch size, learning rate, and augmentations via `config.py`.

You can extend this work by:

- Incorporating additional clinical metadata (e.g. intraocular pressure, RNFL thickness).
- Using more advanced architectures (e.g. EfficientNetV2, Vision Transformers).
- Performing explainability analysis (e.g. Grad-CAM) to visualize regions that influence the model's decision.
- Validating on external datasets to assess generalization.

## 11. Medical AI Best Practices

Although this is a research/educational project, it follows key medical AI best practices:

- Clear problem definition and binary classification task.
- Use of separate train/validation/test sets to avoid information leakage.
- Appropriate metrics for imbalanced medical data (ROC-AUC, sensitivity, specificity, F1).
- Regularization techniques (data augmentation, dropout, early stopping) to reduce overfitting.
- Transparent documentation of methods and limitations.

**Disclaimer**: This software is for research and educational purposes only and **must not** be used as a standalone diagnostic tool in clinical practice without proper regulatory approval and validation by medical professionals.

