# Plant Leaf Disease Detection System

An AI-powered desktop application built using Deep Learning (TensorFlow/Keras) and Python (Tkinter GUI) to detect and classify plant leaf diseases from images. This project supports the classification of 20 different plant health classes across various species like Apple, Corn, Potato, Tomato, and Pepper.

---

## 📂 Dataset Source (Kaggle)

The model is trained on an augmented version of the plant pathology dataset. Since the dataset size is large, you can download it directly from Kaggle:

- **Dataset Link:** [New Plant Diseases Dataset (Augmented) on Kaggle](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
- _Note: Download the dataset, extract it, and ensure the folder path matches the `DATASET_PATH` in `main.py`._

---

## 🚀 Project Features

- **Automated Data Processing:** Utilizes `ImageDataGenerator` for data augmentation and training/validation split.
- **Deep Learning Model:** Built using a Convolutional Neural Network (CNN) architecture with Batch Normalization and Dropout layers to minimize overfitting.
- **Interactive GUI Application:** Simple, user-friendly desktop interface using Tkinter where users can upload a leaf image and see instant predictions.
- **Automatic Label Mapping:** Automatically loads and sorts dataset classes from local folders to guarantee prediction accuracy.

---

## 🛠️ Tech Stack & Libraries

- **Language:** Python
- **Deep Learning:** TensorFlow 2.x, Keras
- **GUI Framework:** Tkinter
- **Image Processing:** OpenCV, Pillow (PIL), NumPy

---

## 📂 Project Structure

```text
.
├── Dataset/                     # Plant leaf image dataset (Train & Valid sub-folders)
├── main.py                      # Training script for the CNN model
├── gui_test.py                  # Tkinter GUI application for testing
├── leaf_disease_architecture.json  # Saved model architecture (JSON format)
└── leaf_disease_weights.weights.h5 # Saved model weights (H5 format)
```
