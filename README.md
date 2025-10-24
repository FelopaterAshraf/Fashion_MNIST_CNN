# 👕 Fashion MNIST CNN Classifier

A simple **Convolutional Neural Network (CNN)** built with **TensorFlow/Keras** to classify images from the **Fashion MNIST dataset** into 10 clothing categories.

---

## 🧠 Overview

The **Fashion MNIST dataset** contains 70,000 grayscale images (28×28 pixels) of clothing items such as shirts, sneakers, and bags.  
This project demonstrates how to:
- Load and preprocess image data
- Build and train a CNN from scratch
- Save and load trained models
- Predict clothing types from images using the trained model

---

## 🗂️ Project Structure

Fashion_MNIST/
│
├── src/
│ ├── main.py # contains train() and predict() functions
│ └── utils.py # handles dataset loading, model building, and preprocessing
│
├── data/ # (ignored) raw dataset or test samples if added manually
├── models/ # (ignored) saved .h5 trained models
│
├── run.py # command-line interface to train or predict
├── requirements.txt # list of dependencies
└── .gitignore # ignore unnecessary files (.venv, data, etc.)




---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/<YOUR_USERNAME>/Fashion_MNIST_CNN.git
   cd Fashion_MNIST_CNN

2. **Create a virtual environment**
python -m venv .venv
.venv\Scripts\activate      # on Windows

3. **Install dependencies**

pip install -r requirements.txt


# 🚀 Usage
## 🏋️ Train the Model
python run.py train

### Run the training process (default 5 epochs):
python run.py train --epochs 10


# Predict with the Model
python run.py predict