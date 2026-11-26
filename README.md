# ✍️ Handwritten Digit Recognition Using a Simple Neural Network

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12%2B-orange)
![Dataset](https://img.shields.io/badge/Dataset-MNIST-green)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-97.39%25-brightgreen)
![Platform](https://img.shields.io/badge/Platform-Google%20Colab-yellow)

A simple feedforward neural network, built with TensorFlow/Keras, that recognises handwritten digits (0–9) from the MNIST dataset and reports the prediction confidence.

> **B.Tech (Computer Science and Engineering) – 5th Semester AI Mini Project**
> Academic Session: 2026 – 2027 | Guide: **Madhurima Halder**

---

## 📑 Table of Contents

- [About the Project](#-about-the-project)
- [Features](#-features)
- [Model Architecture](#-model-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation and Usage](#-installation-and-usage)
- [Predicting Your Own Image](#-predicting-your-own-image)
- [Results](#-results)
- [Testing](#-testing)
- [Troubleshooting](#-troubleshooting)
- [Limitations](#-limitations)
- [Future Scope](#-future-scope)
- [Team](#-team)
- [References](#-references)

---

## 📖 About the Project

People write the same digit in many different ways, so a computer cannot recognise handwriting with a fixed set of rules. This project solves it as a **supervised multi-class classification** problem: the network learns from 60,000 labelled MNIST images and then predicts the digit in new, unseen images.

**Objectives**

1. Understand the basics of Artificial Intelligence and neural networks.
2. Study the MNIST handwritten digit dataset.
3. Prepare images (normalisation and flattening) for a neural network.
4. Build and train a feedforward network using TensorFlow/Keras.
5. Test the model on images not used for training.
6. Measure performance using test accuracy and sample predictions.
7. Document the design, limitations and possible improvements.

## ✨ Features

- Automatic loading of the MNIST dataset (60,000 training / 10,000 test images)
- Preprocessing: pixel normalisation (0–1) and flattening (28 × 28 → 784)
- Training with validation split and accuracy/loss graphs
- Evaluation on the separate 10,000-image test set
- Predicted digit with **confidence percentage**
- Saves the trained model as `digit_model.keras` for reuse without retraining
- Optional prediction on a user-supplied 28 × 28 image, with input validation and error handling
- Seven built-in test cases (TC-01 to TC-07) inside the code

## 🧠 Model Architecture

```
Input Image (28 × 28)
        ↓  Normalise (÷ 255)
        ↓  Flatten
Input Layer: 784 values
        ↓
Dense Layer: 128 neurons, ReLU
        ↓
Dense Layer: 10 neurons, Softmax
        ↓
Predicted Digit (0–9) + Confidence
```

| Setting | Value |
|---|---|
| Hidden layer | Dense, 128 neurons, ReLU |
| Output layer | Dense, 10 neurons, Softmax |
| Loss function | Sparse categorical cross-entropy |
| Optimiser | Adam |
| Epochs | 5 |
| Batch size | 32 |
| Validation split | 10% of training data |
| Trainable parameters | **101,770** (100,480 hidden + 1,290 output) |

**Prediction:** `predicted digit = argmax(p)`, `confidence = max(p) × 100`

## 🛠 Tech Stack

| Category | Details |
|---|---|
| Language | Python 3.9 or higher |
| Deep learning | TensorFlow / Keras 2.12+ |
| Libraries | NumPy, Matplotlib, Pillow (PIL) |
| Environment | Google Colab or Jupyter Notebook |
| Database | None (MNIST data and the saved model file are used) |

**Minimum hardware:** dual-core 2.0 GHz processor, 4 GB RAM (8 GB recommended), 500 MB free storage. Works on Windows 10/11, Ubuntu or macOS, and in any browser through Google Colab.

## 📁 Project Structure

```
Handwritten-Digit-Recognition/
├── handwritten_digit_recognition.py    # Complete program with test cases
├── Handwritten_Digit_Recognition.ipynb # Google Colab notebook
├── digit_model.keras                   # Saved model (created after running)
├── requirements.txt                    # Dependencies list
├── README.md                           # Setup and run instructions
├── .gitignore
└── docs/                               # Project report
```

## 🚀 Installation and Usage

### Option A: Google Colab (no installation)

1. Go to [colab.research.google.com](https://colab.research.google.com/).
2. Upload `Handwritten_Digit_Recognition.ipynb`.
3. Choose **Runtime → Run all**.
4. Read the outputs below each cell.

### Option B: Local computer

**Prerequisite:** Python 3.9 or higher.

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/Handwritten-Digit-Recognition.git
cd Handwritten-Digit-Recognition
```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

**3. Install dependencies** (internet connection required)

```bash
pip install -r requirements.txt
```

**4. Run the program**

```bash
python handwritten_digit_recognition.py
```

MNIST is downloaded automatically on the first run, and training takes a few minutes.

## 🖼 Predicting Your Own Image

Use the `predict_digit_from_image()` function in Section 10 of the code. In Google Colab:

```python
from google.colab import files
uploaded = files.upload()
image_path = next(iter(uploaded))
predict_digit_from_image(image_path, model)
```

On a local machine, pass the image path directly:

```python
predict_digit_from_image("my_digit.png", model)
```

**Image requirements**

- Exactly **28 × 28 pixels**
- **White digit on a black background** (same as MNIST). If your image is a dark digit on a white background, invert it first.

To reuse the saved model without retraining:

```python
from tensorflow import keras
loaded_model = keras.models.load_model("digit_model.keras")
```

## 📊 Results

| Metric | Value |
|---|---|
| Final training accuracy | ≈ 98.5% |
| Final validation accuracy | ≈ 98.1% |
| Final training loss | ≈ 0.048 |
| Final validation loss | ≈ 0.071 |
| **Test loss (10,000 unseen images)** | **0.0852** |
| **Test accuracy (10,000 unseen images)** | **97.39%** |

On the first 10 test images, all 10 digits were predicted correctly. Nine had a confidence of 99.5% or higher, and one unusually written 5 had a confidence of 76.8%.

The test accuracy is slightly lower than the validation accuracy, which is expected because the test images were never used during training.

## ✅ Testing

The test cases are written inside `handwritten_digit_recognition.py` as `assert` statements, so the program stops with an error if any check fails.

| ID | Category | Test | Expected Result | Status |
|---|---|---|---|---|
| TC-01 | Dataset loading | Load MNIST | 60,000 train and 10,000 test images load | ✅ Pass |
| TC-02 | Image shape | Check one image | Shape is 28 × 28 | ✅ Pass |
| TC-03 | Normalisation | Check pixel range | All values between 0 and 1 | ✅ Pass |
| TC-04 | Training | Train for 5 epochs | Training completes, loss and accuracy shown | ✅ Pass |
| TC-05 | Evaluation | Evaluate on test data | Test loss and accuracy returned | ✅ Pass |
| TC-06 | Prediction | Predict test image 0 | Class 0–9 with confidence (Actual 7, Predicted 7) | ✅ Pass |
| TC-07 | Invalid input | Provide a 10 × 10 image | Rejected with an error message | ✅ Pass |

**Error handling**

- Invalid image size → "Invalid image size. Please provide a 28 x 28 pixel image."
- Missing or corrupted file → caught (`FileNotFoundError` / `OSError`) with a clear message
- Predicted class is checked to lie between 0 and 9
- User images get the same normalisation and flattening as the training data

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | The virtual environment is not active, or Step 3 (`pip install`) was skipped |
| Figure windows do not open from the terminal | Run the notebook in Google Colab instead |
| Wrong prediction on your own image | Usually a dark digit on a white background. Invert the image first |

## ⚠️ Limitations

- Recognises **one digit at a time** only.
- Input must be a **28 × 28** image similar to MNIST.
- Flattening removes the 2-D structure of the image, so the model is sensitive to shifted or rotated digits.
- Digits with a different background, size or position may give lower accuracy.

## 🔮 Future Scope

1. **Graphical interface:** a drawing canvas or web page for instant prediction.
2. **Convolutional Neural Network (CNN):** better accuracy on shifted and distorted digits.
3. **Multi-digit recognition:** extend to multi-digit numbers and handwritten text.
4. **More varied data:** retrain with digits from different people and writing styles.

## 👥 Team

| Name | University Roll No. |
|---|---|
| Hrithik Keshri | 27600124133 |
| Isha Gupta | 27600124134 |
| Deeptak Shaw | 27600124135 |
| Dipan Das | 27600124136 |
| Priyanka Kumari Mahato | 27600124137 |

**Semester / Section:** 5th / CSE-3C
**Department:** Computer Science and Engineering
**Under the guidance of:** Madhurima Halder

## 📚 References

1. Y. LeCun, C. Cortes and C. J. C. Burges, [The MNIST Database of Handwritten Digits](http://yann.lecun.com/exdb/mnist/)
2. TensorFlow, [Basic classification: Classify images of clothing](https://www.tensorflow.org/tutorials/keras/classification)
3. Keras, [The Sequential model](https://keras.io/guides/sequential_model/)
4. NumPy Developers, [NumPy Documentation](https://numpy.org/doc/)
5. Google, [Google Colaboratory](https://colab.research.google.com/)

---

⭐ If you found this project useful, consider giving the repository a star!
