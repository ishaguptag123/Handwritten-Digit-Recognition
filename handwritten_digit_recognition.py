# HANDWRITTEN DIGIT RECOGNITION USING A SIMPLE NEURAL NETWORK
# AI Technique: Neural Network
# Dataset: MNIST
# Platform: Python 3 / Google Colab
#
# This implementation follows the system described in the mini-project draft:
# 28 x 28 grayscale images -> normalisation -> flattening (784 values)
# -> Dense hidden layer (ReLU) -> Dense output layer (10 units, Softmax).

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

# ------------------------------------------------------------
# 1. Load the MNIST dataset
# ------------------------------------------------------------

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("Training images shape:", x_train.shape)
print("Training labels shape:", y_train.shape)
print("Test images shape:", x_test.shape)
print("Test labels shape:", y_test.shape)

# Test Case TC-01: Load the MNIST dataset.
assert len(x_train) == 60000 and len(x_test) == 10000
print("TC-01 PASS: MNIST dataset loaded successfully.")

# ------------------------------------------------------------
# 2. Display sample handwritten digit images
# ------------------------------------------------------------

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 3. Preprocess the images
#    Pixel values are normalised from 0-255 to 0-1.
#    Each 28 x 28 image is flattened into 784 values.
# ------------------------------------------------------------

# Test Case TC-02: Check one image shape.
assert x_train[0].shape == (28, 28)
print("TC-02 PASS: Each MNIST image has 28 x 28 pixels.")

# Normalisation
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Test Case TC-03: Check normalised pixel values.
assert np.min(x_train) >= 0.0 and np.max(x_train) <= 1.0
assert np.min(x_test) >= 0.0 and np.max(x_test) <= 1.0
print("TC-03 PASS: Pixel values are between 0 and 1.")

# Flattening: 28 x 28 = 784 input values
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)

print("Flattened training data shape:", x_train.shape)
print("Flattened test data shape:", x_test.shape)

# ------------------------------------------------------------
# 4. Build the simple feedforward neural network
# ------------------------------------------------------------

model = keras.Sequential([
    keras.Input(shape=(784,)),
    layers.Dense(128, activation="relu", name="hidden_dense_layer"),
    layers.Dense(10, activation="softmax", name="output_dense_layer")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display the model architecture
model.summary()

# ------------------------------------------------------------
# 5. Train the neural network
# ------------------------------------------------------------

# Test Case TC-04: Train the neural network.
history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

print("TC-04 PASS: Model training completed.")

# Display training accuracy and loss
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 6. Evaluate the model using the separate test dataset
# ------------------------------------------------------------

# Test Case TC-05: Evaluate using test data.
test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print("TC-05 PASS: Test loss and test accuracy returned.")

# ------------------------------------------------------------
# 7. Predict a test image
# ------------------------------------------------------------

# Test Case TC-06: Predict a test image.
sample_index = 0
sample_image = x_test[sample_index]
actual_digit = int(y_test[sample_index])

prediction_input = np.expand_dims(sample_image, axis=0)
probabilities = model.predict(prediction_input, verbose=0)[0]

predicted_digit = int(np.argmax(probabilities))
confidence = float(np.max(probabilities)) * 100

print("Actual Digit:", actual_digit)
print("Predicted Digit:", predicted_digit)
print(f"Prediction Confidence: {confidence:.2f}%")
assert 0 <= predicted_digit <= 9
print("TC-06 PASS: The system predicted a class from 0 to 9.")

plt.imshow(sample_image.reshape(28, 28), cmap="gray")
plt.title(f"Predicted: {predicted_digit} | Actual: {actual_digit}")
plt.axis("off")
plt.show()

# ------------------------------------------------------------
# 8. Show predictions for multiple test images
# ------------------------------------------------------------

number_of_images = 10
predictions = model.predict(x_test[:number_of_images], verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

plt.figure(figsize=(12, 5))
for i in range(number_of_images):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    confidence_value = np.max(predictions[i]) * 100
    plt.title(
        f"Pred: {predicted_labels[i]}\n"
        f"Actual: {y_test[i]}\n"
        f"Confidence: {confidence_value:.1f}%"
    )
    plt.axis("off")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 9. Save the trained model
# ------------------------------------------------------------

model_file = "digit_model.keras"
model.save(model_file)
print(f"Model saved successfully as: {model_file}")

# The saved model can be loaded later without training again:
# loaded_model = keras.models.load_model("digit_model.keras")

# ------------------------------------------------------------
# 10. Predict a user-provided 28 x 28 grayscale image (optional)
#     The image must be 28 x 28 pixels. The same normalisation
#     method used during training is applied.
# ------------------------------------------------------------

def predict_digit_from_image(image_path, trained_model):
    """
    Predict a handwritten digit from a 28 x 28 grayscale image.

    The image must be 28 x 28 pixels. This function checks the
    image dimensions and displays a clear error for invalid input.
    """
    try:
        with Image.open(image_path) as image:
            grayscale_image = image.convert("L")
            image_array = np.array(grayscale_image)

        # Test Case TC-07: Handle an incorrectly shaped image.
        if image_array.shape != (28, 28):
            raise ValueError(
                "Invalid image size. Please provide a 28 x 28 pixel image."
            )

        image_array = image_array.astype("float32") / 255.0
        image_array = image_array.reshape(1, 784)

        prediction_scores = trained_model.predict(image_array, verbose=0)[0]
        predicted_class = int(np.argmax(prediction_scores))
        prediction_confidence = float(np.max(prediction_scores)) * 100

        if not 0 <= predicted_class <= 9:
            raise ValueError("Predicted class is outside the range 0 to 9.")

        print("Predicted Digit:", predicted_class)
        print(f"Prediction Confidence: {prediction_confidence:.2f}%")
        return predicted_class

    except (FileNotFoundError, OSError) as error:
        print("Error: The image file could not be opened.")
        print("Details:", error)
        return None
    except ValueError as error:
        print("Error:", error)
        return None

# To use the optional image prediction function in Google Colab:
#
# from google.colab import files
# uploaded = files.upload()
# image_path = next(iter(uploaded))
# predict_digit_from_image(image_path, model)
#
# Note: The uploaded image must be a 28 x 28 grayscale image.
# Its foreground/background format should be similar to MNIST images.

print("\nProject execution completed.")
