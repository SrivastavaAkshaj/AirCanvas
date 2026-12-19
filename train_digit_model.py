
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from pathlib import Path

tf.keras.utils.set_random_seed(42)

# ==============================
# 1. LOAD MNIST DATASET
# ==============================

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.mnist.load_data()
)

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

# ==============================
# 2. NORMALIZE PIXEL VALUES
# ==============================

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# ==============================
# 3. RESHAPE IMAGES
# ==============================

x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# ==============================
# 4. BUILD CNN MODEL
# ==============================

model = models.Sequential([

    layers.Input(shape=(28, 28, 1)),

    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(0.3),

    layers.Dense(
        10,
        activation="softmax"
    )

])

# ==============================
# 5. COMPILE MODEL
# ==============================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

model.summary()

# ==============================
# 6. TRAIN MODEL
# ==============================

history = model.fit(

    x_train,
    y_train,

    epochs=10,

    batch_size=64,

    validation_split=0.1

)

# ==============================
# 7. EVALUATE MODEL
# ==============================

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test
)

print("\nTraining completed")

print(f"Test Loss: {test_loss:.4f}")

print(
    f"Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

# ==============================
# 8. SAVE TRAINED MODEL
# ==============================

model_path = (
    Path(__file__).resolve().parent
    / "digit_model.keras"
)

model.save(model_path)

print(f"Model saved: {model_path}")

# ==============================
# 9. PLOT TRAINING PERFORMANCE
# ==============================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    Path(__file__).resolve().parent
    / "training_results.png"
)

plt.show()

# ==============================
# 10. TEST INDIVIDUAL PREDICTIONS
# ==============================

predictions = model.predict(
    x_test[:10],
    verbose=0
)

plt.figure(figsize=(15, 4))

for i in range(10):

    predicted_digit = np.argmax(
        predictions[i]
    )

    confidence = np.max(
        predictions[i]
    ) * 100

    plt.subplot(2, 5, i + 1)

    plt.imshow(
        x_test[i].reshape(28, 28),
        cmap="gray"
    )

    plt.title(
        f"Actual: {y_test[i]}\n"
        f"Predicted: {predicted_digit}\n"
        f"Score: {confidence:.1f}%"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
