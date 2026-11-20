import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models

# Step 1: Load and preprocess MNIST
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train[..., None]
x_test = x_test[..., None]

# Step 2: Build the CNN model
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(10, activation="softmax")
])

# Step 3: Compile and display the model
model.compile(optimizer="adam",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
model.summary()

# Step 4: Train the model
model.fit(x_train, y_train, epochs=5, batch_size=64,
          validation_split=0.1)

# Step 5: Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Step 6: Predict a sample digit
prediction = model.predict(x_test[:1], verbose=0)
print("Actual Digit:", y_test[0])
print("Predicted Digit:", np.argmax(prediction[0]))