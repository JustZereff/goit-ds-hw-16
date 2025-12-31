import tensorflow as tf
from tensorflow.keras import layers, models, datasets
from tensorflow.keras.applications import VGG16
import numpy as np
import pickle
import os

# Завантаження даних
print("Завантаження даних Fashion MNIST...")
(x_train, y_train), (x_test, y_test) = datasets.fashion_mnist.load_data()

x_train = x_train / 255.0
x_test = x_test / 255.0

# --- ЧАСТИНА 1: Власна CNN ---

print("Підготовка даних для CNN...")
x_train_cnn = x_train.reshape((-1, 28, 28, 1))
x_test_cnn = x_test.reshape((-1, 28, 28, 1))

model_cnn = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_cnn.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("Навчання власної CNN...")
history_cnn = model_cnn.fit(x_train_cnn, y_train, epochs=10, batch_size=64, validation_data=(x_test_cnn, y_test))

# Збереження моделі CNN та історії
print("Збереження CNN...")
model_cnn.save('model_cnn.h5')
with open('history_cnn.pkl', 'wb') as f:
    pickle.dump(history_cnn.history, f)


# --- ЧАСТИНА 2: VGG16 ---

print("Підготовка даних для VGG16 (зміна розміру та каналів)...")
# Зменшимо вибірку для швидкості (опціонально, тут беремо все)
x_train_vgg = tf.image.resize(x_train_cnn, [32, 32])
x_test_vgg = tf.image.resize(x_test_cnn, [32, 32])

# VGG потребує 3 канали (RGB)
x_train_vgg = tf.image.grayscale_to_rgb(x_train_vgg)
x_test_vgg = tf.image.grayscale_to_rgb(x_test_vgg)

conv_base = VGG16(weights='imagenet', include_top=False, input_shape=(32, 32, 3))
conv_base.trainable = False

model_vgg = models.Sequential([
    conv_base,
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_vgg.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

print("Навчання VGG16 (Feature Extraction)...")
history_vgg_1 = model_vgg.fit(x_train_vgg, y_train, epochs=5, batch_size=64, validation_data=(x_test_vgg, y_test))

print("Fine-tuning VGG16...")
conv_base.trainable = True
for layer in conv_base.layers[:-4]:
    layer.trainable = False

model_vgg.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

history_vgg_2 = model_vgg.fit(x_train_vgg, y_train, epochs=5, batch_size=64, validation_data=(x_test_vgg, y_test))

# Об'єднання історії навчання для VGG (щоб графік був повним)
full_history_vgg = {}
for k in history_vgg_1.history.keys():
    full_history_vgg[k] = history_vgg_1.history[k] + history_vgg_2.history[k]

# Збереження моделі VGG та історії
print("Збереження VGG...")
model_vgg.save('model_vgg.h5')
with open('history_vgg.pkl', 'wb') as f:
    pickle.dump(full_history_vgg, f)

print("Готово! Моделі збережено.")