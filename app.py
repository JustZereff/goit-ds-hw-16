import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import pickle

# Налаштування сторінки
st.set_page_config(page_title="Fashion MNIST Classifier", layout="wide")

# Назви класів Fashion MNIST
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Функції для завантаження (кешуємо, щоб не вантажити при кожному кліку)
@st.cache_resource
def load_models():
    model_cnn = tf.keras.models.load_model('model_cnn.h5')
    model_vgg = tf.keras.models.load_model('model_vgg.h5')
    return model_cnn, model_vgg

@st.cache_data
def load_histories():
    with open('history_cnn.pkl', 'rb') as f:
        history_cnn = pickle.load(f)
    with open('history_vgg.pkl', 'rb') as f:
        history_vgg = pickle.load(f)
    return history_cnn, history_vgg

# Завантажуємо ресурси
try:
    model_cnn, model_vgg = load_models()
    history_cnn, history_vgg = load_histories()
except Exception as e:
    st.error(f"Помилка завантаження моделей. Спочатку запустіть скрипт навчання! Деталі: {e}")
    st.stop()

# --- БІЧНА ПАНЕЛЬ ---
st.sidebar.title("Налаштування")
model_type = st.sidebar.radio("Оберіть модель:", ("Custom CNN", "VGG16"))

uploaded_file = st.sidebar.file_uploader("Завантажте зображення одягу", type=["jpg", "png", "jpeg"])

# Чекбокс для інверсії кольору (Fashion MNIST - це біле на чорному, а фото часто навпаки)
invert_colors = st.sidebar.checkbox("Інвертувати кольори (якщо фото на білому фоні)", value=True)

# --- ОСНОВНА ЧАСТИНА ---
st.title("👕 Класифікація одягу (Fashion MNIST)")
st.write(f"Використовується модель: **{model_type}**")

# 1. Візуалізація графіків навчання
st.header("📊 Графіки навчання моделі")
col1, col2 = st.columns(2)

current_history = history_cnn if model_type == "Custom CNN" else history_vgg

# Графік втрат (Loss)
with col1:
    fig_loss, ax_loss = plt.subplots()
    ax_loss.plot(current_history['loss'], label='Train Loss')
    ax_loss.plot(current_history['val_loss'], label='Val Loss')
    ax_loss.set_title('Loss over Epochs')
    ax_loss.set_xlabel('Epochs')
    ax_loss.set_ylabel('Loss')
    ax_loss.legend()
    st.pyplot(fig_loss)

# Графік точності (Accuracy)
with col2:
    fig_acc, ax_acc = plt.subplots()
    ax_acc.plot(current_history['accuracy'], label='Train Accuracy')
    ax_acc.plot(current_history['val_accuracy'], label='Val Accuracy')
    ax_acc.set_title('Accuracy over Epochs')
    ax_acc.set_xlabel('Epochs')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.legend()
    st.pyplot(fig_acc)

# 2. Класифікація зображення
st.header("🖼️ Тестування на власному зображенні")

if uploaded_file is not None:
    # Відображення
    image = Image.open(uploaded_file)
    st.image(image, caption='Завантажене зображення', width=300)

    # Обробка зображення
    # Перетворюємо в Grayscale
    img_gray = ImageOps.grayscale(image)
    
    if invert_colors:
        img_gray = ImageOps.invert(img_gray)
    
    # Вибір моделі та підготовка розмірів
    if model_type == "Custom CNN":
        # Для CNN треба 28x28, 1 канал
        img_resized = img_gray.resize((28, 28))
        img_array = np.array(img_resized) / 255.0
        img_input = img_array.reshape(1, 28, 28, 1)
        
        current_model = model_cnn
        
    else: # VGG16
        # Для VGG треба 32x32, 3 канали (імітуємо RGB)
        img_resized = img_gray.resize((32, 32))
        img_array = np.array(img_resized) / 255.0
        # Конвертація 1 каналу в 3 канали
        img_rgb = np.stack((img_array,)*3, axis=-1)
        img_input = img_rgb.reshape(1, 32, 32, 3)
        
        current_model = model_vgg

    # Передбачення
    if st.button('Класифікувати'):
        prediction = current_model.predict(img_input)
        predicted_class_idx = np.argmax(prediction)
        predicted_class_name = class_names[predicted_class_idx]
        confidence = np.max(prediction) * 100

        st.success(f"Передбачений клас: **{predicted_class_name}** ({confidence:.2f}%)")

        # Графік ймовірностей
        st.subheader("Ймовірності для всіх класів:")
        fig_prob, ax_prob = plt.subplots(figsize=(10, 5))
        bars = ax_prob.bar(class_names, prediction[0], color='skyblue')
        bars[predicted_class_idx].set_color('orange') # Виділяємо переможця
        plt.xticks(rotation=45)
        plt.ylabel('Ймовірність')
        st.pyplot(fig_prob)

else:
    st.info("Будь ласка, завантажте зображення у бічній панелі.")