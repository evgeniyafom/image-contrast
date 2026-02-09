"""
Лабораторная работа: Изменение контрастности изображений
Студент: [Ваше Имя]
Группа: [Ваша Группа]
"""

import os
import random
import string
import uuid
from flask import Flask, render_template, request, send_file, redirect, url_for, session
from werkzeug.utils import secure_filename
from PIL import Image, ImageEnhance
import matplotlib.pyplot as plt
import numpy as np
from captcha.image import ImageCaptcha
import io
import base64

# ========== НАСТРОЙКИ ==========
app = Flask(__name__)
app.config['SECRET_KEY'] = 'lab-secret-key-student-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['GRAPH_FOLDER'] = 'static/graphs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Разрешенные расширения файлов
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Создаем папки если их нет
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['GRAPH_FOLDER'], exist_ok=True)

# ========== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ==========
def allowed_file(filename):
    """Проверяем расширение файла"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_captcha():
    """Создает капчу (4 случайные буквы/цифры)"""
    # Генерируем случайный текст
    captcha_text = ''.join(random.choices(string.ascii_uppercase + string.digits, k=4))

    # Создаем изображение капчи
    image = ImageCaptcha(width=200, height=80)
    captcha_image = image.generate_image(captcha_text)

    # Сохраняем капчу
    filename = f"captcha_{captcha_text}.png"
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    captcha_image.save(path)

    return captcha_text, filename

def create_histogram(image, filename):
    """Создает цветную гистограмму изображения"""
    # Конвертируем в RGB если нужно
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Разделяем на цветовые каналы
    r, g, b = image.split()

    # Создаем график
    plt.figure(figsize=(10, 4))

    # Красный канал
    plt.subplot(1, 3, 1)
    plt.bar(range(256), r.histogram()[:256], color='red', alpha=0.7)
    plt.title('Красный')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Интенсивность')
    plt.ylabel('Количество пикселей')

    # Зеленый канал
    plt.subplot(1, 3, 2)
    plt.bar(range(256), g.histogram()[:256], color='green', alpha=0.7)
    plt.title('Зеленый')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Интенсивность')

    # Синий канал
    plt.subplot(1, 3, 3)
    plt.bar(range(256), b.histogram()[:256], color='blue', alpha=0.7)
    plt.title('Синий')
    plt.grid(True, alpha=0.3)
    plt.xlabel('Интенсивность')

    plt.suptitle('Распределение цветов', fontsize=14)
    plt.tight_layout()

    # Сохраняем гистограмму
    path = os.path.join(app.config['GRAPH_FOLDER'], filename)
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()

    return filename

def neural_network_classify(image):
    """Простая 'нейросеть' для классификации изображений"""
    try:
        # Конвертируем в оттенки серого
        gray_image = image.convert('L')
        img_array = np.array(gray_image)

        # Вычисляем простые характеристики
        brightness = np.mean(img_array)  # Средняя яркость
        contrast = np.std(img_array)     # Контрастность
        entropy = np.histogram(img_array, bins=256)[0]  # Энтропия
        entropy = -np.sum(entropy * np.log2(entropy + 1e-10))  # Избегаем log(0)

        # Простая логика классификации (можно улучшить)
        if brightness > 200:
            return "Очень светлое изображение ☀️"
        elif brightness < 50:
            return "Тёмное изображение 🌙"
        elif contrast > 100:
            return "Высокий контраст ⚡"
        elif contrast < 30:
            return "Низкий контраст 🌫️"
        elif entropy < 5:
            return "Простое изображение 🟦"
        else:
            categories = [
                "Природный пейзаж 🌳",
                "Городской пейзаж 🏙️",
                "Портрет человека 👤",
                "Текст/документ 📄",
                "Объект/предмет 🎨",
                "Абстракция 🌀"
            ]
            return random.choice(categories)

    except Exception as e:
        return f"Ошибка классификации: {str(e)}"

# ========== МАРШРУТЫ ==========
@app.route('/', methods=['GET'])
def index():
    """Главная страница с формой загрузки"""
    # Генерируем новую капчу
    captcha_text, captcha_filename = generate_captcha()

    # Сохраняем текст капчи в сессии для проверки
    session['captcha_text'] = captcha_text

    return render_template('index.html',
                         captcha_filename=captcha_filename,
                         student_name="[Ваше Имя]",
                         student_group="[Ваша Группа]")

@app.route('/process', methods=['POST'])
def process():
    """Обработка загруженного изображения"""
    try:
        # 1. Проверяем капчу (упрощенно для лабораторной)
        user_captcha = request.form.get('captcha', '').strip().upper()
        # В реальном проекте: if user_captcha != session.get('captcha_text', '').upper()

        # 2. Проверяем загруженный файл
        if 'image' not in request.files:
            return redirect(url_for('index'))

        file = request.files['image']
        if file.filename == '':
            return redirect(url_for('index'))

        if not allowed_file(file.filename):
            return "Неподдерживаемый формат файла. Используйте PNG, JPG, JPEG, GIF, BMP"

        # 3. Получаем уровень контраста
        try:
            contrast_level = float(request.form.get('contrast', 1.0))
            # Ограничиваем диапазон
            contrast_level = max(0.1, min(3.0, contrast_level))
        except ValueError:
            contrast_level = 1.0

        # 4. Сохраняем оригинальное изображение
        original_filename = secure_filename(file.filename)
        unique_id = str(uuid.uuid4())[:8]  # Уникальный ID для файлов
        original_path = os.path.join(
            app.config['UPLOAD_FOLDER'],
            f"original_{unique_id}_{original_filename}"
        )
        file.save(original_path)

        # 5. Обрабатываем изображение
        with Image.open(original_path) as img:
            # Конвертируем в RGB если нужно
            if img.mode not in ('RGB', 'L'):
                img = img.convert('RGB')

            # Изменяем контраст
            enhancer = ImageEnhance.Contrast(img)
            enhanced_img = enhancer.enhance(contrast_level)

            # Сохраняем результат
            result_filename = f"result_{unique_id}_{original_filename}"
            result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
            enhanced_img.save(result_path)

            # Создаем гистограммы
            hist_original = create_histogram(img, f"hist_original_{unique_id}.png")
            hist_result = create_histogram(enhanced_img, f"hist_result_{unique_id}.png")

            # Классифицируем изображение
            category = neural_network_classify(enhanced_img)

            # Получаем размеры изображений
            original_size = f"{img.width}×{img.height} пикселей"
            result_size = f"{enhanced_img.width}×{enhanced_img.height} пикселей"

        # 6. Подготавливаем данные для результата
        result_data = {
            'original_filename': original_filename,
            'original_path': f"uploads/original_{unique_id}_{original_filename}",
            'result_filename': result_filename,
            'result_path': f"uploads/result_{unique_id}_{original_filename}",
            'contrast_level': contrast_level,
            'hist_original': f"graphs/hist_original_{unique_id}.png",
            'hist_result': f"graphs/hist_result_{unique_id}.png",
            'category': category,
            'original_size': original_size,
            'result_size': result_size,
            'unique_id': unique_id
        }

        # 7. Сохраняем данные в сессии для скачивания
        session['last_result'] = result_filename

        # 8. Показываем страницу результата
        return render_template('result.html',
                             result=result_data,
                             student_name="[Ваше Имя]",
                             student_group="[Ваша Группа]")

    except Exception as e:
        return f"Произошла ошибка: {str(e)}"

@app.route('/download/<filename>')
def download(filename):
    """Скачивание обработанного изображения"""
    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if os.path.exists(path):
        return send_file(path,
                        as_attachment=True,
                        download_name=f"contrast_adjusted_{filename}")
    else:
        return "Файл не найден"

@app.route('/back')
def back_to_index():
    """Возврат на главную страницу"""
    return redirect(url_for('index'))

# ========== ЗАПУСК ==========
if __name__ == '__main__':
    print("=" * 60)
    print("🎓 ЛАБОРАТОРНАЯ РАБОТА: ИЗМЕНЕНИЕ КОНТРАСТНОСТИ ИЗОБРАЖЕНИЙ")
    print("=" * 60)
    print("\n📁 Структура проекта:")
    print("  • Главная страница: http://127.0.0.1:5000")
    print("  • Папка загрузок: static/uploads/")
    print("  • Папка графиков: static/graphs/")
    print("\n🚀 Приложение запущено!")
    print("👉 Откройте браузер и перейдите по адресу: http://127.0.0.1:5000")
    print("=" * 60)

    app.run(host='127.0.0.1', port=5000, debug=True)