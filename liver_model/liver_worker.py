import numpy as np
import pydicom
import tensorflow as tf

import cv2
#from medpy.metric import dc, jc
import os
import tf2onnx
import onnxruntime as ort


def convert_and_model_from_h5_to_onnx(model_path):
    # 1. Сначала конвертируем модель в ONNX (делается один раз)

    # Загружаем TF модель
    tf_model = tf.keras.models.load_model(model_path, compile=False)

    # Спецификация входа
    input_signature = [tf.TensorSpec(tf_model.input_shape, tf.float32, name='input')]

    # Конвертация
    onnx_model, _ = tf2onnx.convert.from_keras(
        tf_model,
        input_signature,
    )

    # Сохраняем ONNX модель
    onnx_path = model_path.replace('.h5', '.onnx').replace('.keras', '.onnx')
    with open(onnx_path, 'wb') as f:
        f.write(onnx_model.SerializeToString())
    return onnx_path

def predict_with_model(model_path, image_path):
    """
    Конвертируем TF модель в ONNX и используем ONNX Runtime
    который не имеет ограничений по формату данных
    """
    if "unet_r.onnx" not in os.listdir():
        onnx_path = convert_and_model_from_h5_to_onnx(model_path)
    else:
        onnx_path = model_path.replace('.h5', '.onnx').replace('.keras', '.onnx')
        print(onnx_path)

    # 2. Загружаем ONNX модель
    sess = ort.InferenceSession(onnx_path)

    # 3. Загружаем и предобрабатываем изображение
    dicom = pydicom.dcmread(image_path)
    img = dicom.pixel_array.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-7)
    img = cv2.resize(img, (512, 512))

    # 4. Подготавливаем вход в NCHW формате
    img_input = img.reshape(1, 1, 512, 512).astype(np.float32)

    # 5. Делаем предсказание
    input_name = sess.get_inputs()[0].name
    prediction = sess.run(None, {input_name: img_input})[0]

    return prediction

def save_prediction_with_contours(image, prediction, save_path, contour_color=(0, 255, 0),
                                  line_thickness=2, alpha=0.5, color_map='autumn'):
    """
    Сохраняет предсказание с наложением на изображение и контурами.
    Legacy. Рекомендуется использовать
    Parameters:
    -----------
    image : np.ndarray
        Оригинальное изображение в формате (H, W) или (H, W, 3)
    prediction : np.ndarray
        Предсказание модели в формате (H, W), (1, H, W), (H, W, 1) или (1, H, W, 1)
    save_path : str
        Путь для сохранения изображения
    contour_color : tuple
        Цвет контуров в формате BGR (по умолчанию зеленый)
    line_thickness : int
        Толщина линий контуров
    alpha : float
        Прозрачность наложения маски (0-1)
    color_map : str
        Цветовая карта для визуализации ('autumn', 'hot', 'jet', 'viridis')
    """
    # Убедимся, что prediction в правильном формате (H, W)
    original_shape = prediction.shape
    print(f"Original prediction shape: {original_shape}")

    # Убираем все единичные измерения
    while len(prediction.shape) > 2 and prediction.shape[0] == 1:
        prediction = np.squeeze(prediction, axis=0)

    # Если остались измерения типа (H, W, 1)
    if len(prediction.shape) == 3 and prediction.shape[2] == 1:
        prediction = np.squeeze(prediction, axis=2)

    print(f"Processed prediction shape: {prediction.shape}")

    # Убедимся, что изображение в правильном формате
    if len(image.shape) == 2:
        # Если изображение grayscale, конвертируем в RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 1:
        image_rgb = cv2.cvtColor(image.squeeze(), cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = image.copy()

    # Нормализуем изображение к диапазону 0-255
    if image_rgb.max() <= 1.0:
        image_rgb = (image_rgb * 255).astype(np.uint8)

    # Нормализуем маску к диапазону 0-255
    if prediction.max() <= 1.0:
        pred_mask_8bit = (prediction * 255).astype(np.uint8)
    else:
        pred_mask_8bit = prediction.astype(np.uint8)

    # Получаем размеры
    height, width = pred_mask_8bit.shape

    # Создаем копию оригинального изображения для результата
    result = image_rgb.copy()

    if pred_mask_8bit.max() > 0:
        # Создаем бинарную маску
        if pred_mask_8bit.max() > 1:
            mask_binary = (pred_mask_8bit > 127).astype(np.uint8) * 255
        else:
            mask_binary = (pred_mask_8bit > 0).astype(np.uint8) * 255

        # Создаем цветное представление маски
        mask_colored = np.zeros((height, width, 3), dtype=np.uint8)

        # Применяем выбранную цветовую карту
        if color_map == 'autumn':
            # Осенняя карта: от желтого к красному
            mask_colored[:, :, 0] = 0  # Blue channel
            mask_colored[:, :, 1] = (mask_binary * 0.65).astype(np.uint8)  # Green channel (65%)
            mask_colored[:, :, 2] = mask_binary  # Red channel
        elif color_map == 'hot':
            # Горячая карта: черный-красный-желтый-белый
            normalized = mask_binary.astype(float) / 255.0
            mask_colored[:, :, 2] = (np.minimum(normalized * 3, 1) * 255).astype(np.uint8)  # R
            mask_colored[:, :, 1] = (np.maximum(np.minimum((normalized - 0.33) * 3, 1), 0) * 255).astype(np.uint8)  # G
            mask_colored[:, :, 0] = (np.maximum(np.minimum((normalized - 0.66) * 3, 1), 0) * 255).astype(np.uint8)  # B
        elif color_map == 'jet':
            # Jet карта: синий-голубой-желтый-красный
            normalized = mask_binary.astype(float) / 255.0
            mask_colored[:, :, 0] = (np.maximum(1.5 - 4 * np.abs(normalized - 0.75), 0) * 255).astype(np.uint8)
            mask_colored[:, :, 1] = (np.maximum(1.5 - 4 * np.abs(normalized - 0.5), 0) * 255).astype(np.uint8)
            mask_colored[:, :, 2] = (np.maximum(1.5 - 4 * np.abs(normalized - 0.25), 0) * 255).astype(np.uint8)
        else:  # viridis или по умолчанию
            # Виридис-подобная карта: фиолетовый-зеленый-желтый
            normalized = mask_binary.astype(float) / 255.0
            mask_colored[:, :, 2] = (normalized * 255 * 0.4).astype(np.uint8)  # R
            mask_colored[:, :, 1] = (normalized * 255 * 0.7).astype(np.uint8)  # G
            mask_colored[:, :, 0] = (normalized * 255 * 0.9).astype(np.uint8)  # B

        # Накладываем цветную маску на оригинальное изображение
        mask_alpha = (mask_binary > 0).astype(float) * alpha

        # Применяем альфа-смешение
        for c in range(3):
            result[:, :, c] = (result[:, :, c] * (1 - mask_alpha) +
                               mask_colored[:, :, c] * mask_alpha).astype(np.uint8)

        # Находим контуры
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Рисуем контуры поверх результата
        if contours:
            cv2.drawContours(result, contours, -1, contour_color, line_thickness)

        # Создаем директорию для сохранения, если её нет
        output_dir = os.path.dirname(save_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # Сохраняем изображение
        cv2.imwrite(save_path, result)

        print(f"Результат сохранен в: {save_path}")
        print(f"Размер: {height}x{width}")
        print(f"Найдено контуров: {len(contours)}")
        print(f"Цветовая карта: {color_map}")
        print(f"Прозрачность: {alpha}")
    else:
        # Если маска пустая, сохраняем просто оригинальное изображение
        output_dir = os.path.dirname(save_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        cv2.imwrite(save_path, result)
        print(f"Пустая маска, сохранено оригинальное изображение: {save_path}")
        print(f"Размер: {height}x{width}")


def get_prediction_as_jpg(image_path, model_path, contour_color=(0, 255, 0),
                          line_thickness=2, alpha=0.5, color_map='autumn'):

    """
    Получает предсказание модели и возвращает визуализацию в виде байтов.

    Parameters:
    -----------
    model_path : str
        Путь к модели (.h5, .keras или .onnx)
    image_path : str
        Путь к DICOM изображению
    contour_color : tuple
        Цвет контуров в формате BGR (по умолчанию зеленый)
    line_thickness : int
        Толщина линий контуров
    alpha : float
        Прозрачность наложения маски (0-1)
    color_map : str
        Цветовая карта для визуализации ('autumn', 'hot', 'jet', 'viridis')

    Returns:
    --------
    bytes
        Байтовое представление изображения в формате JPEG
    """

    # 1. Конвертируем модель в ONNX при необходимости
    if "unet_r.onnx" not in os.listdir():
        onnx_path = convert_and_model_from_h5_to_onnx(model_path)
    else:
        onnx_path = model_path.replace('.h5', '.onnx').replace('.keras', '.onnx')

    # 2. Загружаем ONNX модель
    sess = ort.InferenceSession(onnx_path)

    # 3. Загружаем и предобрабатываем изображение
    dicom = pydicom.dcmread(image_path)
    img = dicom.pixel_array.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + 1e-7)
    img = cv2.resize(img, (512, 512))

    # Сохраняем оригинальное изображение для визуализации
    original_img = img.copy()

    # 4. Подготавливаем вход в NCHW формате
    img_input = original_img.reshape(1, 1, 512, 512).astype(np.float32)

    # 5. Делаем предсказание
    input_name = sess.get_inputs()[0].name
    prediction = sess.run(None, {input_name: img_input})[0]

    # 6. Обрабатываем предсказание
    processed_prediction = prediction.copy()
    original_shape = processed_prediction.shape
    print(f"Original prediction shape: {original_shape}")

    # Убираем все единичные измерения
    while len(processed_prediction.shape) > 2 and processed_prediction.shape[0] == 1:
        processed_prediction = np.squeeze(processed_prediction, axis=0)

    # Если остались измерения типа (H, W, 1)
    if len(processed_prediction.shape) == 3 and processed_prediction.shape[2] == 1:
        processed_prediction = np.squeeze(processed_prediction, axis=2)

    print(f"Processed prediction shape: {processed_prediction.shape}")

    # 7. Подготавливаем оригинальное изображение для визуализации
    if len(original_img.shape) == 2:
        # Если изображение grayscale, конвертируем в RGB
        image_rgb = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    elif original_img.shape[2] == 1:
        image_rgb = cv2.cvtColor(original_img.squeeze(), cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = original_img.copy()

    # Нормализуем изображение к диапазону 0-255
    if image_rgb.max() <= 1.0:
        image_rgb = (image_rgb * 255).astype(np.uint8)

    # 8. Нормализуем маску к диапазону 0-255
    if processed_prediction.max() <= 1.0:
        pred_mask_8bit = (processed_prediction * 255).astype(np.uint8)
    else:
        pred_mask_8bit = processed_prediction.astype(np.uint8)

    # 9. Получаем размеры
    height, width = pred_mask_8bit.shape

    # 10. Создаем копию оригинального изображения для результата
    result = image_rgb.copy()

    if pred_mask_8bit.max() > 0:
        # Создаем бинарную маску
        if pred_mask_8bit.max() > 1:
            mask_binary = (pred_mask_8bit > 127).astype(np.uint8) * 255
        else:
            mask_binary = (pred_mask_8bit > 0).astype(np.uint8) * 255

        # Создаем цветное представление маски
        mask_colored = np.zeros((height, width, 3), dtype=np.uint8)

        # Применяем выбранную цветовую карту
        if color_map == 'autumn':
            # Осенняя карта: от желтого к красному
            mask_colored[:, :, 0] = 0  # Blue channel
            mask_colored[:, :, 1] = (mask_binary * 0.65).astype(np.uint8)  # Green channel (65%)
            mask_colored[:, :, 2] = mask_binary  # Red channel
        elif color_map == 'hot':
            # Горячая карта: черный-красный-желтый-белый
            normalized = mask_binary.astype(float) / 255.0
            mask_colored[:, :, 2] = (np.minimum(normalized * 3, 1) * 255).astype(np.uint8)  # R
            mask_colored[:, :, 1] = (np.maximum(np.minimum((normalized - 0.33) * 3, 1), 0) * 255).astype(np.uint8)  # G
            mask_colored[:, :, 0] = (np.maximum(np.minimum((normalized - 0.66) * 3, 1), 0) * 255).astype(np.uint8)  # B
        elif color_map == 'jet':
            # Jet карта: синий-голубой-желтый-красный
            normalized = mask_binary.astype(float) / 255.0
            mask_colored[:, :, 0] = (np.maximum(1.5 - 4 * np.abs(normalized - 0.75), 0) * 255).astype(np.uint8)
            mask_colored[:, :, 1] = (np.maximum(1.5 - 4 * np.abs(normalized - 0.5), 0) * 255).astype(np.uint8)
            mask_colored[:, :, 2] = (np.maximum(1.5 - 4 * np.abs(normalized - 0.25), 0) * 255).astype(np.uint8)
        else:  # viridis или по умолчанию
            # Виридис-подобная карта: фиолетовый-зеленый-желтый
            normalized = mask_binary.astype(float) / 255.0
            mask_colored[:, :, 2] = (normalized * 255 * 0.4).astype(np.uint8)  # R
            mask_colored[:, :, 1] = (normalized * 255 * 0.7).astype(np.uint8)  # G
            mask_colored[:, :, 0] = (normalized * 255 * 0.9).astype(np.uint8)  # B

        # Накладываем цветную маску на оригинальное изображение
        mask_alpha = (mask_binary > 0).astype(float) * alpha

        # Применяем альфа-смешение
        for c in range(3):
            result[:, :, c] = (result[:, :, c] * (1 - mask_alpha) +
                               mask_colored[:, :, c] * mask_alpha).astype(np.uint8)

        # Находим контуры
        contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Рисуем контуры поверх результата
        if contours:
            cv2.drawContours(result, contours, -1, contour_color, line_thickness)

        print(f"Размер результата: {height}x{width}")
        print(f"Найдено контуров: {len(contours)}")
        print(f"Цветовая карта: {color_map}")
        print(f"Прозрачность: {alpha}")
    else:
        print(f"Пустая маска, возвращено оригинальное изображение")
        print(f"Размер: {height}x{width}")

    # 11. Конвертируем результат в байты (формат JPEG)
    _, encoded_image = cv2.imencode('.jpg', result)
    image_bytes = encoded_image.tobytes()

    return image_bytes


if __name__ == "__main__":
    result = predict_with_model('unet_r.h5', 'test.dcm')

    dicom = pydicom.dcmread('test.dcm')
    image = dicom.pixel_array.astype(np.float32)
    image = (image - image.min()) / (image.max() - image.min() + 1e-7)
    image = cv2.resize(image, (512, 512))

    save_prediction_with_contours(
        image=image,
        prediction=result,
        save_path="result_with_overlay.png",
        contour_color=(0, 255, 0),  # Зеленые контуры
        line_thickness=2,
        alpha=0.5,  # Полупрозрачное наложение
        color_map='autumn'
    )
