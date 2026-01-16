import os
import tempfile
from django.http import HttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.core.files.uploadedfile import UploadedFile
from django.shortcuts import render

import pydicom
from PIL import Image
import io
import base64
import json

from .liver_worker import get_prediction_as_jpg

@csrf_exempt
@require_http_methods(["POST"])
def process_dicom_view(request):
    """
    View для обработки DICOM изображений
    """
    try:
        # Проверяем наличие файла в запросе
        if 'dicom_file' not in request.FILES:
            return JsonResponse({
                'error': 'No DICOM file provided',
                'status': 'error'
            }, status=400)

        dicom_file: UploadedFile = request.FILES['dicom_file']

        # Проверяем расширение файла
        if not dicom_file.name.lower().endswith('.dcm'):
            return JsonResponse({
                'error': 'File must be a DICOM file (.dcm)',
                'status': 'error'
            }, status=400)

        # Сохраняем временный файл
        with tempfile.NamedTemporaryFile(delete=False, suffix='.dcm') as tmp_file:
            for chunk in dicom_file.chunks():
                tmp_file.write(chunk)
            tmp_path = tmp_file.name

        try:
            model_path = os.path.join(os.path.dirname(__file__), 'unet_r.h5')
            if not os.path.exists(model_path):
                return JsonResponse({
                    'error': f'Model file not found at {model_path}',
                    'status': 'error'
                }, status=500)
            # Обрабатываем DICOM файл с помощью модели
            processed_image = get_prediction_as_jpg(tmp_path, model_path)

            # Удаляем временный файл
            os.unlink(tmp_path)

            # Подготавливаем ответ в зависимости от типа возвращаемых данных
            if isinstance(processed_image, bytes):
                # Если возвращаются байты изображения
                return HttpResponse(
                    processed_image,
                    content_type='image/png'
                )

            elif isinstance(processed_image, Image.Image):
                # Если возвращается объект PIL Image
                img_byte_arr = io.BytesIO()
                processed_image.save(img_byte_arr, format='PNG')
                img_byte_arr = img_byte_arr.getvalue()

                return HttpResponse(
                    img_byte_arr,
                    content_type='image/png'
                )

            elif isinstance(processed_image, dict):
                # Если возвращается словарь с дополнительной информацией
                return JsonResponse({
                    'status': 'success',
                    **processed_image
                })

            else:
                return JsonResponse({
                    'error': 'Unexpected return type from model processor',
                    'status': 'error'
                }, status=500)

        except Exception as e:
            # Удаляем временный файл в случае ошибки
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise e


    except pydicom.errors.InvalidDicomError:
        return JsonResponse({
            'error': 'Invalid DICOM file',
            'status': 'error'
        }, status=400)

    except Exception as e:
        return JsonResponse({
            'error': f'Processing error: {str(e)}',
            'status': 'error'
        }, status=500)
