import cv2
import numpy as np
from translate import *
#from translate import *

def calculate_max_capacity(image_path, color_mode='RGB'):
    """
    Рассчитывает максимальную вместимость изображения в битах
    
    Args:
        image_path: путь к изображению
        color_mode: режим цветности ('R', 'G', 'B', 'RG', 'RB', 'GB', 'RGB', 'Y')
    
    Returns:
        максимальное количество бит для встраивания (уже с учетом маркера конца)
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Изображение не найдено или путь неверный")
    
    height, width = img.shape[:2]
    
    # Определяем количество каналов
    if color_mode == 'Y':
        num_channels = 1
    elif len(color_mode) == 1:
        num_channels = 1
    else:
        num_channels = len(color_mode)
    
    # Общее количество пикселей для встраивания
    total_pixels = height * width * num_channels
    
    # -16 бит для маркера конца
    max_bits = total_pixels - 16
    
    return max_bits if max_bits > 0 else 0

def encode(input_image_path, output_image_path, secret_message, color_mode='RGB'):
    """
    Скрывает битовую строку в изображении
    """
    # Читаем изображение
    img = cv2.imread(input_image_path)
    if img is None:
        raise ValueError("Изображение не найдено")
    
    height, width = img.shape[:2]
    
    # Максимальная вместимость
    max_bits = calculate_max_capacity(input_image_path, color_mode)
    
    # Обрезаем если нужно
    if len(secret_message) > max_bits:
        secret_message = secret_message[:max_bits]
        print(f"Сообщение обрезано до {max_bits} бит")
    
    # Добавляем маркер конца
    binary_message = secret_message + '1111111111111110'
    
    # Каналы для встраивания
    if color_mode == 'Y':
        # Конвертируем в серый если нужно
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        channels = [(0,)]  # Один канал, индекс 0
    else:
        # BGR порядок в OpenCV
        channel_map = {
            'R': [(2,)], 'G': [(1,)], 'B': [(0,)],
            'RG': [(2,), (1,)], 'RB': [(2,), (0,)],
            'GB': [(1,), (0,)], 'RGB': [(2,), (1,), (0,)]
        }
        channels = channel_map.get(color_mode, [(2,), (1,), (0,)])
    
    # Встраиваем
    message_index = 0
    encoded_img = img.copy()
    
    for i in range(height):
        for j in range(width):
            for channel_info in channels:
                if message_index >= len(binary_message):
                    break
                
                if len(img.shape) == 2:  # Серое изображение
                    pixel = encoded_img[i, j]
                    encoded_img[i, j] = (pixel & 0xFE) | int(binary_message[message_index])
                else:  # Цветное изображение
                    channel_idx = channel_info[0]
                    pixel = encoded_img[i, j, channel_idx]
                    encoded_img[i, j, channel_idx] = (pixel & 0xFE) | int(binary_message[message_index])
                
                message_index += 1
            
            if message_index >= len(binary_message):
                break
        if message_index >= len(binary_message):
            break
    
    # Сохраняем
    cv2.imwrite(output_image_path, encoded_img)
    return True, secret_message


if __name__ == "__main__":
    text = read_text_from_file("input_message.txt")
    bits = text_to_bits(text)
    save_text_to_file("bits_file.txt", bits)
    encode("vulture-md.png","output.png",bits,"RGB")
    cv2.waitKey(0)