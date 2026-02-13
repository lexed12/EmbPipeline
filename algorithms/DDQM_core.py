import cv2
import numpy as np
from typing import List, Tuple, Literal, Union
from translate import *

# Определение типов каналов для встраивания
EmbeddingType = Literal['R', 'G', 'B', 'RG', 'RB', 'GB', 'RGB', 'Y']

channels = 1
high_thresh = 50
low_thresh = 5

# --------------------------------------------------------------------------
# Вспомогательные функции для работы с цветными каналами

def get_channels_from_mode(mode: EmbeddingType) -> List[int]:
    """Возвращает список индексов каналов для заданного режима"""
    channel_map = {
        'R': [2],      # OpenCV хранит как BGR
        'G': [1],
        'B': [0],
        'RG': [2, 1],
        'RB': [2, 0],
        'GB': [1, 0],
        'RGB': [2, 1, 0],
        'Y': [-1]      # Специальный случай для градаций серого
    }
    return channel_map.get(mode.upper(), [2, 1, 0])

# --------------------------------------------------------------------------
# Разделение изображения (оптимизированная версия)
def segdiv(image: np.ndarray) -> List[np.ndarray]:
    """Разделение изображения на блоки 8x8 с дополнением при необходимости."""
    block_size = 8
    rows, height = image.shape
    
    # Вычисляем необходимое дополнение
    pad_rows = (block_size - rows % block_size) % block_size
    pad_cols = (block_size - height % block_size) % block_size
    
    # Дополняем изображение (если нужно)
    if pad_rows > 0 or pad_cols > 0:
        image = np.pad(image, ((0, pad_rows), (0, pad_cols)), mode='constant')
    
    blocks = []
    for x in range(0, rows + pad_rows, block_size):
        for y in range(0, height + pad_cols, block_size):
            blocks.append(image[x:x+block_size, y:y+block_size])
    
    return blocks

# --------------------------------------------------------------------------
# Классификация блоков (оптимизированная версия)

def compute_gradients(block: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Вычисляет горизонтальный и вертикальный градиенты."""
    gx = np.zeros_like(block, dtype=np.float32)
    gy = np.zeros_like(block, dtype=np.float32)
    
    gx[:, 1:-1] = block[:, 2:] - block[:, :-2]
    gy[1:-1, :] = block[2:, :] - block[:-2, :]
    
    return gx, gy

def classify_block(block: np.ndarray) -> Tuple[str, float]:
    """Классифицирует блок 8×8 на три категории."""
    gx, gy = compute_gradients(block)
    grad_mag = np.sqrt(gx**2 + gy**2)
    
    max_grad = np.max(grad_mag)
    mean_grad = np.mean(grad_mag)
    
    if max_grad > high_thresh:
        return 'sharp', mean_grad
    elif mean_grad < low_thresh:
        return 'noise', mean_grad
    else:
        return 'smooth', mean_grad

def pixel_classify(block: np.ndarray) -> np.ndarray:
    """Классификация пикселей в блоке с проверкой размеров."""
    # Получаем фактические размеры блока
    rows, cols = block.shape if len(block.shape) == 2 else (block.shape[0], block.shape[1])
    
    # Создаем маску правильного размера
    zone_block = np.zeros((rows, cols), dtype=int)
    const_B = 0.01
    sharp, mean_grad = classify_block(block)
    
    if sharp in ('sharp', 'smooth'):
        cond1 = block <= mean_grad - const_B
        cond2 = block >= mean_grad + const_B
        
        # Убедимся, что условия имеют правильный размер
        cond1 = cond1[:rows, :cols]
        cond2 = cond2[:rows, :cols]
        
        zone_block[cond1] = 1
        zone_block[cond2] = 2
        zone_block[~(cond1 | cond2)] = 3
    else:  # 'noise'
        cond1 = block < mean_grad
        cond2 = block > mean_grad
        
        # Убедимся, что условия имеют правильный размер
        cond1 = cond1[:rows, :cols]
        cond2 = cond2[:rows, :cols]
        
        zone_block[cond1] = 1
        zone_block[cond2] = 2
        zone_block[~(cond1 | cond2)] = 3
    
    return zone_block

# --------------------------------------------------------------------------
# Создание масок (оптимизированная версия)

def create_checker_mask(block_size: int = 8, subblock_size: int = 4) -> np.ndarray:
    """Создает шахматную маску для блока."""
    if block_size % subblock_size != 0:
        raise ValueError("block_size должен быть кратен subblock_size")
    
    pattern = np.array([[0, 1], [1, 0]])
    mask = np.kron(pattern, np.ones((subblock_size, subblock_size), dtype=np.uint8))
    
    return mask[:block_size, :block_size]

def create_random_mask(block_size: int = 8, subblock_size: int = 4, seed: int = None) -> np.ndarray:
    """Создает псевдослучайную маску для блока."""
    if block_size % subblock_size != 0:
        raise ValueError("block_size должен быть кратен subblock_size")
    
    if seed is not None:
        np.random.seed(seed)
    
    num_subblocks = (block_size // subblock_size) ** 2
    assignments = np.random.randint(0, 2, num_subblocks)
    
    mask = np.repeat(np.repeat(
        assignments.reshape(block_size // subblock_size, block_size // subblock_size),
        subblock_size, axis=0),
        subblock_size, axis=1)
    
    return mask

# --------------------------------------------------------------------------
# Операции встраивания/извлечения (оптимизированные версии)

def meansum_insert(block: np.ndarray, zone_mask: np.ndarray, 
                  category_mask: np.ndarray, message: str) -> np.ndarray:
    """Оптимизированная версия сканирующего сложения."""
    E = 5.0
    eps = 1e-10
    
    # Создаем маски для всех комбинаций
    masks = {
        'A1': (zone_mask == 0) & (category_mask == 1),
        'A2': (zone_mask == 0) & (category_mask == 2),
        'Z1': (zone_mask == 1) & (category_mask == 1),
        'Z2': (zone_mask == 1) & (category_mask == 2)
    }
    
    # Вычисляем средние и количества
    means = {k: np.mean(block[v]) if np.any(v) else 0 for k, v in masks.items()}
    counts = {k: np.sum(v) for k, v in masks.items()}
    
    # Вычисляем L
    L = np.zeros(2)
    for x in range(2):
        total = counts[f'A{x+1}'] + counts[f'Z{x+1}'] + eps
        L[x] = (means[f'A{x+1}'] * counts[f'A{x+1}'] + means[f'Z{x+1}'] * counts[f'Z{x+1}']) / total
    
    # Решаем систему уравнений
    l1 = np.zeros((2, 2))
    for x in range(2):
        n = np.array([[counts[f'A{x+1}'], counts[f'Z{x+1}']], 
                      [1, -1 if message == '1' else 1]])
        b = np.array([L[x] * (counts[f'A{x+1}'] + counts[f'Z{x+1}']), E])
        l1[x] = np.linalg.lstsq(n, b, rcond=None)[0]
    
    result = np.array([l1[0] - L[0], l1[1] - L[1]])
    return result

def modification_pixel(block: np.ndarray, zone_mask: np.ndarray, 
                      category_mask: np.ndarray, message: str) -> np.ndarray:
    """Исправленная версия модификации пикселей с отладкой."""
    insert_result = meansum_insert(block, zone_mask, category_mask, message)
    modified_block = block.astype(np.float64)
    
    # Создаем маски для всех комбинаций
    masks = {
        'A1': (zone_mask == 0) & (category_mask == 1),
        'A2': (zone_mask == 0) & (category_mask == 2),
        'Z1': (zone_mask == 1) & (category_mask == 1),
        'Z2': (zone_mask == 1) & (category_mask == 2)
    }
    

    
    # Применяем изменения
    delta_values = {
        'A1': insert_result[0, 0],
        'Z1': insert_result[1, 0],
        'A2': insert_result[0, 1],
        'Z2': insert_result[1, 1]
    }

    
    for name, mask in masks.items():
        if np.any(mask):
            delta = delta_values[name]
            # Проверяем изменение
            old_values = modified_block[mask]
            modified_block[mask] += delta
            new_values = modified_block[mask]

    

    # Обрезаем значения
    modified_block = np.clip(modified_block, 0, 255)
    
    # Конвертируем и проверяем
    result = modified_block.astype(np.uint8)

    
    return result

def segpair(segments: List[np.ndarray], original_image: np.ndarray) -> np.ndarray:
    """Склеивание изображения из блоков с учетом оригинальных размеров."""
    block_size = 8
    rows, height = original_image.shape
    reconstructed = np.zeros_like(original_image, dtype=np.float64)
    
    index = 0
    for x in range(0, rows, block_size):
        for y in range(0, height, block_size):
            end_x = min(x + block_size, rows)
            end_y = min(y + block_size, height)
            
            if index < len(segments):
                block = segments[index]
                # Берем только нужную часть блока
                reconstructed[x:end_x, y:end_y] = block[:end_x-x, :end_y-y]
                index += 1
    
    return np.clip(reconstructed, 0, 255).astype(np.uint8)

# --------------------------------------------------------------------------
# Функции для декодирования (оптимизированные версии)

def numerator_pixel_dec(block: np.ndarray, zone_mask: np.ndarray, 
                       category_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Оптимизированная версия для декодирования."""
    masks = {
        'A1': (zone_mask == 0) & (category_mask == 1),
        'A2': (zone_mask == 0) & (category_mask == 2),
        'Z1': (zone_mask == 1) & (category_mask == 1),
        'Z2': (zone_mask == 1) & (category_mask == 2)
    }
    
    means = np.zeros((2, 2))
    counts = np.zeros((2, 2), dtype=int)
    
    means[0, 0] = np.mean(block[masks['A1']]) if np.any(masks['A1']) else 0
    means[0, 1] = np.mean(block[masks['A2']]) if np.any(masks['A2']) else 0
    means[1, 0] = np.mean(block[masks['Z1']]) if np.any(masks['Z1']) else 0
    means[1, 1] = np.mean(block[masks['Z2']]) if np.any(masks['Z2']) else 0
    
    counts[0, 0] = np.sum(masks['A1'])
    counts[0, 1] = np.sum(masks['A2'])
    counts[1, 0] = np.sum(masks['Z1'])
    counts[1, 1] = np.sum(masks['Z2'])
    
    return counts, means

def dif_mean_dec(matrix: np.ndarray) -> List[float]:
    """Оптимизированная версия вычисления разности."""
    return [matrix[0, 0] - matrix[1, 0], matrix[0, 1] - matrix[1, 1]]

def decis_maker_dec(matrix: List[float], n: np.ndarray) -> str:
    """Оптимизированная версия принятия решения."""
    message = '0'
    sigma1, sigma2 = matrix
    ed = 0.05
    
    if sigma1 * sigma2 > ed:
        if sigma1 > 0 and sigma2 > 0:
            message = '1'
        elif sigma1 < 0 and sigma2 < 0:
            message = '0'
    elif sigma1 * sigma2 < -ed:
        sigma = sigma1 * (n[0, 0] + n[1, 0]) + sigma2 * (n[0, 1] + n[1, 1])
        message = '1' if sigma > 0 else '0'
    else:
        sigma = sigma1 if abs(sigma1) > abs(sigma2) else sigma2
        message = '1' if sigma > 0 else '0'
    
    return message

# --------------------------------------------------------------------------
# Основные функции кодирования/декодирования с поддержкой цветных изображений

def encode(input_image_path: str, output_image_path: str, 
           secret_message: str, color_mode: EmbeddingType = 'RGB') -> Tuple[bool, str, int]:
    """Кодирование сообщения в изображение со всеми цветовыми режимами."""
    # Загрузка изображения
    img = cv2.imread(input_image_path)
    if img is None:
        raise ValueError(f"Не удалось загрузить изображение: {input_image_path}")
    
    # Получаем каналы для обработки
    channels_list = get_channels_from_mode(color_mode)
    
    if color_mode == 'Y':
        # Режим градаций серого
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()
        
        # Разделение на блоки
        blocks = segdiv(gray_img)
        blocks_count = len(blocks)
        
        # Обрезаем сообщение если нужно
        if len(secret_message) > blocks_count:
            truncated_message = secret_message[:blocks_count]
            print(f"Сообщение обрезано до {blocks_count} бит")
        else:
            truncated_message = secret_message
        
        # Дополняем нулями если нужно
        if len(truncated_message) < blocks_count:
            truncated_message = truncated_message.ljust(blocks_count, '0')
        
        # Встраивание
        mask = create_checker_mask()
        modified_blocks = []
        
        for block, msg_bit in zip(blocks, truncated_message):
            zone_classification = pixel_classify(block)
            modified_block = modification_pixel(
                block.copy(), 
                mask, 
                zone_classification, 
                msg_bit
            )
            modified_blocks.append(modified_block)
        
        # Сборка
        encoded_img = segpair(modified_blocks, gray_img)
        
    else:
        # Цветные режимы
        # Создаем копию исходного изображения
        encoded_img = img.copy()
        
        for channel_idx in channels_list:
            # Берем конкретный канал
            channel = img[:, :, channel_idx].copy()
            
            # Разделение на блоки
            blocks = segdiv(channel)
            blocks_count = len(blocks)
            
            # Определяем сколько бит встроить в этот канал
            # Просто делим сообщение поровну между каналами
            bits_per_channel = len(secret_message) // len(channels_list)
            start_idx = channels_list.index(channel_idx) * bits_per_channel
            
            if channels_list.index(channel_idx) == len(channels_list) - 1:
                # Последний канал берет все оставшиеся биты
                channel_bits = secret_message[start_idx:]
            else:
                channel_bits = secret_message[start_idx:start_idx + bits_per_channel]
            
            if len(channel_bits) == 0:
                continue
            
            # Дополняем если нужно
            if len(channel_bits) < blocks_count:
                channel_bits = channel_bits.ljust(blocks_count, '0')
            elif len(channel_bits) > blocks_count:
                channel_bits = channel_bits[:blocks_count]
            
            # Встраивание в канал
            mask = create_checker_mask()
            modified_blocks = []
            
            for block, msg_bit in zip(blocks, channel_bits):
                zone_classification = pixel_classify(block)
                modified_block = modification_pixel(
                    block.copy(), 
                    mask, 
                    zone_classification, 
                    msg_bit
                )
                modified_blocks.append(modified_block)
            
            # Сборка канала
            encoded_channel = segpair(modified_blocks, channel)
            
            # Обновляем только этот канал в итоговом изображении
            encoded_img[:, :, channel_idx] = encoded_channel
    
    # Сохраняем результат
    cv2.imwrite(output_image_path, encoded_img)
    
    # Возвращаем сообщение (полное, даже если не всё встроилось)
    return True, secret_message, len(secret_message)

def decode(encoded_image_path: str, color_mode: EmbeddingType = 'RGB') -> str:
    """Декодирование сообщения из изображения."""
    # Загрузка изображения
    img = cv2.imread(encoded_image_path)
    if img is None:
        raise ValueError(f"Не удалось загрузить изображение: {encoded_image_path}")
    
    # Получаем каналы для обработки
    channels_list = get_channels_from_mode(color_mode)
    
    extracted_bits_list = []
    
    if color_mode == 'Y':
        # Режим градаций серого
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()
        
        # Разделение на блоки
        blocks = segdiv(gray_img)
        mask = create_checker_mask()
        
        # Извлечение битов
        message_bits = []
        for block in blocks:
            zone_classification = pixel_classify(block)
            n, result = numerator_pixel_dec(block, mask, zone_classification)
            sigma = dif_mean_dec(result)
            bit = decis_maker_dec(sigma, n)
            
            # Инвертируем бит
            inverted_bit = '1' if bit == '0' else '0'
            message_bits.append(inverted_bit)
        
        extracted_bits_list.append(''.join(message_bits))
        
    else:
        # Цветные режимы
        for channel_idx in channels_list:
            # Берем конкретный канал
            channel = img[:, :, channel_idx].copy()
            
            # Разделение на блоки
            blocks = segdiv(channel)
            mask = create_checker_mask()
            
            # Извлечение битов из канала
            message_bits = []
            for block in blocks:
                zone_classification = pixel_classify(block)
                n, result = numerator_pixel_dec(block, mask, zone_classification)
                sigma = dif_mean_dec(result)
                bit = decis_maker_dec(sigma, n)
                
                # Инвертируем бит
                inverted_bit = '1' if bit == '0' else '0'
                message_bits.append(inverted_bit)
            
            extracted_bits_list.append(''.join(message_bits))
    
    # Объединяем биты из всех каналов
    # Простая конкатенация
    return ''.join(extracted_bits_list)

# Вспомогательные функции остаются без изменений

if __name__ == "__main__":
    text = read_text_from_file("input_message.txt")
    bits = text_to_bits(text)
    save_text_to_file("bits_file.txt", bits)
    encode("vulture-md.png","output1.png",bits,"RGB")
    cv2.waitKey(0)
