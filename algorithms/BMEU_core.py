import cv2
import numpy as np
from typing import Tuple, Union, Literal, List
from translate import *

# Определение типов каналов для встраивания
EmbeddingType = Literal['R', 'G', 'B', 'RG', 'RB', 'GB', 'RGB', 'Y']

# Параметры алгоритма BMEU
P = 40.0  # Порог различения
PL = 5000.0  # Порог сверху
PH = 0.0  # Порог снизу

# Координаты для встраивания (позиции в блоке 8x8)
u1, v1 = 6, 2
u2, v2 = 4, 4
u3, v3 = 2, 6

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

def zigzag_transform(matrix: np.ndarray) -> np.ndarray:
    """Зигзаг-преобразование для блока 8x8"""
    n = 8
    zigzag = []
    
    for s in range(0, 2 * n - 1):
        if s < n:
            if s % 2 == 0:
                i, j = s, 0
                while i >= 0 and j < n:
                    zigzag.append(matrix[i][j])
                    i -= 1
                    j += 1
            else:
                i, j = 0, s
                while i < n and j >= 0:
                    zigzag.append(matrix[i][j])
                    i += 1
                    j -= 1
        else:
            if s % 2 == 0:
                i, j = n - 1, s - n + 1
                while i >= 0 and j < n:
                    zigzag.append(matrix[i][j])
                    i -= 1
                    j += 1
            else:
                i, j = s - n + 1, n - 1
                while i < n and j >= 0:
                    zigzag.append(matrix[i][j])
                    i += 1
                    j -= 1
    
    return np.array(zigzag)

def segdiv(image: np.ndarray, block_size: int = 8) -> List[np.ndarray]:
    """Разделение изображения на блоки 8x8"""
    height, width = image.shape
    segments = []
    
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            end_y = min(y + block_size, height)
            end_x = min(x + block_size, width)
            
            # Если блок полный 8x8
            if end_y - y == block_size and end_x - x == block_size:
                segments.append(image[y:end_y, x:end_x])
    
    return segments

def dct_blocks(segments: List[np.ndarray]) -> List[np.ndarray]:
    """Применение DCT к блокам"""
    dct_segments = []
    for block in segments:
        block_float = block.astype(np.float32) / 255.0
        dct_segments.append(cv2.dct(block_float))
    return dct_segments

def idct_blocks(segments: List[np.ndarray]) -> List[np.ndarray]:
    """Обратное DCT преобразование"""
    idct_segments = []
    for block in segments:
        idct_segments.append(cv2.idct(block))
    return idct_segments

def segpair(idct_segments: List[np.ndarray], original_shape: Tuple[int, int]) -> np.ndarray:
    """Сборка изображения из блоков"""
    block_size = 8
    height, width = original_shape
    reconstructed = np.zeros((height, width), dtype=np.uint8)
    
    idx = 0
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            end_y = min(y + block_size, height)
            end_x = min(x + block_size, width)
            
            if end_y - y == block_size and end_x - x == block_size:
                block = idct_segments[idx]
                block = np.clip(block * 255, 0, 255).astype(np.uint8)
                reconstructed[y:end_y, x:end_x] = block
                idx += 1
    
    return reconstructed

def block_suitability(dct_block: np.ndarray) -> bool:
    """Определение пригодности блока для встраивания"""
    zigzag = zigzag_transform(dct_block)
    sum_dctLF = np.sum(np.abs(zigzag[1:27])) * 255.0
    sum_dctHF = np.sum(np.abs(zigzag[43:63])) * 255.0
    
    return sum_dctLF < PL and sum_dctHF > PH

def embed_bits_in_channel(dct_segments: List[np.ndarray], bit_sequence: str) -> Tuple[List[np.ndarray], int]:
    """Встраивание битов в DCT-блоки одного канала"""
    P_dif = (P / 2) / 255.0
    embedded_blocks = []
    bits_embedded = 0
    bit_index = 0
    
    for block in dct_segments:
        if block_suitability(block) and bit_index < len(bit_sequence):
            bit = bit_sequence[bit_index]
            block_copy = block.copy()
            
            if bit == '0':
                wmin = min(block_copy[u1, v1], block_copy[u2, v2])
                block_copy[u3, v3] = wmin - P_dif
                if wmin == block_copy[u1, v1]:
                    block_copy[u1, v1] += P_dif
                if wmin == block_copy[u2, v2]:
                    block_copy[u2, v2] += P_dif
            else:
                wmax = max(block_copy[u1, v1], block_copy[u2, v2])
                block_copy[u3, v3] = wmax + P_dif
                if wmax == block_copy[u1, v1]:
                    block_copy[u1, v1] -= P_dif
                if wmax == block_copy[u2, v2]:
                    block_copy[u2, v2] -= P_dif
            
            bits_embedded += 1
            bit_index += 1
            embedded_blocks.append(block_copy)
        else:
            embedded_blocks.append(block.copy())
    
    return embedded_blocks, bits_embedded

def extract_bits_from_channel(dct_segments: List[np.ndarray]) -> str:
    """Извлечение битов из DCT-блоков одного канала"""
    extracted_bits = []
    
    for block in dct_segments:
        if block_suitability(block):
            a1 = block[u3, v3]
            b = block[u1, v1]
            c = block[u2, v2]
            
            if min(b, c) - a1 >= 0.001:
                extracted_bits.append('0')
            elif a1 - max(b, c) >= 0.001:
                extracted_bits.append('1')
    
    return ''.join(extracted_bits)

def encode(input_image_path: str, output_image_path: str, secret_message: str, 
           color_mode: EmbeddingType = 'RGB') -> Tuple[bool, str, int]:
    """
    Кодирование сообщения в изображение с помощью BMEU алгоритма
    Встраивает пока есть биты, не проверяя максимальную вместимость
    """
    # Читаем изображение
    img = cv2.imread(input_image_path)
    if img is None:
        raise ValueError("Изображение не найдено")
    
    # Получаем каналы для обработки
    channels = get_channels_from_mode(color_mode)
    
    # Обрабатываем каждый канал
    encoded_channels = []
    total_bits_embedded = 0
    remaining_bits = secret_message
    
    for channel_idx in channels:
        if len(remaining_bits) == 0:
            # Если все биты встроены, просто копируем канал
            if channel_idx == -1:
                encoded_channels.append(img.copy() if len(img.shape) == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            else:
                encoded_channels.append(img[:, :, channel_idx].copy())
            continue
            
        if channel_idx == -1:  # Режим градаций серого
            if len(img.shape) == 3:
                channel_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                channel_img = img.copy()
        else:  # Цветной канал
            channel_img = img[:, :, channel_idx].copy()
        
        # Разбиваем на блоки и применяем DCT
        segments = segdiv(channel_img)
        dct_segments = dct_blocks(segments)
        
        # Встраиваем биты ПРИГОДНЫХ блоков
        embedded_dct = []
        bits_embedded_this_channel = 0
        
        for dct_block in dct_segments:
            if block_suitability(dct_block) and len(remaining_bits) > 0:
                # Встраиваем бит в пригодный блок
                bit = remaining_bits[0]
                block_copy = dct_block.copy()
                P_dif = (P / 2) / 255.0
                
                if bit == '0':
                    wmin = min(block_copy[u1, v1], block_copy[u2, v2])
                    block_copy[u3, v3] = wmin - P_dif
                    if wmin == block_copy[u1, v1]:
                        block_copy[u1, v1] += P_dif
                    if wmin == block_copy[u2, v2]:
                        block_copy[u2, v2] += P_dif
                else:
                    wmax = max(block_copy[u1, v1], block_copy[u2, v2])
                    block_copy[u3, v3] = wmax + P_dif
                    if wmax == block_copy[u1, v1]:
                        block_copy[u1, v1] -= P_dif
                    if wmax == block_copy[u2, v2]:
                        block_copy[u2, v2] -= P_dif
                
                bits_embedded_this_channel += 1
                remaining_bits = remaining_bits[1:]
                embedded_dct.append(block_copy)
            else:
                # Блок не пригоден или биты закончились - копируем как есть
                embedded_dct.append(dct_block.copy())
        
        total_bits_embedded += bits_embedded_this_channel
        
        # Обратное преобразование
        idct_segments = idct_blocks(embedded_dct)
        encoded_channel = segpair(idct_segments, channel_img.shape)
        encoded_channels.append(encoded_channel)
    
    # Собираем итоговое изображение
    if color_mode == 'Y' or len(img.shape) == 2:
        # Градации серого
        encoded_img = encoded_channels[0]
    else:
        # Цветное изображение
        encoded_img = np.zeros_like(img)
        for i, channel_idx in enumerate(channels):
            encoded_img[:, :, channel_idx] = encoded_channels[i]
    
    # Сохраняем результат
    cv2.imwrite(output_image_path, encoded_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    # Возвращаем только встроенные биты
    actually_embedded = secret_message[:total_bits_embedded]
    return True, actually_embedded, total_bits_embedded

def decode(encoded_image_path: str, color_mode: EmbeddingType = 'RGB') -> str:
    """
    Декодирование сообщения из изображения
    Извлекает все биты из пригодных блоков
    """
    # Читаем изображение
    img = cv2.imread(encoded_image_path)
    if img is None:
        raise ValueError("Изображение не найдено")
    
    # Получаем каналы для обработки
    channels = get_channels_from_mode(color_mode)
    
    extracted_bits_list = []
    
    for channel_idx in channels:
        if channel_idx == -1:  # Режим градаций серого
            if len(img.shape) == 3:
                channel_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:
                channel_img = img.copy()
        else:  # Цветной канал
            channel_img = img[:, :, channel_idx].copy()
        
        # Разбиваем на блоки и применяем DCT
        segments = segdiv(channel_img)
        dct_segments = dct_blocks(segments)
        
        # Извлекаем биты из пригодных блоков
        extracted_bits = ""
        for dct_block in dct_segments:
            if block_suitability(dct_block):
                a1 = dct_block[u3, v3]
                b = dct_block[u1, v1]
                c = dct_block[u2, v2]
                
                if min(b, c) - a1 >= 0.001:
                    extracted_bits += '0'
                elif a1 - max(b, c) >= 0.001:
                    extracted_bits += '1'
        
        extracted_bits_list.append(extracted_bits)
    
    # Объединяем биты из всех каналов
    # Просто склеиваем последовательно
    return ''.join(extracted_bits_list)

#

if __name__ == "__main__":
    text = read_text_from_file("input_message.txt")
    bits = text_to_bits(text)
    save_text_to_file("bits_file.txt", bits)
    encode("vulture-md.png","output1.png",bits,"RGB")
    cv2.waitKey(0)