import cv2
import numpy as np
import pywt
from typing import Dict, List, Tuple, Literal, Union
import os
from translate import *

# Определение типов каналов для встраивания
EmbeddingType = Literal['R', 'G', 'B', 'RG', 'RB', 'GB', 'RGB', 'Y']

# Параметры алгоритма
alf3sa = 0.02
alf3 = 0.1
alf2 = 0.2
alf1 = 0.4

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
# Основные функции алгоритма Wavelet

def haar_2d_decomposition_with_C_S(image: np.ndarray, levels: int = 3) -> Tuple[np.ndarray, np.ndarray, List]:
    """
    Выполняет многоуровневое 2D вейвлет-разложение Хаара.
    """
    if len(image.shape) != 2:
        raise ValueError("Изображение должно быть монохромным (2D массив).")
    
    # Многоуровневое разложение
    coeffs = pywt.wavedec2(image, 'haar', level=levels)
    
    # Формируем C и S как в Matlab
    C, S = pywt.coeffs_to_array(coeffs)
    
    return C, S, coeffs

def find_top3_from_coeffs(coeffs: List) -> Tuple[float, float, float]:
    """
    Находит 3 максимальных значения (T1, T2, T3) среди коэффициентов разложения Хаара.
    """
    # Собираем все коэффициенты в один массив
    all_coeffs = []
    for i, level in enumerate(coeffs):
        if i == 0:
            all_coeffs.append(level)  # LL3 (sa3)
        else:
            all_coeffs.extend([level[0], level[1], level[2]])  # LH, HL, HH
    
    # Объединяем в плоский массив и берём модуль
    flat_coeffs = np.abs(np.concatenate([c.flatten() for c in all_coeffs]))
    
    # Находим топ-3 максимума
    top3 = np.partition(flat_coeffs, -3)[-3:][::-1]
    С1, С2, С3 = top3[0], top3[1], top3[2]
    
    # Вычисляем пороги
    log2_T1 = np.log2(С1)
    T1 = 2 ** (log2_T1 - 1)
    log2_T2 = np.log2(С2)
    T2 = 2 ** (log2_T2 - 1)
    log2_T3 = np.log2(С3)
    T3 = 2 ** (log2_T3 - 1)
    
    return T1, T2, T3

def list2dict_coeff(coeffs: List, T3: float, T2: float, T1: float) -> Tuple[Dict, Dict, Dict, Dict]:
    """
    Преобразует список коэффициентов в словари.
    """
    # Формируем словарь коэффициентов
    coeffs_dict = {
        'sa3': coeffs[0],     # LL3
        'sh3': coeffs[1][0],  # LH3
        'sv3': coeffs[1][1],  # HL3
        'sd3': coeffs[1][2],  # HH3
        'sh2': coeffs[2][0],  # LH2
        'sv2': coeffs[2][1],  # HL2
        'sd2': coeffs[2][2],  # HH2
        'sh1': coeffs[3][0],  # LH1
        'sv1': coeffs[3][1],  # HL1
        'sd1': coeffs[3][2],  # HH1
    }

    # Формируем словарь порогов
    thresholds = {
        'T3': T3,
        'T2': T2,
        'T1': T1
    }

    # Формируем словарь коэффициентов усиления
    alpha = {
        'alf3': alf3,
        'alf2': alf2,
        'alf1': alf1,
        'alf3sa': alf3sa  # Специальный коэффициент для sa3
    }

    # Размеры
    sizes = {
        'R3': coeffs[1][0].shape[0], 'RR3': coeffs[1][0].shape[1],
        'R2': coeffs[2][0].shape[0], 'RR2': coeffs[2][0].shape[1],
        'R1': coeffs[3][0].shape[0], 'RR1': coeffs[3][0].shape[1]
    }
    
    return coeffs_dict, thresholds, alpha, sizes

def process_wavelet_coeffs(coeffs_dict: Dict, thresholds: Dict, alpha: Dict, masCVZ: str) -> Dict:
    """
    Обрабатывает коэффициенты вейвлет-разложения с учетом разных alpha для sa3 и других коэффициентов.
    """
    masCVZ_list = [int(c) for c in masCVZ]
    message = [x if x != 0 else -1 for x in masCVZ_list]

    modified_coeffs = coeffs_dict.copy()
    p = 0  # Индекс для masCVZ
    
    for level in [3, 2, 1]:
        for coeff_type in ['sv', 'sh', 'sd', 'sa']:
            coeff_name = f"{coeff_type}{level}"
            if coeff_name not in modified_coeffs:
                continue
                
            current_coeff = modified_coeffs[coeff_name]
            threshold = thresholds[f'T{level}']
            
            # Выбираем alpha в зависимости от типа коэффициента
            if coeff_name == 'sa3':  # Особый случай для LL3
                alpha_val = alpha['alf3sa']
            else:
                alpha_val = alpha[f'alf{level}']
            
            # Векторизованная обработка
            mask = current_coeff > threshold
            if np.any(mask):
                num_modified = np.sum(mask)
                if p + num_modified > len(message):
                    # Если биты закончились, останавливаемся
                    break
                
                modification = alpha_val * current_coeff[mask] * message[p:p+num_modified]
                current_coeff[mask] += modification
                p += num_modified
    
    return modified_coeffs

def inverse_haar_transform(modified_coeffs: Dict, original_structure: List = None) -> np.ndarray:
    """
    Выполняет обратное 2D DWT Хаара.
    """
    # Автоматическое определение структуры
    if original_structure is None:
        coeffs_list = [
            modified_coeffs['sa3'],
            (modified_coeffs['sh3'], modified_coeffs['sv3'], modified_coeffs['sd3']),
            (modified_coeffs['sh2'], modified_coeffs['sv2'], modified_coeffs['sd2']),
            (modified_coeffs['sh1'], modified_coeffs['sv1'], modified_coeffs['sd1'])
        ]
    else:
        coeffs_list = [modified_coeffs.get('sa3', original_structure[0])]
        for i in range(1, len(original_structure)):
            coeffs_list.append((
                modified_coeffs.get(f'sh{4-i}', original_structure[i][0]),
                modified_coeffs.get(f'sv{4-i}', original_structure[i][1]),
                modified_coeffs.get(f'sd{4-i}', original_structure[i][2])
            ))
    
    # Обратное преобразование
    reconstructed = pywt.waverec2(coeffs_list, 'haar')
    
    # Нормализация
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
    
    return reconstructed

def extract_watermark_all_fast(original_coeffs: Dict, modified_coeffs: Dict, 
                              thresholds: Dict, alpha: Dict) -> np.ndarray:
    """
    Извлекает ЦВЗ из всех модифицированных коэффициентов.
    """
    coeff_pairs = [
        ('sa3', 'alf3sa', 'T3'),
        ('sh3', 'alf3', 'T3'),
        ('sv3', 'alf3', 'T3'),
        ('sd3', 'alf3', 'T3'),
        ('sh2', 'alf2', 'T2'),
        ('sv2', 'alf2', 'T2'),
        ('sd2', 'alf2', 'T2'),
        ('sh1', 'alf1', 'T1'),
        ('sv1', 'alf1', 'T1'),
        ('sd1', 'alf1', 'T1')
    ]
    
    watermark = []
    for coeff, alpha_key, threshold_key in coeff_pairs:
        orig = original_coeffs[coeff]
        mod = modified_coeffs[coeff]
        mask = (orig > thresholds[threshold_key]) & (orig != 0)
        wm_bits = (mod[mask] - orig[mask]) / (alpha[alpha_key] * orig[mask])
        watermark.append(wm_bits.flatten())
    
    return np.concatenate(watermark)

def binary_threshold(data: np.ndarray) -> np.ndarray:
    """
    Преобразует входные данные в бинарные значения:
    - Если элемент < 0 → 0
    - Если элемент >= 0 → 1
    """
    return np.where(data < 0, 0, 1).astype(np.uint8)

# --------------------------------------------------------------------------
# Основные функции кодирования/декодирования

def encode(input_image_path: str, output_image_path: str, 
           secret_message: str, color_mode: EmbeddingType = 'RGB') -> Tuple[bool, str, int]:
    """
    Кодирование сообщения в изображение с помощью Wavelet алгоритма.
    
    Args:
        input_image_path: путь к исходному изображению
        output_image_path: путь для сохранения закодированного изображения
        secret_message: битовая строка для встраивания
        color_mode: режим цветности
        
    Returns:
        Tuple[bool, str, int]: (успешность, встроенное сообщение, количество встроенных бит)
    """
    # Загрузка изображения
    img = cv2.imread(input_image_path)
    if img is None:
        raise ValueError(f"Не удалось загрузить изображение: {input_image_path}")
    
    # Сохраняем оригинальные размеры
    original_height, original_width = img.shape[:2]
    
    # Получаем каналы для обработки
    channels_list = get_channels_from_mode(color_mode)
    
    if color_mode == 'Y':
        # Режим градаций серого
        if len(img.shape) == 3:
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray_img = img.copy()
        
        # Обработка одного канала
        # Выполняем вейвлет-разложение
        _, _, coeffs = haar_2d_decomposition_with_C_S(gray_img, levels=3)
        T1, T2, T3 = find_top3_from_coeffs(coeffs)
        
        # Получаем словари
        coeffs_dict, thresholds, alpha, _ = list2dict_coeff(coeffs, T3, T2, T1)
        
        # Встраиваем сообщение
        modified_coeffs = process_wavelet_coeffs(coeffs_dict, thresholds, alpha, secret_message)
        
        # Обратное преобразование
        encoded_img = inverse_haar_transform(modified_coeffs, coeffs)
        
        # Обрезаем до исходного размера
        encoded_img = encoded_img[:original_height, :original_width]
        
    else:
        # Цветные режимы
        # Создаем копию исходного изображения
        encoded_img = img.copy()
        
        # Делим сообщение между каналами
        num_channels = len(channels_list)
        bits_per_channel = len(secret_message) // num_channels
        
        for i, channel_idx in enumerate(channels_list):
            # Берем конкретный канал
            channel = img[:, :, channel_idx].copy()
            
            # Определяем часть сообщения для этого канала
            if i == num_channels - 1:
                # Последний канал берет все оставшиеся биты
                channel_bits = secret_message[i * bits_per_channel:]
            else:
                channel_bits = secret_message[i * bits_per_channel:(i + 1) * bits_per_channel]
            
            if len(channel_bits) == 0:
                continue
            
            # Вейвлет-разложение для канала
            _, _, coeffs = haar_2d_decomposition_with_C_S(channel, levels=3)
            T1, T2, T3 = find_top3_from_coeffs(coeffs)
            
            # Получаем словари
            coeffs_dict, thresholds, alpha, _ = list2dict_coeff(coeffs, T3, T2, T1)
            
            # Встраиваем часть сообщения
            modified_coeffs = process_wavelet_coeffs(coeffs_dict, thresholds, alpha, channel_bits)
            
            # Обратное преобразование
            encoded_channel = inverse_haar_transform(modified_coeffs, coeffs)
            
            # Обрезаем до исходного размера
            encoded_channel = encoded_channel[:original_height, :original_width]
            
            # Обновляем канал в итоговом изображении
            encoded_img[:, :, channel_idx] = encoded_channel
    
    # Сохраняем результат
    cv2.imwrite(output_image_path, encoded_img)
    
    # Возвращаем полное сообщение
    return True, secret_message, len(secret_message)

def decode(encoded_image_path: str, original_image_path: str, 
           color_mode: EmbeddingType = 'RGB') -> str:
    """
    Декодирование сообщения из изображения.
    
    Args:
        encoded_image_path: путь к закодированному изображению
        original_image_path: путь к оригинальному изображению
        color_mode: режим цветности
        
    Returns:
        str: извлеченная битовая строка
    """
    # Загружаем изображения
    encoded_img = cv2.imread(encoded_image_path)
    original_img = cv2.imread(original_image_path)
    
    if encoded_img is None:
        raise ValueError(f"Не удалось загрузить закодированное изображение: {encoded_image_path}")
    if original_img is None:
        raise ValueError(f"Не удалось загрузить оригинальное изображение: {original_image_path}")
    
    # Получаем каналы для обработки
    channels_list = get_channels_from_mode(color_mode)
    
    extracted_bits_list = []
    
    if color_mode == 'Y':
        # Режим градаций серого
        if len(encoded_img.shape) == 3:
            encoded_gray = cv2.cvtColor(encoded_img, cv2.COLOR_BGR2GRAY)
            original_gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
        else:
            encoded_gray = encoded_img.copy()
            original_gray = original_img.copy()
        
        # Вейвлет-разложение для оригинального изображения
        _, _, original_coeffs = haar_2d_decomposition_with_C_S(original_gray, levels=3)
        T1, T2, T3 = find_top3_from_coeffs(original_coeffs)
        
        # Получаем словари для оригинала
        original_coeffs_dict, thresholds, alpha, _ = list2dict_coeff(original_coeffs, T3, T2, T1)
        
        # Вейвлет-разложение для закодированного изображения
        _, _, encoded_coeffs = haar_2d_decomposition_with_C_S(encoded_gray, levels=3)
        
        # Получаем словари для закодированного
        encoded_coeffs_dict, _, _, _ = list2dict_coeff(encoded_coeffs, T3, T2, T1)
        
        # Извлекаем ЦВЗ
        extracted_watermark = extract_watermark_all_fast(
            original_coeffs_dict, encoded_coeffs_dict, thresholds, alpha
        )
        
        # Бинаризация
        bin_message = binary_threshold(extracted_watermark)
        extracted_bits = ''.join(str(bit) for bit in bin_message)
        extracted_bits_list.append(extracted_bits)
        
    else:
        # Цветные режимы
        for channel_idx in channels_list:
            # Берем каналы из обоих изображений
            encoded_channel = encoded_img[:, :, channel_idx].copy()
            original_channel = original_img[:, :, channel_idx].copy()
            
            # Вейвлет-разложение для оригинального канала
            _, _, original_coeffs = haar_2d_decomposition_with_C_S(original_channel, levels=3)
            T1, T2, T3 = find_top3_from_coeffs(original_coeffs)
            
            # Получаем словари для оригинала
            original_coeffs_dict, thresholds, alpha, _ = list2dict_coeff(original_coeffs, T3, T2, T1)
            
            # Вейвлет-разложение для закодированного канала
            _, _, encoded_coeffs = haar_2d_decomposition_with_C_S(encoded_channel, levels=3)
            
            # Получаем словари для закодированного
            encoded_coeffs_dict, _, _, _ = list2dict_coeff(encoded_coeffs, T3, T2, T1)
            
            # Извлекаем ЦВЗ
            extracted_watermark = extract_watermark_all_fast(
                original_coeffs_dict, encoded_coeffs_dict, thresholds, alpha
            )
            
            # Бинаризация
            bin_message = binary_threshold(extracted_watermark)
            extracted_bits = ''.join(str(bit) for bit in bin_message)
            extracted_bits_list.append(extracted_bits)
    
    # Объединяем биты из всех каналов
    return ''.join(extracted_bits_list)

if __name__ == "__main__":
    text = read_text_from_file("input_message.txt")
    bits = text_to_bits(text)
    save_text_to_file("bits_file.txt", bits)
    encode("vulture-md.png","output.png",bits,"RGB")
    cv2.waitKey(0)