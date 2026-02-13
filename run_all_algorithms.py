#!/usr/bin/env python3
"""
Запуск всех алгоритмов стеганографии на изображениях из папки images.
Только режим RGB. Сохраняются только закодированные изображения.
"""

import os
import sys
from pathlib import Path
import importlib.util
import traceback
from typing import List, Dict, Any

# Пути к алгоритмам
ALGORITHMS_DIR = Path("algorithms")
IMAGES_DIR = Path("images")
OUTPUT_BASE_DIR = Path("output")

# Названия алгоритмов и их модулей
ALGORITHMS = {
    "LSB": "LSB_core",      # LSB алгоритм
    "BMEU": "BMEU_core",    # BMEU алгоритм
    "DDQM": "DDQM_core",  # StegMask алгоритм
    "KIM": "KIM_core",     # Wavelet алгоритм
}

# Тестовое сообщение
TEST_MESSAGE = "Секретное сообщение для тестирования стеганографии!"

# Только режим RGB
COLOR_MODE = 'RGB'

def load_algorithm_module(algorithm_name: str, module_name: str):
    """Динамически загружает модуль алгоритма"""
    module_path = ALGORITHMS_DIR / f"{module_name}.py"
    
    if not module_path.exists():
        print(f"⚠  Алгоритм {algorithm_name}: файл {module_path} не найден")
        return None
    
    try:
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        
        # Проверяем наличие необходимых функций
        if not hasattr(module, 'encode'):
            print(f"⚠  Алгоритм {algorithm_name}: функция encode не найдена")
            return None
        
        print(f"✓  Алгоритм {algorithm_name} загружен успешно")
        return module
    except Exception as e:
        print(f"⚠  Ошибка загрузки алгоритма {algorithm_name}: {e}")
        return None

def get_image_files() -> List[Path]:
    """Возвращает список всех изображений в папке images"""
    if not IMAGES_DIR.exists():
        print(f"❌ Папка {IMAGES_DIR} не найдена!")
        return []
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    images = []
    
    for ext in image_extensions:
        images.extend(list(IMAGES_DIR.glob(f'*{ext}')))
        images.extend(list(IMAGES_DIR.glob(f'*{ext.upper()}')))
    
    return sorted(images)

def prepare_output_dirs(algorithm_name: str) -> Path:
    """Создает папку для выходных файлов конкретного алгоритма"""
    output_dir = OUTPUT_BASE_DIR / algorithm_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir

def run_algorithm(algorithm_name: str, module, images: List[Path], output_dir: Path) -> Dict[str, Any]:
    """Запускает алгоритм на всех изображениях"""
    results = {"total_images": len(images), "processed": 0, "errors": 0, "bits_embedded": 0}
    
    for image_path in images:
        try:
            # Конвертируем сообщение в биты (если функция есть)
            if hasattr(module, 'text_to_bits'):
                secret_bits = module.text_to_bits(TEST_MESSAGE)
            else:
                # Если нет text_to_bits, используем сообщение как есть (предполагаем что оно уже в битах)
                secret_bits = TEST_MESSAGE
            
            # Формируем имя выходного файла
            output_filename = f"{image_path.stem}_RGB_encoded{image_path.suffix}"
            output_path = output_dir / output_filename
            
            print(f"  Обработка: {image_path.name} -> {output_filename}")
            
            # Запускаем кодирование
            try:
                if algorithm_name == "WAVELET":
                    # Wavelet алгоритм
                    success, embedded_bits, bits_count = module.encode(
                        str(image_path),
                        str(output_path),
                        secret_bits,
                        color_mode=COLOR_MODE
                    )
                else:
                    # Остальные алгоритмы
                    success, embedded_bits, bits_count = module.encode(
                        str(image_path),
                        str(output_path),
                        secret_bits,
                        color_mode=COLOR_MODE
                    )
                
                if success:
                    results["processed"] += 1
                    results["bits_embedded"] += bits_count
                    print(f"    ✓ Встроено: {bits_count} бит")
                else:
                    results["errors"] += 1
                    print(f"    ✗ Ошибка кодирования")
                    
            except TypeError:
                # Если функция encode не принимает color_mode, пробуем без него
                try:
                    success, embedded_bits, bits_count = module.encode(
                        str(image_path),
                        str(output_path),
                        secret_bits
                    )
                    
                    if success:
                        results["processed"] += 1
                        results["bits_embedded"] += bits_count
                        print(f"    ✓ Встроено: {bits_count} бит")
                    else:
                        results["errors"] += 1
                        print(f"    ✗ Ошибка кодирования")
                        
                except Exception as e:
                    results["errors"] += 1
                    print(f"    ✗ Ошибка: {str(e)[:100]}")
                
        except Exception as e:
            results["errors"] += 1
            print(f"    ✗ Ошибка: {str(e)[:100]}")
    
    return results

def run_single_algorithm(algorithm_name: str, module_name: str, images: List[Path]):
    """Запускает один алгоритм на всех изображениях"""
    print(f"\n{'='*60}")
    print(f"Запуск алгоритма: {algorithm_name}")
    print(f"{'='*60}")
    
    # Загружаем модуль
    module = load_algorithm_module(algorithm_name, module_name)
    if module is None:
        print(f"❌ Не удалось загрузить алгоритм {algorithm_name}")
        return None
    
    # Создаем папку для результатов
    output_dir = prepare_output_dirs(algorithm_name)
    print(f"Выходная папка: {output_dir}")
    print(f"Цветовой режим: {COLOR_MODE}")
    print(f"Тестовое сообщение: {TEST_MESSAGE[:50]}...")
    
    # Запускаем алгоритм
    try:
        results = run_algorithm(algorithm_name, module, images, output_dir)
        
        # Выводим статистику
        print(f"\nСтатистика для {algorithm_name}:")
        print(f"  Всего изображений: {results['total_images']}")
        print(f"  Успешно обработано: {results['processed']}")
        print(f"  Ошибок: {results['errors']}")
        print(f"  Всего встроено бит: {results['bits_embedded']}")
        
        if results['processed'] > 0:
            avg_bits = results['bits_embedded'] / results['processed']
            print(f"  Среднее бит на изображение: {avg_bits:.0f}")
        
        return results
        
    except Exception as e:
        print(f"❌ Ошибка выполнения алгоритма {algorithm_name}: {e}")
        traceback.print_exc()
        return None

def main():
    """Основная функция"""
    print("="*60)
    print("ЗАПУСК АЛГОРИТМОВ СТЕГАНОГРАФИИ (RGB режим)")
    print("="*60)
    
    # Получаем список изображений
    images = get_image_files()
    if not images:
        print("❌ Изображения не найдены в папке images/")
        return
    
    print(f"Найдено изображений: {len(images)}")
    for img in images:
        print(f"  - {img.name}")
    
    # Создаем основную папку output если её нет
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    
    # Результаты всех алгоритмов
    all_results = {}
    
    # Запускаем каждый алгоритм
    for algo_name, module_name in ALGORITHMS.items():
        results = run_single_algorithm(algo_name, module_name, images)
        if results:
            all_results[algo_name] = results
    
    # Выводим итоговую статистику
    print(f"\n{'='*60}")
    print("ИТОГОВАЯ СТАТИСТИКА")
    print("="*60)
    
    print(f"\n{'Алгоритм':<12} {'Изображений':<12} {'Обработано':<12} {'Ошибок':<10} {'Бит всего':<12}")
    print("-" * 58)
    
    for algo_name, results in all_results.items():
        print(f"{algo_name:<12} {results['total_images']:<12} {results['processed']:<12} "
              f"{results['errors']:<10} {results['bits_embedded']:<12}")
    
    # Сохраняем сводный отчет
    summary_path = OUTPUT_BASE_DIR / "summary_report.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("Сводный отчет по всем алгоритмам стеганографии (RGB режим)\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Тестовое сообщение: {TEST_MESSAGE}\n")
        f.write(f"Длина сообщения в символах: {len(TEST_MESSAGE)}\n")
        f.write(f"Длина сообщения в битах: {len(TEST_MESSAGE) * 8}\n")
        f.write(f"Цветовой режим: {COLOR_MODE}\n")
        f.write(f"Всего изображений: {len(images)}\n\n")
        
        f.write("Изображения:\n")
        for img in images:
            f.write(f"  - {img.name}\n")
        f.write("\n")
        
        f.write("Результаты по алгоритмам:\n")
        f.write("-"*40 + "\n")
        
        for algo_name, results in all_results.items():
            success_rate = (results['processed'] / results['total_images'] * 100) if results['total_images'] > 0 else 0
            
            f.write(f"\n{algo_name}:\n")
            f.write(f"  Обработано: {results['processed']}/{results['total_images']} ({success_rate:.1f}%)\n")
            f.write(f"  Ошибок: {results['errors']}\n")
            f.write(f"  Всего встроено бит: {results['bits_embedded']}\n")
            if results['processed'] > 0:
                avg_bits = results['bits_embedded'] / results['processed']
                f.write(f"  Среднее бит на изображение: {avg_bits:.0f}\n")
        
        f.write(f"\n\nСтруктура каталогов:\n")
        f.write(f"  images/ - исходные изображения\n")
        for algo_name in ALGORITHMS.keys():
            f.write(f"  output/{algo_name}/ - результаты {algo_name}\n")
            f.write(f"    [имя]_RGB_encoded.ext - закодированные изображения\n")
    
    print(f"\n✓ Сводный отчет сохранен в: {summary_path}")
    print("\nСтруктура результатов:")
    print(f"  images/ - исходные изображения")
    for algo_name in ALGORITHMS.keys():
        print(f"  output/{algo_name}/")
        print(f"    [имя]_RGB_encoded.ext - закодированные изображения")

if __name__ == "__main__":
    main()