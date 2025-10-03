#!/bin/bash
# Usage: bash converter.sh [path-to-data-files] [path-to-save-images] [duration]

# Проверка аргументов
if [ "$#" -lt 2 ]; then
    echo "Usage: bash converter.sh [path-to-data-files] [path-to-save-images] [duration (optional, default=75)]"
    exit 1
fi

# Переменные
DATA_DIR="$1"
IMAGE_DIR="$2"
DURATION="${3:-75}"  # Если третий аргумент не передан, устанавливаем значение по умолчанию 75

# Очистка целевой директории (если существует)
if [ -d "$IMAGE_DIR" ]; then
    echo "[*] Очистка директории $IMAGE_DIR"
    rm -rf "$IMAGE_DIR"
else
    echo "[*] Создание директории $IMAGE_DIR"
    mkdir -p "$IMAGE_DIR"
fi

# Проверка существования входной директории
if [ ! -d "$DATA_DIR" ]; then
    echo "[!] Ошибка: Входная директория '$DATA_DIR' не найдена!"
    exit 1
fi

# Запуск конвертации data -> images
echo "[*] Запуск конвертации .data файлов в изображения..."
python conv.py "$DATA_DIR" "$IMAGE_DIR"

# Проверка успешности конвертации
if [ $? -ne 0 ]; then
    echo "[!] Ошибка при конвертации .data файлов в изображения!"
    exit 1
fi

# Создание GIF из изображений
echo "[*] Создание GIF анимации из изображений..."
python conv_images_to_gif.py "$IMAGE_DIR" animation.gif "$DURATION"

# Проверка успешности создания GIF
if [ $? -ne 0 ]; then
    echo "[!] Ошибка при создании GIF анимации!"
    exit 1
fi

echo "[+] Все операции успешно выполнены! GIF сохранён как animation.gif"
