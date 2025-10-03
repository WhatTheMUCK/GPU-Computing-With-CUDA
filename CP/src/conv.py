#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os
import sys
import struct
from PIL import Image
import ctypes
import argparse

# Палитра цветов
pal = [
    (0, 0, 0), (128, 128, 128), (192, 192, 192), (255, 255, 255),
    (255, 0, 255), (128, 0, 128), (255, 0, 0), (128, 0, 0),
    (205, 92, 92), (240, 128, 128), (250, 128, 114), (233, 150, 122),
    (205, 92, 92), (240, 128, 128), (250, 128, 114), (233, 150, 122),
    (173, 255, 47), (127, 255, 0), (124, 252, 0), (0, 255, 0),
    (50, 205, 50), (152, 251, 152), (144, 238, 144), (0, 250, 154),
    (0, 255, 127), (60, 179, 113), (46, 139, 87), (34, 139, 34),
    (0, 128, 0), (0, 100, 0), (154, 205, 50), (107, 142, 35),
    (128, 128, 0), (85, 107, 47), (102, 205, 170), (143, 188, 143),
    (32, 178, 170), (0, 139, 139), (0, 128, 128)
]


# Преобразование с альфа-каналом
def to_img_alfa(src, dst):
    with open(src, 'rb') as fin:
        (w, h) = struct.unpack('ii', fin.read(8))  # Читаем ширину и высоту
        buff = ctypes.create_string_buffer(4 * w * h)
        fin.readinto(buff)

    img = Image.new('RGB', (w, h))
    pix = img.load()
    offset = 0
    sp = len(pal)

    for j in range(h):
        for i in range(w):
            (_, _, _, a) = struct.unpack_from('BBBB', buff, offset)
            pix[i, j] = pal[a % sp]
            offset += 4

    img.save(dst)
    print(f"[+] Альфа-изображение сохранено: {dst}")


# Преобразование обычного изображения
def to_img(src, dst):
    with open(src, 'rb') as fin:
        (w, h) = struct.unpack('ii', fin.read(8))  # Читаем ширину и высоту
        buff = ctypes.create_string_buffer(4 * w * h)
        fin.readinto(buff)

    img = Image.new('RGB', (w, h))
    pix = img.load()
    offset = 0

    for j in range(h):
        for i in range(w):
            (r, g, b, _) = struct.unpack_from('BBBB', buff, offset)
            pix[i, j] = (r, g, b)
            offset += 4

    img.save(dst)
    print(f"[+] Обычное изображение сохранено: {dst}")


# Пакетная обработка всех файлов
def batch_convert(input_folder, output_folder, alfa=False):
    if not os.path.exists(input_folder):
        print(f"[!] Ошибка: Входная директория {input_folder} не найдена!")
        sys.exit(1)

    os.makedirs(output_folder, exist_ok=True)

    data_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.data')])

    if not data_files:
        print(f"[!] Ошибка: В директории {input_folder} нет .data файлов!")
        return

    for file in data_files:
        src = os.path.join(input_folder, file)
        dst = os.path.join(output_folder, f"{os.path.splitext(file)[0]}.png")

        try:
            if alfa:
                to_img_alfa(src, dst)
            else:
                to_img(src, dst)
        except Exception as e:
            print(f"[!] Ошибка при обработке {file}: {e}")


# Главная функция
def main():
    parser = argparse.ArgumentParser(description="Batch converter for .data to .png images")
    parser.add_argument('input_folder', type=str, help='Путь к папке с .data файлами')
    parser.add_argument('output_folder', type=str, help='Путь к папке для сохранения .png файлов')
    parser.add_argument('-a', '--alfa', action='store_true', help='Использовать альфа-канал')

    args = parser.parse_args()

    batch_convert(args.input_folder, args.output_folder, alfa=args.alfa)


if __name__ == '__main__':
    main()
