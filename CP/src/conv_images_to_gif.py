#!/usr/bin/python3
# -*- coding: utf-8 -*-

import os
import glob
import argparse
from PIL import Image


def create_gif(image_folder: str, output_gif: str, duration: int):
    """
    Создаёт GIF из изображений в указанной папке.

    :param image_folder: Путь к папке с изображениями.
    :param output_gif: Имя выходного GIF-файла.
    :param duration: Длительность кадра в миллисекундах.
    """
    # Проверяем существование папки
    if not os.path.exists(image_folder):
        raise FileNotFoundError(f"[!] Папка '{image_folder}' не найдена!")

    # Сортируем изображения по имени файла
    images = sorted(
        glob.glob(os.path.join(image_folder, '*.png')),
        key=lambda x: int(os.path.splitext(os.path.basename(x))[0])
    )

    # Проверяем, есть ли изображения
    if not images:
        raise FileNotFoundError(f"[!] В папке '{image_folder}' нет изображений с расширением .png!")

    # Загружаем изображения
    frames = [Image.open(img) for img in images]

    # Создаем GIF
    frames[0].save(
        output_gif,
        format='GIF',
        save_all=True,
        append_images=frames[1:],
        duration=duration,  # Длительность кадра (в миллисекундах)
        loop=0  # Бесконечный цикл
    )

    print(f"[+] GIF успешно создан: {output_gif}")


def main():
    parser = argparse.ArgumentParser(
        description="Создание анимации GIF из набора изображений PNG."
    )
    parser.add_argument('image_folder', type=str, help='Путь к папке с изображениями')
    parser.add_argument('output_gif', type=str, help='Имя выходного GIF-файла')
    parser.add_argument('duration', type=int, help='Длительность кадра в миллисекундах')

    args = parser.parse_args()

    create_gif(args.image_folder, args.output_gif, args.duration)


if __name__ == '__main__':
    main()
