import os
import sys
from PIL import Image
import struct
import ctypes


def image_to_data(image_path: str, output_path: str):
    """Конвертирует изображение в бинарный формат данных и сохраняет в файл."""
    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"Ошибка: Файл изображения '{image_path}' не найден.")
        return
    except Exception as e:
        print(f"Ошибка при открытии изображения: {e}")
        return

    (w, h) = img.size[0:2]
    pix = img.load()
    buff = ctypes.create_string_buffer(4 * w * h)
    offset = 0
    
    for j in range(h):
        for i in range(w):
            r = bytes((pix[i, j][0],))
            g = bytes((pix[i, j][1],))
            b = bytes((pix[i, j][2],))
            a = bytes((255,))  # Прозрачность устанавливается в 255
            struct.pack_into('cccc', buff, offset, r, g, b, a)
            offset += 4
    
    try:
        with open(output_path, 'wb') as out:
            out.write(struct.pack('ii', w, h))
            out.write(buff.raw)
        print(f"Файл успешно сохранен: {output_path}")
    except Exception as e:
        print(f"Ошибка при сохранении файла: {e}")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Использование: python conv_images_to_data.py [путь к изображению] [путь к сохранению данных]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    output_path = sys.argv[2]
    
    if not os.path.exists(image_path):
        print(f"Ошибка: Указанный путь к изображению '{image_path}' не существует.")
        sys.exit(1)
    
    image_to_data(image_path, output_path)
