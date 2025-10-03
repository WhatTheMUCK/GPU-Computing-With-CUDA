# Классификация пикселей изображения методом расстояния Махаланобиса на GPU

Реализация алгоритма классификации пикселей с использованием CUDA. Программа читает изображение и обучающие выборки для каждого класса, вычисляет статистические параметры (среднее и обратную ковариационную матрицу) и классифицирует каждый пиксель по минимальному расстоянию Махаланобиса. Результат сохраняется в том же формате, с номером класса в альфа-канале.

## Входные данные
- Путь к входному файлу (бинарный формат: ширина, высота, пиксели `uchar4`).
- Путь к выходному файлу.
- Количество классов `nc` (≤ 32).
- Для каждого класса: число пикселей в обучающей выборке и их координаты `(x, y)`.

## Выходные данные
- Бинарный файл с теми же размерами, где альфа-канал каждого пикселя содержит номер класса (0–31), к которому он отнесён.

## Особенности реализации
- Использование **константной памяти GPU** для хранения средних векторов и обратных ковариационных матриц — обеспечивает высокую скорость доступа при классификации.
- Расчёт расстояния Махаланобиса на GPU: учитывает не только цветовое смещение, но и корреляцию между каналами (RGB).
- Обработка изображения выполняется **по одному пикселю на поток** с grid-stride loop для поддержки произвольных размеров.
- На CPU реализованы вспомогательные функции: вычисление определителя, матрицы алгебраических дополнений и обратной матрицы 3×3.
- Все CUDA-вызовы обёрнуты в макрос `CSC` для автоматической проверки ошибок.

## Производительность
Для изображения 3200×3200:
- CPU: ~3155 мс  
- GPU (<<<256, 256>>>): ~12.2 мс  
Ускорение — более чем в **250 раз**.

## Пример запуска
```bash
./lab3 in.data out.data < input.txt
```

где `input.txt` содержит:
```
2
4 1 2 1 0 2 2 2 1
4 0 0 0 1 1 1 2 0
```

## Решение

```cpp
#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <cmath>
#include <vector>

using namespace std;

#define CSC(call)                                       \
do {                                                    \
    cudaError_t res = call;                             \
    if (res != cudaSuccess) {                           \
        fprintf(stderr, "ERROR in %s:%d. Message: %s\n",\
                __FILE__, __LINE__, cudaGetErrorString(res)); \
        exit(0);                                        \
    }                                                   \
} while(0)

const int maxClasses = 32; // Ограничение на количество классов
__constant__ double3 classAvgs[maxClasses]; // Средний вектор для каждого класса
__constant__ double classCovInv[maxClasses][3][3]; // Обратная ковариационная матрица для каждого класса

struct Point {
    int x, y;
};

// Функция для вычисления определителя матрицы
double determinant(const vector<vector<double>>& matrix) {
    int n = matrix.size();
    if (n == 1) {
        return matrix[0][0];
    }
    if (n == 2) {
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
    }

    double det = 0;
    for (int j = 0; j < n; ++j) {
        vector<vector<double>> subMatrix(n - 1, vector<double>(n - 1));
        for (int row = 1; row < n; ++row) {
            int colIdx = 0;
            for (int col = 0; col < n; ++col) {
                if (col == j) continue;
                subMatrix[row - 1][colIdx++] = matrix[row][col];
            }
        }
        // Использование тернарного оператора для определения знака
        det += ((j % 2 == 0) ? 1 : -1) * matrix[0][j] * determinant(subMatrix);
    }
    return det;
}

// Функция для вычисления матрицы алгебраических дополнений
vector<vector<double>> cofactorMatrix(const vector<vector<double>>& matrix) {
    int n = matrix.size();
    vector<vector<double>> cofactor(n, vector<double>(n));

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            vector<vector<double>> subMatrix(n - 1, vector<double>(n - 1));
            int subRow = 0;
            for (int row = 0; row < n; ++row) {
                if (row == i) continue;
                int subCol = 0;
                for (int col = 0; col < n; ++col) {
                    if (col == j) continue;
                    subMatrix[subRow][subCol++] = matrix[row][col];
                }
                ++subRow;
            }
            // Использование тернарного оператора для определения знака
            cofactor[i][j] = ((i + j) % 2 == 0 ? 1 : -1) * determinant(subMatrix);
        }
    }
    return cofactor;
}

// Функция для вычисления обратной матрицы
void calculateInverse(const vector<vector<double>>& matrix, vector<vector<double>>& inverseMatrix) {
    double det = determinant(matrix);
    if (det == 0) {
        cerr << "Матрица необратима" << endl;
        return;
    }

    vector<vector<double>> cofactor = cofactorMatrix(matrix);

    int n = matrix.size();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            inverseMatrix[i][j] = cofactor[j][i] / det;
        }
    }
}

// Функция для считывания данных и расчёта среднего значения и ковариационной матрицы для каждого класса
void calculateAvgAndCovMatrix(
    uchar4* data, int width, int height, int numClasses, 
    vector<vector<Point>>& classPixels, double3* avgs, double covInv[maxClasses][3][3]
) {

    // Вычисление среднего значения для каждого класса
    for (int classIdx = 0; classIdx < numClasses; ++classIdx) {
        int sumX = 0, sumY = 0, sumZ = 0;
        for (const Point& point : classPixels[classIdx]) {
            uchar4 pixel = data[point.y * width + point.x];
            sumX += pixel.x;
            sumY += pixel.y;
            sumZ += pixel.z;
        }
        int numPoints = classPixels[classIdx].size();
        avgs[classIdx] = make_double3(sumX / (double)numPoints, sumY / (double)numPoints, sumZ / (double)numPoints);

        // Заполнение ковариационной матрицы для данного класса
        vector<vector<double>> covMatrix(3, vector<double>(3));
        for (const Point& point : classPixels[classIdx]) {
            uchar4 pixel = data[point.y * width + point.x];
            double pixelMinusAvg[3] = {
                pixel.x - avgs[classIdx].x,
                pixel.y - avgs[classIdx].y,
                pixel.z - avgs[classIdx].z
            };

            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    covMatrix[i][j] += pixelMinusAvg[i] * pixelMinusAvg[j];
                }
            }
        }

        // Нормализуем ковариационную матрицу
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                covMatrix[i][j] /= (numPoints - 1);
            }
        }

        // Вычисляем обратную матрицу
        vector<vector<double>> inverseCovMatrix(3, vector<double>(3));
        calculateInverse(covMatrix, inverseCovMatrix);

        // Записываем результат в covInv
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                covInv[classIdx][i][j] = inverseCovMatrix[i][j];
            }
        }
    }
}

__global__ void kernel(uchar4 *devPicture, int numClasses, int width, int height) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int offset = blockDim.x * gridDim.x;

    // Цикл для обработки каждого пикселя изображения
    while (idx < width * height) {
        double maxDistance = -1e9; // Текущий максимум расстояния (для классификации)
        int maxClassId = -1;       // Идентификатор класса с минимальным расстоянием (наибольшая близость)

        uchar4 pixelValue = devPicture[idx]; // Значение текущего пикселя

        // Проходим по каждому классу и вычисляем расстояние Махаланобиса
        for (int classIdx = 0; classIdx < numClasses; ++classIdx) {
            // Вычисляем разность между значениями пикселя и средним для данного класса
            double pixelMinusAvg[3] = {
                pixelValue.x - classAvgs[classIdx].x,
                pixelValue.y - classAvgs[classIdx].y,
                pixelValue.z - classAvgs[classIdx].z
            };

            // Умножаем разность на обратную ковариационную матрицу (covInv)
            double pixelMinusAvgCov[3] = {0, 0, 0};
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    pixelMinusAvgCov[i] += pixelMinusAvg[j] * classCovInv[classIdx][i][j];
                }
            }

            // Завершаем вычисление расстояния Махаланобиса
            double distance = 0;
            for (int i = 0; i < 3; ++i) {
                distance += pixelMinusAvgCov[i] * pixelMinusAvg[i];
            }
            distance *= -1; // Мы минимизируем расстояние, поэтому берем его отрицательное значение

            // Если текущее расстояние меньше, чем предыдущий максимум, обновляем максимальное значение
            if (maxDistance < distance) {
                maxDistance = distance;
                maxClassId = classIdx; // Сохраняем идентификатор класса с минимальным расстоянием
            }
        }

        // Записываем результат (идентификатор класса) в альфа-канал пикселя
        devPicture[idx].w = maxClassId;
        idx += offset;
    }
}

int main() {
    string input, output;
    cin >> input >> output;
    int width, height;
    
    // Чтение изображения
    FILE *fp = fopen(input.c_str(), "rb");
    fread(&width, sizeof(int), 1, fp);
    fread(&height, sizeof(int), 1, fp);
    uchar4 *data = (uchar4 *)malloc(sizeof(uchar4) * width * height);
    fread(data, sizeof(uchar4), width * height, fp);
    fclose(fp);

    int numClasses; // Количество классов
    cin >> numClasses;

    // Вектор для хранения выборок каждого класса
    vector<vector<Point>> classPixels(numClasses);
    for (int classIdx = 0; classIdx < numClasses; ++classIdx) {
        int numPixels;
        cin >> numPixels;
        classPixels[classIdx].resize(numPixels);
        for (int j = 0; j < numPixels; ++j) {
            cin >> classPixels[classIdx][j].x >> classPixels[classIdx][j].y;
        }
    }

    double3 avgs[maxClasses];
    double covInv[maxClasses][3][3];

    // Вызов функции для вычисления средних и ковариационных матриц
    calculateAvgAndCovMatrix(data, width, height, numClasses, classPixels, avgs, covInv);

    // Копирование средних и ковариационных матриц в константную память
    CSC(cudaMemcpyToSymbol(classAvgs, avgs, sizeof(double3) * numClasses));
    CSC(cudaMemcpyToSymbol(classCovInv, covInv, sizeof(double) * numClasses * 3 * 3));

    // Копирование изображения на устройство
    uchar4 *devPicture;
    CSC(cudaMalloc(&devPicture, sizeof(uchar4) * width * height));
    CSC(cudaMemcpy(devPicture, data, sizeof(uchar4) * width * height, cudaMemcpyHostToDevice));

    // Запуск ядра для классификации
    kernel<<<256, 256>>>(devPicture, numClasses, width, height);
    CSC(cudaGetLastError());

    // Копирование результата обратно на CPU и запись в файл
    CSC(cudaMemcpy(data, devPicture, sizeof(uchar4) * width * height, cudaMemcpyDeviceToHost));

    fp = fopen(output.c_str(), "wb");
    fwrite(&width, sizeof(int), 1, fp);
    fwrite(&height, sizeof(int), 1, fp);
    fwrite(data, sizeof(uchar4), width * height, fp);
    fclose(fp);

    // Освобождение памяти
    CSC(cudaFree(devPicture));
    free(data);

    return 0;
}

```