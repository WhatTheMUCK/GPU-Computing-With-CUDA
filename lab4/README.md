# Лабораторная работа №4  
## Программирование графических процессоров  
**Тема:** Вычисление обратной матрицы методом Гаусса с частичным выбором главного элемента  

---

### Цель работы

- Реализовать метод Гаусса с выбором главного элемента по столбцу на GPU.  
- Использовать библиотеку Thrust ```только``` для поиска максимального по модулю элемента на каждой итерации.  
- Применить двухмерную сетку потоков CUDA.  
- Исследовать производительность с помощью утилиты `nvprof` (обязательно отразить в отчёте).  
- Использовать тип данных `double`.  
- При сравнении с нулём (в вариантах 1, 5, 6, 7) использовать порог `1e-7`.  
- Выводить результаты с относительной точностью `1e-10`.

---

### Постановка задачи

**Входные данные:**  
- Первая строка: целое число `n` — размер квадратной матрицы (`n ≤ 10⁴`).  
- Следующие `n` строк: по `n` вещественных чисел — элементы исходной матрицы.

**Выходные данные:**  
- `n` строк по `n` чисел — элементы обратной матрицы с точностью `1e-10`.

**Пример:**  
Вход:
```
2
1 2
3 4
```

Выход:
```
-2.0000000000e+00 1.0000000000e+00
1.5000000000e+00 -5.0000000000e-01
```

---

### Метод решения

Алгоритм основан на приведении расширенной матрицы `[A | I]` к виду `[I | A⁻¹]`, где:
- `A` — исходная матрица,
- `I` — единичная матрица.

Этапы:
1. **Прямой ход:**  
   - На шаге `k` в столбце `k` ищется строка с максимальным по модулю элементом (частичный выбор главного элемента).  
   - Если максимум не на диагонали — строки в `A` и `I` меняются местами.  
   - Элементы ниже диагонали обнуляются.

2. **Обратный ход:**  
   - Обнуляются элементы выше главной диагонали.

3. **Нормализация:**  
   - Каждая строка матрицы `I` делится на соответствующий диагональный элемент матрицы `A`.

Поиск максимума по модулю реализован с помощью `thrust::max_element` и пользовательского компаратора. Все остальные операции — через CUDA-ядра.

---

### Структура программы (`lab4.cu`)

#### CUDA-ядра:
- `swapRows` — обмен строками в `A` и `I`.  
- `directTraversing` — обнуление элементов ниже диагонали (прямой ход).  
- `reverseTraversing` — обнуление элементов выше диагонали (обратный ход).  
- `divideUnit` — деление строк `I` на диагональные элементы `A`.

#### Типы данных:
- `double*` — указатели на матрицы в GPU-памяти.  
- `thrust::device_ptr<double>` — для работы с Thrust.

---

### Требования к окружению

- Компилятор: `nvcc`  
- Язык: CUDA C++  
- Тип данных: `double`  
- Точность вывода: `1e-10`  
- Максимальный размер: `10⁴ × 10⁴`

---

### Результаты экспериментов

Время выполнения (мс):

| n        | CPU       | <<<(64,64),(64,64)>>> |
|----------|-----------|------------------------|
| 100      | 0.004     | 1.825                  |
| 1 000    | 17.801    | 10.420                 |
| 2 000    | 153 723   | 834.830                |

> Для малых `n` накладные расходы GPU превышают выигрыш. Для `n ≥ 1000` — значительное ускорение.

Профилирование (`ncu`) при `n = 1000`, `<<<(64,64),(64,64)>>>`:
- Время на GPU: ~2485 мс (включая накладные расходы профайлера).  
- Загрузка SM: ~32%.  
- Достигнутая occupancy: 21.5% (теоретическая — 100%).  
- Основные проблемы:
  - Слишком малая сетка (всего 1 блок) → низкая утилизация мультипроцессоров.  
  - Неоптимальный доступ к памяти (низкий L2 hit rate, не коалесцированные обращения).  
  - Долгие задержки из-за зависимостей от глобальной памяти (~41% времени простоя).

---

### Выводы

- Алгоритм корректно вычисляет обратную матрицу с заданной точностью.  
- Использование Thrust ограничено поиском максимума — требования задания выполнены.  
- GPU даёт значительное ускорение при `n ≥ 1000`.  
- Основные узкие места:
  - Недостаточное количество блоков для полной загрузки GPU.  
  - Неоптимальный доступ к глобальной памяти.  
- Рекомендации по оптимизации:
  - Увеличить размер сетки (больше блоков).  
  - Использовать shared memory для частых данных.  
  - Обеспечить коалесцированный доступ к памяти.

---

### Решение

```cpp
#include <bits/stdc++.h>

#include <thrust/extrema.h> 
#include <thrust/device_vector.h> 

using namespace std; 

#define CSC(call)  													\
do {																\
	cudaError_t res = call;											\
	if (res != cudaSuccess) {										\
		fprintf(stderr, "ERROR in %s:%d. Message: %s\n",			\
				__FILE__, __LINE__, cudaGetErrorString(res));		\
		exit(0);													\
	}																\
} while(0)

class ThrustComparator { 
public: 
    // функция сравнения для сортировки. Сравнивает числа по их абсолютным значениям 
    __host__ __device__ bool operator()(const double x, const double y) const { 
        return fabs(x) < fabs(y); 
    } 
}; 

/*
// Функция для обмена элементов на GPU
__device__ void swapOnDevice(double *arr, int i, int j, int n, int rowIndex) { 
    // swap(arr[rowIndex * n + i], arr[rowIndex * n + j]);  // swap помечена как __host__ и не может быть применена на __device__ ;С
    // tie(arr[rowIndex * n + i], arr[rowIndex * n + j]) = make_tuple(arr[rowIndex * n + j], arr[rowIndex * n + i]); // tie и make_tuple тоже могут быть применены __device__ ;C
    double tempElement = arr[rowIndex * n + i]; 
    arr[rowIndex * n + i] = arr[rowIndex * n + j]; 
    arr[rowIndex * n + j] = tempElement;
}
*/

template <typename T> __device__ void inline swapOnDevice(T& a, T& b)
{
    T c(a); a=b; b=c;
}

// Ядро для обмена строк обрабатываемой матрицы, а также соответствующих строк единичной матрицы 
__global__ void swapRows(double *processedMatrix, double *unit, int n, int i, int j) { 
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  
    int offset = gridDim.x * blockDim.x; 

    // Так как для удобства вычисления максимума по столбцам у нас столбцы в изначальной матрице - строки,
    // для того чтобы поменять все строки необходимо менять элементы в столбцах в нашей матрицы и поэтому мы делаем обход по строкам чтобы найти все элементы изначальных строк
    int rowIndex = idx;
    while(rowIndex < n) { 
        swapOnDevice(processedMatrix[rowIndex * n + i], processedMatrix[rowIndex * n + j]);
        swapOnDevice(unit[rowIndex * n + i], unit[rowIndex * n + j]);
        rowIndex += offset;
    }
} 

// Ядро, выполняющее первый этап - прямой обход 
// при котором происходит обнуление нижних элементов в столбце обрабатываемой матрицы и соответствующих столбцов единичной матрицы 
__global__ void directTraversing (double* processedMatrix, double* unit, int n, int x) { 
    int idx = blockIdx.x * blockDim.x + threadIdx.x; 
    int idy = blockIdx.y * blockDim.y + threadIdx.y; 
    int offsetx = gridDim.x * blockDim.x; 
    int offsety = gridDim.y * blockDim.y; 

    double diagElement, curElement, fractionCoeff;
    int i = x + 1 + idx; 
    while(i < n) { 
        diagElement = processedMatrix[x * n + x]; // диагональный элемент, относительно которого производится вычисление 
        curElement = processedMatrix[x * n + i]; // элемент, который мы хотим обнулить
        fractionCoeff = curElement / diagElement; // коэффициент для текущего элемента 
  
        for (int j = x + 1 + idy; j < n; j += offsety)
            processedMatrix[j * n + i] -= fractionCoeff * processedMatrix[j * n + x]; // обновление элемента в столбце j и строке i в матрице 
 
        for (int j = idy; j < n; j += offsety)
            unit[j * n + i] -= fractionCoeff * unit[j * n + x]; // обновление элемента в столбце j и строке i в единичной матрице 

         i += offsetx;
    } 
} 

// Ядро, выполняющее второй этап - обратный обход 
// прик котором происходит обнуление верхних элементов в столбце обрабатываемой матрицы и соответствующих столбцов единичной матрицы 
__global__ void reverseTraversing (double* processedMatrix, double* unit, int n, int x) { 
    int idx = threadIdx.x + blockIdx.x * blockDim.x; 
    int idy = threadIdx.y + blockIdx.y * blockDim.y; 
    int offsetx = gridDim.x * blockDim.x; 
    int offsety = gridDim.y * blockDim.y; 

    double diagElement, curElement, fractionCoeff;
    int i = x - 1 - idx; 
    while (i >= 0) { 
        diagElement = processedMatrix[x * n + x]; // диагональный элемент, относительно которого производится вычисление 
        curElement = processedMatrix[x * n + i]; // элемент, который нужно обнулить  
        fractionCoeff = curElement / diagElement; // коэффициент для текущего элемента
 
        for (int j = idy; j < n; j += offsety)
            unit[j * n + i] -= fractionCoeff * unit[j * n + x]; // обновление элемента в соответствии с коэффициентом  
        
        i -= offsetx;
    } 
} 

// Ядро, выполняющее самое последнее действие в алгоритме:
// деление элементов единичной матрицы на соответствующие диагональные элементы обрабатываемой матрицы 
__global__ void divideUnit(double* processedMatrix, double* unit, int n) { 
    int idx = blockIdx.x * blockDim.x + threadIdx.x; 
    int idy = blockIdx.y * blockDim.y + threadIdx.y; 
    int offsetx = gridDim.x * blockDim.x; 
    int offsety = gridDim.y * blockDim.y; 

    double diagElement;
    int rowIdx = idx; 
    while (rowIdx < n) { 
        diagElement = processedMatrix[rowIdx * n + rowIdx];

        for (int colIdx = idy; colIdx < n; colIdx += offsety)
            unit[colIdx * n + rowIdx] /= diagElement;
        
        rowIdx += offsetx;
    }  
} 

void outputMatrix(double* processedMatrix, int n) { 
    cout << scientific << setprecision(10); 
    for (int i = 0; i < n; ++i) { 
        for (int j = 0; j < n; ++j)
            cout << processedMatrix[j * n + i] << " "; 
        cout << "\n"; 
    } 
} 

// Функция для проверки, является ли произведение исходной и обратной матрицы единичной матрицей
void checkInverse(const double* original, const double* inverse, int n) {
    double* result = (double*)malloc(n * n * sizeof(double));
    bool isIdentity = true;
    double epsilon = 1e-6;  // Допуск для проверки равенства

    // Перемножаем original * inverse и сохраняем результат в result
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            result[i * n + j] = 0.0;
            for (int k = 0; k < n; ++k) {
                result[i * n + j] += original[i * n + k] * inverse[k * n + j];
            }
            // Проверяем, равен ли элемент единице для диагонали и нулю в других местах
            if ((i == j && fabs(result[i * n + j] - 1.0) > epsilon) ||
                (i != j && fabs(result[i * n + j]) > epsilon)) {
                isIdentity = false;
            }
        }
    }

    cout << "result processedMatrix:\n";
    outputMatrix(result, n);

    // Выводим результат проверки
    if (isIdentity) {
        printf("Проверка пройдена: обратная матрица вычислена корректно.\n");
    } else {
        printf("Ошибка: произведение матриц не является единичной матрицей.\n");
    }

    free(result);
}

int main() {
    ios_base::sync_with_stdio(false); 
    cin.tie(NULL);

    int n; 
    cin >> n;  

    double* processedMatrix = (double*)malloc(n * n * sizeof(double));
    // double* original = (double*)malloc(n * n * sizeof(double)); // для хранения исходной матрицы 
    double* unit = (double*)malloc(n * n * sizeof(double)); 

    // Заполнение матрицы над которой мы будем работать для нахождения обратной матрицы
    for (int i = 0; i < n; ++i) 
        for (int j = 0; j < n; ++j) 
            cin >> processedMatrix[j * n + i]; 

    // Сохранение исходной матрицы в original
    /*
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            original[i * n + j] = processedMatrix[i * n + j];
    */

    // outputMatrix(original, n);

    // Создание единичной матрицы над которой будут производиться те же действия, что и над обрабатываемой и в итоге мы получим обратную матрицу именно в unit
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          unit[j * n + i] = (i == j) ? 1.0 : 0.0; 
    
    double* dev_processedMatrix; 
    double* dev_unit; 
    cudaMalloc(&dev_processedMatrix, sizeof(double) * n * n); 
    cudaMalloc(&dev_unit, sizeof(double) * n * n); 
    cudaMemcpy(dev_processedMatrix, processedMatrix, sizeof(double) * n * n, cudaMemcpyHostToDevice); 
    cudaMemcpy(dev_unit, unit, sizeof(double) * n * n, cudaMemcpyHostToDevice); 

    const thrust::device_ptr<double> ptr = thrust::device_pointer_cast(dev_processedMatrix); 
    const ThrustComparator thrustComparator; 
    
    // cudaEvent_t start, stop;
    // float milliseconds = 0;

    // cudaEventCreate(&start);
    // cudaEventCreate(&stop);

    // Начало таймера
    // cudaEventRecord(start, 0);

    for (int i = 0; i < n - 1; ++i) { 
        // Находим индекс максимального элемента в текущем столбце. 
        const int indexOfMaxElement = thrust::max_element(ptr + i * n + i, ptr + (i + 1) * n, thrustComparator) - (ptr + i * n); 

        // Если максимальный элемент не находится в текущей строке, производим обмен строк. 
        if (indexOfMaxElement != i)
            swapRows<<<256, 256>>>(dev_processedMatrix, dev_unit, n, i, indexOfMaxElement); 

        // Обнуляем нижние элементы текущего столбца. 
        directTraversing <<<dim3(32, 16), dim3(32, 16)>>>(dev_processedMatrix, dev_unit, n, i); 
    }

    // Завершающая стадия метода Гаусса - обнуление верхних элементов столбцов. 
    for (int i = n - 1; i > 0; i--)
        reverseTraversing <<<dim3(32, 16), dim3(32, 16)>>>(dev_processedMatrix, dev_unit, n, i); 

    // Деление элементов единичной матрицы на диагональные элементы матрицы. 
    divideUnit<<<dim3(32, 16), dim3(32, 16)>>>(dev_processedMatrix, dev_unit, n); 

    // Конец таймера
    // cudaEventRecord(stop, 0);
    // cudaEventSynchronize(stop);
    // cudaEventElapsedTime(&milliseconds, start, stop);

    // Освобождаем события
    // cudaEventDestroy(start);
    // cudaEventDestroy(stop);

    // printf("Время выполнения на GPU: %f ms\n", milliseconds);

    cudaMemcpy(processedMatrix, dev_processedMatrix, sizeof(double) * n * n, cudaMemcpyDeviceToHost); 
    cudaMemcpy(unit, dev_unit, sizeof(double) * n * n, cudaMemcpyDeviceToHost); 
    cudaFree(dev_processedMatrix); 
    cudaFree(dev_unit); 

    // cout << "unit processedMatrix:\n";
    outputMatrix(unit, n); 

    // Проверка корректности обратной матрицы
    // checkInverse(original, unit, n);

    delete[] processedMatrix; 
    delete[] unit; 
    return 0; 
} 

```