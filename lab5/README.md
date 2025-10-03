# Лабораторная работа №4  
## Параллельная обработка данных  
**Тема:** Сортировка подсчётом на GPU с использованием гистограммы, сканирования и свёртки  

---

### Цель работы

- Ознакомиться с фундаментальными параллельными алгоритмами на GPU:  
  - **Свёртка (reduce)**  
  - **Сканирование (Blelloch scan)**  
  - **Гистограмма (histogram)**  
- Реализовать **сортировку подсчётом** для целых чисел типа `int` в диапазоне `[0, 2²⁴ − 1]`.  
- Использовать **разделяемую память** и **атомарные операции**.  
- Исследовать производительность с помощью утилиты `nvprof` / `ncu` (обязательно отразить в отчёте).  

---

### Постановка задачи

**Входные данные:**  
- Первые 4 байта — целое число `n` (длина массива, `n ≤ 135·10⁶`).  
- Далее — `n` целых чисел типа `int` в **бинарном формате**, считываемых из `stdin`.

**Выходные данные:**  
- `n` отсортированных по возрастанию чисел в **бинарном виде**, записываемых в `stdout`.

**Пример (в шестнадцатеричном представлении):**  

Вход (`stdin`):
```
0A000000 00000000 09000000 08000000 07000000 06000000 05000000 04000000 03000000 02000000 01000000
```

Выход (`stdout`):
```
00000000 01000000 02000000 03000000 04000000 05000000 06000000 07000000 08000000 09000000
```

> Примечание: порядок байтов — little-endian (стандартный для x86).

---

### Метод решения

Алгоритм сортировки подсчётом реализован в три этапа:

1. **Построение гистограммы**  
   - Каждый элемент массива используется как индекс в массиве-гистограмме размером `2²⁴`.  
   - Обновление гистограммы выполняется с помощью **атомарных операций** (`atomicAdd`) для корректности при параллельной записи.

2. **Префиксная сумма (сканирование)**  
   - Применяется **алгоритм Blelloch scan** для вычисления префиксной суммы гистограммы.  
   - Реализация включает две фазы:  
     - *Фаза спуска* — вычисление частичных сумм.  
     - *Фаза подъёма* — распространение сумм для формирования префиксного массива.  
   - Для обработки больших массивов используется **рекурсивный вызов** сканирования на CPU.

3. **Размещение элементов в выходной массив**  
   - Каждый поток читает элемент из исходного массива, определяет его позицию по гистограмме и записывает в результирующий массив.  
   - Позиция в выходном массиве обновляется с помощью **атомарной операции**, что делает сортировку **нестабильной**.

---

### Структура программы (`lab5.cu`)

#### Функции на CPU:
- `recursionCall` — рекурсивное управление сканированием для массивов, превышающих размер блока.

#### CUDA-ядра:
- `countingHistogram` — построение гистограммы с атомарными операциями.  
- `scanBelloch` — реализация Blelloch scan с использованием разделяемой памяти.  
- `countingHistogramSumOfBlock` — агрегация частичных сумм гистограммы между блоками.  
- `arrangementOfNumbers` — формирование итогового отсортированного массива.

---

### Требования к реализации

- Тип данных: `int`.  
- Диапазон значений: от `0` до `2²⁴ − 1` (включительно).  
- Использование **атомарных операций** для гистограммы и записи результата.  
- Поддержка массивов до `135·10⁶` элементов.  
- Ввод/вывод — **бинарный**, через `stdin`/`stdout`.

---

### Результаты экспериментов

Время выполнения (мс):

| n            | CPU       | <<<1024,1024>>> |
|--------------|-----------|------------------|
| 10²          | 82.90     | 5.31             |
| 10³          | 84.36     | 5.31             |
| 10⁴          | 84.61     | 5.32             |
| 10⁵          | 90.80     | 5.60             |
| 10⁶          | 130.42    | 9.38             |
| 10⁷          | 535.90    | 51.34            |
| 10⁸          | 3941.62   | 441.77           |

> Для малых `n` накладные расходы на запуск ядер делают GPU менее эффективным. Для `n ≥ 10⁶` — значительное ускорение.

#### Профилирование (`ncu`, `n = 100 000`, `<<<1024,1024>>>`):
- Время выполнения: **1201.11 мс**  
- **Основные проблемы:**
  - **97.69% времени** — простой шедулера из-за отсутствия готовых варпов.  
  - **44.6% времени** — ожидание данных из глобальной памяти (L1TEX stall).  
  - **33.7% времени** — ожидание завершения записи в память перед завершением варпа.  
  - **78% секторов** — нескоалесцированные обращения к глобальной памяти.  
- Достигнутая occupancy: **55.23%** (теоретическая — 100%).  

---

### Выводы

- Сортировка подсчётом на GPU эффективна для **больших массивов** (`n ≥ 10⁶`) с ограниченным диапазоном значений.  
- Использование **атомарных операций** обеспечивает корректность, но создаёт узкое место при высокой конкуренции за ячейки гистограммы.  
- **Основные узкие места:**  
  - Неоптимальный доступ к глобальной памяти (низкий уровень коалесцирования).  
  - Высокие задержки из-за атомарных операций и зависимости от памяти.  
- Несмотря на это, GPU даёт **ускорение до 9×** при `n = 10⁸`.  
- Наибольшая сложность — корректная реализация **Blelloch scan**, требующая глубокого понимания параллельных примитивов.

---

### Решение

```cpp
#include <bits/stdc++.h>

using namespace std;

#define CSC(call) \
do { \
    cudaError_t status = call; \
    if (status != cudaSuccess) { \
        fprintf(stderr, "ERROR is %s:%d. Message: %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); \
        exit(0); \
    } \
} while(0)

const int SUPREMUM_VALUE = (1 << 24); // По условию задачи числа лежат в диапазоне [1, 2^24 - 1] поэтому необходимо число сверху чтобы правильно задавать гистограмму
const int THREADS = 1024; // Количество потоков в блоке
const bool DEBUG = false; // Устал комментить и раскоменчивать когда надо отладить
const bool TIME_MEASUREMENT = false; // Флаг для включения / выключения замеров времени

// Смещение индекса для избежания конфликтов банков разделяемой памяти
__device__ uint32_t resolvingSharedMemoryConflicts(uint32_t idx) {
    return idx + (idx / 32);
}

// Ядро для построения гистограммы с использованием атомарных операций
__global__ void countingHistogram(int *data, int *histogram, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x; // Глобальный индекс потока
    int offset = blockDim.x * gridDim.x; // Шаг для обхода данных

    while (idx < n) {
        // Атомарное добавление для подсчета частот
        atomicAdd(&histogram[data[idx]], 1);
        idx += offset;
    }
}

// Фаза спуска для алгоритма Blelloch scan
__device__ void sweepDown(int* shMem, unsigned int threadIdx, unsigned int stride) {
    int r = resolvingSharedMemoryConflicts((stride << 1) * (threadIdx + 1) - 1);
    int l = resolvingSharedMemoryConflicts((stride << 1) * (threadIdx + 1) - (stride + 1));
    shMem[r] += shMem[l];
}

// Фаза подъема для алгоритма Blelloch scan
__device__ void sweepUp(int* shMem, unsigned int threadIdx, unsigned int stride) {
    int r = resolvingSharedMemoryConflicts((stride << 1) * (threadIdx + 1) - 1);
    int l = resolvingSharedMemoryConflicts((stride << 1) * (threadIdx + 1) - (stride + 1));
    shMem[r] += shMem[l];
    shMem[l] = shMem[r] - shMem[l];
}

// Фаза спуска с использованием цикла
__device__ void sweepDownPhase(int* shMem, unsigned int threadIdx, unsigned int block_dim) {
    for (unsigned int stride = 1, activeThreads = block_dim >> 1; stride < block_dim; stride <<= 1, activeThreads >>= 1) {
        if (threadIdx < activeThreads) {
            sweepDown(shMem, threadIdx, stride);
        }
        __syncthreads();
    }
}

// Фаза подъема с использованием цикла
__device__ void sweepUpPhase(int* shMem, unsigned int threadIdx, unsigned int block_dim) {
    for (unsigned int activeThreads = 1, stride = block_dim >> 1; stride > 0; activeThreads <<= 1, stride >>= 1) {
        if (threadIdx < activeThreads) {
            sweepUp(shMem, threadIdx, stride);
        }
        __syncthreads();
    }
}

// Алгоритм сканирования Blelloch
__global__ void scanBelloch(int *histogram, int *histogram_sum, int n) {
    extern __shared__ int shMem[]; // Выделение разделяемой памяти

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Загрузка данных в разделяемую память
    shMem[resolvingSharedMemoryConflicts(threadIdx.x)] = histogram[idx];
    __syncthreads();

    // Фаза спуска
    sweepDownPhase(shMem, threadIdx.x, blockDim.x);

    // Обработка корневого узла
    if (threadIdx.x == 0) {
        histogram_sum[blockIdx.x] = shMem[resolvingSharedMemoryConflicts(blockDim.x - 1)];
        shMem[resolvingSharedMemoryConflicts(blockDim.x - 1)] = 0;
    }

    __syncthreads();

    // Фаза подъема
    sweepUpPhase(shMem, threadIdx.x, blockDim.x);

    // Сохранение результата в глобальную память
    histogram[idx] = shMem[resolvingSharedMemoryConflicts(threadIdx.x)];
}

// Суммирование гистограмм блоков
__global__ void countingHistogramSumOfBlock(int *histogram, int *histogram_sum, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = blockDim.x * gridDim.x;
    int blockIndex = blockIdx.x;

    while (idx < n) {
        histogram[idx] += histogram_sum[blockIndex];
        idx += offset;
        blockIndex += gridDim.x;
    }
}

// Распределение чисел на основе гистограммы
__global__ void arrangementOfNumbers(int *res, int *data, int *histogram, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int offset = blockDim.x * gridDim.x;

    while (idx < n) {
        res[atomicAdd(&histogram[data[idx]], 1)] = data[idx];
        idx += offset;
    }
}

// Рекурсивное сканирование
void recursionCall(int *histogram_GPU, int n) {
    if (n > THREADS) {
        int curN = n / THREADS;

        int *histogram_block = (int *)malloc(sizeof(int) * curN);
        memset(histogram_block, 0, sizeof(int) * curN);

        int *histogram_GPU_block;
        CSC(cudaMalloc(&histogram_GPU_block, sizeof(int) * curN));
        CSC(cudaMemcpy(histogram_GPU_block, histogram_block, sizeof(int) * curN, cudaMemcpyHostToDevice));

        scanBelloch<<<curN, THREADS, sizeof(int) * THREADS * 2>>>(histogram_GPU, histogram_GPU_block, curN);
        CSC(cudaGetLastError());

        recursionCall(histogram_GPU_block, curN);

        countingHistogramSumOfBlock<<<THREADS, THREADS>>>(histogram_GPU, histogram_GPU_block, n);
        CSC(cudaGetLastError());

        CSC(cudaFree(histogram_GPU_block));
        free(histogram_block);
    } else {
        int *histogram_block = (int *)malloc(sizeof(int) * n);
        memset(histogram_block, 0, sizeof(int) * n);

        int *histogram_GPU_block;
        CSC(cudaMalloc(&histogram_GPU_block, sizeof(int) * n));
        CSC(cudaMemcpy(histogram_GPU_block, histogram_block, sizeof(int) * n, cudaMemcpyHostToDevice));

        scanBelloch<<<1, n, sizeof(int) * THREADS * 2>>>(histogram_GPU, histogram_GPU_block, n);
        CSC(cudaGetLastError());
    }
    return;
}

// Функция для вывода массива
void printArray(int *arr, int n) {
    for (int i = 0; i < n; i++)
        cout << arr[i] << " ";
    cout << "\n";
}

int main() {
    int n;

    fread(&n, sizeof(int), 1, stdin);

    if (n == 0)
        return 0;

    int *inputData = (int *)malloc(sizeof(int) * n);
    fread(inputData, sizeof(int), n, stdin);

    if (DEBUG == true){
      cout << "inputData:\n";
      printArray(inputData, n);
    }

    int *outputData = (int *)malloc(sizeof(int) * n);
    memset(outputData, 0, sizeof(int) * n);

    int *histogram = (int *)malloc(sizeof(int) * SUPREMUM_VALUE);
    memset(histogram, 0, sizeof(int) * SUPREMUM_VALUE);

    int *inputData_GPU;
    CSC(cudaMalloc(&inputData_GPU, sizeof(int) * n));
    CSC(cudaMemcpy(inputData_GPU, inputData, sizeof(int) * n, cudaMemcpyHostToDevice));

    int *outputData_GPU;
    CSC(cudaMalloc(&outputData_GPU, sizeof(int) * n));
    CSC(cudaMemcpy(outputData_GPU, outputData, sizeof(int) * n, cudaMemcpyHostToDevice));

    int *histogram_GPU;
    CSC(cudaMalloc(&histogram_GPU, sizeof(int) * SUPREMUM_VALUE));
    CSC(cudaMemcpy(histogram_GPU, histogram, sizeof(int) * SUPREMUM_VALUE, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    
    if (TIME_MEASUREMENT == true){
      CSC(cudaEventCreate(&start));
      CSC(cudaEventCreate(&stop));
    
      // Начало измерения времени
      CSC(cudaEventRecord(start));
    }

    countingHistogram<<<1024, 1024>>>(inputData_GPU, histogram_GPU, n);
    CSC(cudaGetLastError());

    recursionCall(histogram_GPU, SUPREMUM_VALUE);

    arrangementOfNumbers<<<1024, 1024>>>(outputData_GPU, inputData_GPU, histogram_GPU, n);
    CSC(cudaGetLastError());

    if (TIME_MEASUREMENT == true){
      // Конец измерения времени
      CSC(cudaEventRecord(stop));
      CSC(cudaEventSynchronize(stop));

      float milliseconds = 0;
      CSC(cudaEventElapsedTime(&milliseconds, start, stop));
      cout << "Время выполнения программы на CUDA: " << milliseconds << " ms\n";
    }

    CSC(cudaMemcpy(outputData, outputData_GPU, sizeof(int) * n, cudaMemcpyDeviceToHost));

    if (DEBUG == false)
      fwrite(outputData, sizeof(int), n, stdout);

    if (DEBUG == true){
      cout << "outputData:\n";
      printArray(outputData, n);

      if (is_sorted(outputData, outputData + n))
          cout << "\nМассив отсортирован.\n";
      else
          cout << "\nМассив не отсортирован.\n";
    }

    CSC(cudaFree(inputData_GPU));
    CSC(cudaFree(outputData_GPU));
    CSC(cudaFree(histogram_GPU));
    free(inputData);
    free(outputData);
    free(histogram);

    return 0;
}

```