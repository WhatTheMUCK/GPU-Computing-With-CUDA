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
