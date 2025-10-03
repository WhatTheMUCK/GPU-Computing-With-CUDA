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
