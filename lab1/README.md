# Поэлементное возведение вектора в квадрат на GPU

Реализация примитивной операции над вектором с использованием технологии CUDA. Программа читает массив вещественных чисел, возводит каждый элемент в квадрат параллельно на GPU и выводит результат с высокой точностью.

## Входные данные
- Первая строка: целое число `n` — размер вектора (`n < 2^25`).
- Вторая строка: `n` чисел типа `double` — элементы вектора.

## Выходные данные
- `n` чисел в экспоненциальном формате с 10 знаками после запятой — квадраты исходных элементов.

## Особенности реализации
- Использование типа `double` для обеспечения высокой точности вычислений.
- Параллельная обработка элементов на GPU с помощью CUDA-ядра.
- Ядро поддерживает произвольный размер массива за счёт циклического распределения работы между потоками (`grid-stride loop`).
- Фиксированная конфигурация запуска: `<<<1024, 1024>>>` (1 048 576 потоков).
- Данные передаются между хостом и устройством с использованием `cudaMalloc`, `cudaMemcpy` и `cudaFree`.

## Пример запуска
```bash
echo -e "3\n1.0 5.0 3.0" | ./lab1
# Вывод: 1.0000000000e+00 2.5000000000e+01 9.0000000000e+00
```

## Решение

```cpp
#include <stdio.h>
#include <iostream>
using namespace std;

__global__ void kernel(double *arr, int n){
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int offset = blockDim.x * gridDim.x;
  while (idx < n){
    arr[idx] = arr[idx] * arr[idx];
    idx += offset;
  }
}

int main(){
  cout.precision(10);
  int i, n;
  cin >> n;
  double *arr = (double *)malloc(sizeof(double) * n);
  for (i = 0; i < n; i++)
    cin >> arr[i];
  double *dev_arr;
  cudaMalloc(&dev_arr, sizeof(double) * n);
  cudaMemcpy(dev_arr, arr, sizeof(double) * n, cudaMemcpyHostToDevice);

  kernel<<<1024, 1024>>>(dev_arr, n);

  cudaMemcpy(arr, dev_arr, sizeof(double) * n, cudaMemcpyDeviceToHost);
  for (i = 0; i < n; i++)
    cout << fixed << arr[i] << " ";
  cout << "\n";
  free(arr);
  cudaFree(dev_arr);
  return 0;
}
```