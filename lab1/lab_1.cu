#include <stdio.h>
#include <iostream>
using namespace std;

__global__ void kernel(double *arr, int n){
  // printf("threadIdx.x = %d blockIdx.x = %d\n", threadIdx.x, blockIdx.x);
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
