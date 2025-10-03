#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <cmath>

using namespace std;

#define CSC(call)  									                \
do {											                    \
	cudaError_t res = call;							                \
	if (res != cudaSuccess) {							            \
		fprintf(stderr, "ERROR in %s:%d. Message: %s\n",			\
				__FILE__, __LINE__, cudaGetErrorString(res));		\
		exit(0);								                    \
	}										                        \
} while(0)

/*
double luminance(uchar4 p){
  double red = p.x;
  double green = p.y;
  double blue = p.z;

  return 0.299 * red + 0.587 * green + 0.114 * blue;
}
*/

__global__ void kernel(cudaTextureObject_t tex, uchar4 *out, int w, int h) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
	  int idy = blockDim.y * blockIdx.y + threadIdx.y;
   	int offsetx = blockDim.x * gridDim.x;
	  int offsety = blockDim.y * gridDim.y;
    int x, y;
    uchar4 w11, w12, w21, w22;
    double Gx, Gy, gradientLength;
    for(y = idy; y < h; y += offsety)
		  for(x = idx; x < w; x += offsetx) {
            //Вариант 5 - Выделение контуров. Метод Робертса.
            w11 = tex2D< uchar4 >(tex, x, y);
            w12 = tex2D< uchar4 >(tex, (x + 1), y);
            w21 = tex2D< uchar4 >(tex, x, (y + 1));
            w22 = tex2D< uchar4 >(tex, (x + 1), (y + 1));

            // Локальная функция luminance
            auto luminance = [](uchar4 p) -> double {
                double red = p.x;
                double green = p.y;
                double blue = p.z;
                return (0.299 * red + 0.587 * green + 0.114 * blue);
            };

            Gx = luminance(w22) - luminance(w11);
            Gy = luminance(w21) - luminance(w12);

            gradientLength = sqrt(Gx * Gx + Gy * Gy);
            float answer = min(255.0, (float)round(gradientLength));
            out[y * w + x] = make_uchar4(answer, answer, answer, w11.w);
      }
}

int main() {
    string input, output;
    cin >> input >> output;
    int w, h;
   	FILE *fp = fopen(input.c_str(), "rb");
    fread(&w, sizeof(int), 1, fp);
    fread(&h, sizeof(int), 1, fp);
    uchar4 *data = (uchar4 *)malloc(sizeof(uchar4) * w * h);
    fread(data, sizeof(uchar4), w * h, fp);
    fclose(fp);

    cudaArray *arr;
    cudaChannelFormatDesc ch = cudaCreateChannelDesc<uchar4>();
    CSC(cudaMallocArray(&arr, &ch, w, h));
    CSC(cudaMemcpy2DToArray(arr, 0, 0, data, w * sizeof(uchar4), w * sizeof(uchar4), h, cudaMemcpyHostToDevice));

    struct cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    struct cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = false;

    cudaTextureObject_t tex = 0;
    CSC(cudaCreateTextureObject(&tex, &resDesc, &texDesc, NULL));

    uchar4 *dev_out;
	  CSC(cudaMalloc(&dev_out, sizeof(uchar4) * w * h));

    kernel<<< dim3(16, 16), dim3(32, 32) >>>(tex, dev_out, w, h);
    CSC(cudaGetLastError());

    CSC(cudaMemcpy(data, dev_out, sizeof(uchar4) * w * h, cudaMemcpyDeviceToHost));

    CSC(cudaDestroyTextureObject(tex));
    CSC(cudaFreeArray(arr));
    CSC(cudaFree(dev_out));

    fp = fopen(output.c_str(), "wb");
    fwrite(&w, sizeof(int), 1, fp);
    fwrite(&h, sizeof(int), 1, fp);
    fwrite(data, sizeof(uchar4), w * h, fp);
    fclose(fp);

    free(data);
    return 0;
}
