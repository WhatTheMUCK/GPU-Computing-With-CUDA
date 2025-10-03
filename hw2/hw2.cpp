#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <tuple>

using namespace std;

void bubbleSort(float* arr, int n) {
    for (int i = 0; i < n - 1; ++i) {
        for (int j = 0; j < n - i - 1; ++j) {
            if (arr[j] > arr[j + 1]) {
                tie(arr[j], arr[j + 1]) = make_tuple(arr[j + 1], arr[j]);
            }
        }
    }
}

int main() {
    cout << scientific << setprecision(6);
    int n;
    cin >> n;
    float* arr = (float*) malloc(n * sizeof(float));
    if (arr == NULL) {
        cerr << "Ошибка выделения памяти!" << endl;
        return 1;
    }
    for (int i = 0; i < n; ++i) 
        cin >> arr[i];
    
    bubbleSort(arr, n);

    for (int i = 0; i < n; ++i) 
        cout << arr[i] << " ";
    free(arr);
    return 0;
}
