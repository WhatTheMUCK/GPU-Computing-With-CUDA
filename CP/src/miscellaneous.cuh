#ifndef __MISCELLANEOUS_CUH__
#define __MISCELLANEOUS_CUH__

#include "objects.cuh"
#include "engine.cuh"

#include <iomanip>
#include <iostream>
#include <math.h>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace std;

// 🛠️ Шаблонная функция для добавления фигур в сцену
template <typename FigureType>
void add_figure_to_scene(RenderingEngine& scene) {
    FigureType figure;
    figure.readData();
    scene.generateFigure(figure);
}

// 🛠️ Функция для отображения справочного сообщения
void info_message() {
    cout << "=====================================================\n"
         << "|             PROGRAM USAGE                         |\n"
         << "=====================================================\n"
         << "| Usage: ./run [arg]                                |\n"
         << "| (Windows: ./run.exe [arg])                        |\n"
         << "=====================================================\n"
         << "| Available Arguments:                              |\n"
         << "-----------------------------------------------------\n"
         << "| 1. " << left << setw(10) << "--gpu -f (fast)" 
         << " → Set Nvidia GPU as backend  |\n"
         << "| 2. " << left << setw(10) << "--cpu -s (slow)" 
         << " → Set CPU as backend         |\n"
         << "| 3. " << left << setw(10) << "--default -d" 
         << " → Print default configuration   |\n"
         << "| 4. " << left << setw(10) << "--help -h" 
         << " → Display this help message       |\n"
         << "=====================================================\n"
         << "| Example: ./run --gpu                              |\n"
         << "=====================================================\n";
}

// 🛠️ Функция для вывода массива float с форматированием
void print_params(const string& title, const float params[], int size) {
    cout << title << "\n";
    for (int i = 0; i < size; ++i) {
        cout << setw(8) << params[i] << " ";
    }
    cout << "\n";
}

// 🛠️ Функция для вывода источников света
void print_lights(const string& title, const float lights[][6], int count) {
    cout << title << "\n";
    for (int i = 0; i < count; ++i) {
        cout << "Light " << i + 1 << ": ";
        for (int j = 0; j < 6; ++j) {
            cout << setw(8) << lights[i][j] << " ";
        }
        cout << "\n";
    }
}

// 🛠️ Самая понравившаяся сцена
void best_params() {
    // === Входные параметры ===
    int frame_count = 128;  // Количество кадров
    string output_path = "out/%d.data";  // Путь к выходным файлам
    int resolution[2] = {720, 480};  // Разрешение кадра
    int horizontal_fov = 120;  // Угол обзора в градусах

    // === Параметры камеры ===
    float camera_params_1[] = {4.0f, 3.0f, 0.0f, 2.0f, 1.0f, 2.0f, 6.0f, 1.0f, 0.0f, 0.0f};
    float camera_params_2[] = {1.0f, 0.0f, 0.0f, 0.5f, 0.1f, 1.0f, 4.0f, 1.0f, 0.0f, 0.0f};

    // === Параметры объектов ===
    float hex_params[] = {0.0f, 0.0f, 0.0f, 1.0f, 0.839f, 0.439f, 5.196f, 0.9f, 0.5f, 10.0f};
    float octa_params[] = {0.0f, 0.0f, 0.0f, 1.0f, 0.592f, 0.439f, 1.732f, 0.8f, 0.5f, 5.0f};
    float icosa_params[] = {0.0f, 0.0f, 0.0f, 1.0f, 0.439f, 0.651f, 1.0f, 0.7f, 0.3f, 5.0f};

    // === Параметры текстуры ===
    float texture_params[] = {1.0f, 0.7f, 0.8f, 0.6f};
    string texture_path = "textures/delicious_floor.data";

    // === Границы сцены ===
    float scene_bounds[] = {
        -10.0f, -10.0f, -5.0f,
        -10.0f, 10.0f, -5.0f,
        10.0f, 10.0f, -5.0f,
        10.0f, -10.0f, -5.0f
    };

    // === Источники света ===
    int light_count = 2;
    float lights[2][6] = {
        {-10.0f, 0.0f, 10.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, 0.0f, 10.0f, 1.0f, 0.0f, 1.0f}
    };

    // === Глубина рекурсии и SSAA ===
    int max_recursion_depth = 6;
    int sqrt_rays_per_pixel = 2;

    // === Форматированный вывод ===
    cout << "====================================================================================\n"
         << setw(30) << left << "Frame Count:" << frame_count << "\n"
         << setw(30) << left << "Output Path:" << output_path << "\n"
         << setw(30) << left << "Resolution and FOV:" 
         << resolution[0] << " " << resolution[1] << ", FOV: " << horizontal_fov << "\n"
         << "------------------------------------------------------------------------------------\n";
    print_params("Camera Parameters (Part 1):", camera_params_1, 10);
    print_params("Camera Parameters (Part 2):", camera_params_2, 10);

    cout << "------------------------------------------------------------------------------------\n";
    print_params("Hexahedron Parameters:", hex_params, 10);
    print_params("Octahedron Parameters:", octa_params, 10);
    print_params("Icosahedron Parameters:", icosa_params, 10);

    cout << "------------------------------------------------------------------------------------\n";
    print_params("Texture Parameters:", texture_params, 4);
    cout << "Texture Path: " << texture_path << "\n"
         << "-----------------------------------------------------------------------------------\n";

    print_params("RenderingEngine Bounds:", scene_bounds, 12);

    cout << "------------------------------------------------------------------------------------\n";
    cout << "Light Sources Count: " << light_count << "\n";
    print_lights("Light Sources Parameters:", lights, light_count);

    cout << "------------------------------------------------------------------------------------\n"
         << setw(30) << left << "Max Recursion Depth:" << max_recursion_depth << "\n"
         << setw(30) << left << "Sqrt Rays per Pixel:" << sqrt_rays_per_pixel << "\n"
         << "====================================================================================\n";

    return;
}

// 🛠️ Константы для аргументов
enum ArgType {
    GPU,
    CPU,
    DEFAULT,
    HELP,
    UNKNOWN
};

// 🛠️ Маппинг аргументов
ArgType get_argument_type(const string& arg) {
    static unordered_map<string, ArgType> arg_map = {
        {"--gpu", GPU}, {"-f", GPU},
        {"--cpu", CPU}, {"-s", CPU},
        {"--default", DEFAULT}, {"-d", DEFAULT},
        {"--help", HELP}, {"-h", HELP}
    };
    auto it = arg_map.find(arg);
    return (it != arg_map.end()) ? it->second : UNKNOWN;
}

#endif // __MISCELLANEOUS_CUH__
