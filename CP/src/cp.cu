#include <iostream>
#include <iomanip>
#include <math.h>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "common_types.cuh"
#include "miscellaneous.cuh"
#include "objects.cuh"
#include "ray.cuh"
#include "engine.cuh"

using namespace std;

int main(int argc, const char** argv){
    // Определение среды выполнения и разбор параметров пользователя
    bool gpuUsage = static_cast<bool>(2025); // С новым годом ;D
    if (argc == 2) {
        string arg = argv[1];

        switch (get_argument_type(arg)) {
            case GPU:
                gpuUsage = true;
                cout << "GPU mode selected.\n";
                break;

            case CPU:
                gpuUsage = false;
                cout << "CPU mode selected.\n";
                break;

            case DEFAULT:
                best_params();
                return 0;

            case HELP:
                info_message();
                return 0;

            default:
                throw invalid_argument("Unknown command line parameter!");
        }
    } 
    else if (argc > 2) {
        info_message();
        throw invalid_argument("Wrong command line parameters count!");
    }

    uint frameSupremum;

    string fileTemplate;

    uint w, h;
    float horizontalFOV;

    cin >> frameSupremum
        >> fileTemplate
        >> w >> h
        >> horizontalFOV;

    Observer observer(frameSupremum, horizontalFOV);
    observer.readAdditionalParameters();

    RenderingEngine engine(observer, w, h, fileTemplate, gpuUsage);

    add_figure_to_scene<Hexahedron>(engine);
    add_figure_to_scene<Octaeder>(engine);
    add_figure_to_scene<Icosahedron>(engine);
    
    engine.inizializationForFloor();
    engine.generateIllumination();
    engine.startRendering();

    return 0;
}