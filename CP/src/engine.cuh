#ifndef __ENGINE_CUH__
#define __ENGINE_CUH__

#include "common_types.cuh"
#include "objects.cuh"
#include "observer.cuh"
#include "ray.cuh"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <stdlib.h>
#include <string>

using namespace chrono;
using namespace std;

class RenderingEngine{
public:
    RenderingEngine(Observer& observer, uint w, uint h, const string& fileTemplate, bool gpuUsage)
    : observer(observer), fileTemplate(fileTemplate), gpuUsage(gpuUsage) {
        initializitionForRendering(w, h);
    }   

    ~RenderingEngine() = default;

    void generateFigure(const Constructor& object){
        object.assembleObject(sceneTriangles, sceneLights);
    }

    void generateIllumination(){
        int amountOfLight;
        cin >> amountOfLight;
        for(int i = 0; i < amountOfLight; i++){
            float3 position, albedo;
            cin >> position >> albedo;
            sceneLights.push_back({position, albedo, 1.0});
        }
    }

    void startRendering(){
        cin >> recursionLimit >> frame.ssaaRaySqrt;
        render();
    }

    void inizializationForFloor(){
        float data_input[16];
        for (int i = 0, j = 0; i < 17; i++){
            if (i == 12){
                cin >> sceneFloorPath;
            } else {
                cin >> data_input[j++];
            }
        }
        point corners[4];
        for (int i = 0; i < 4; i++){
            corners[i] = {data_input[3 * i], data_input[3 * i + 1], data_input[3 * i + 2]};
        }
        SurfaceMaterial texture_mat = {{data_input[12], data_input[13], data_input[14]}, 0.5, data_input[15], 0.0};
        
        uint surfaceMaterialId = (materialHandler.find(texture_mat) != materialHandler.end()) ? materialHandler[texture_mat] : (materialHandler[texture_mat] = materialHandler.size());
        sceneFloor.triangle1Ind = sceneTriangles.size();
        sceneTriangles.push_back({corners[0], corners[1], corners[3], surfaceMaterialId});

        sceneFloor.triangle2Ind = sceneTriangles.size();
        sceneTriangles.push_back({corners[2], corners[1], corners[3], surfaceMaterialId});

        sceneFloor.gpuTexture = 1;
    }

    void render(){
        if(gpuUsage){
            renderOnGPU(recursionLimit);
        }else{
            renderOnCPU(recursionLimit);
        }
    }

private:
    void initializitionForRendering(uint w, uint h){
        frame.w  = w;
        frame.h = h;
        sceneFloor.gpuTexture = 0;
        sceneFloor.cpuTexture = nullptr;
    }

    cudaArray* generateFloorOnGPU() {
        FILE* file = fopen(sceneFloorPath.c_str(), "rb");
        if (!file) {
            throw runtime_error("Failed to open sceneFloor texture file!");
        }
    
        uint w, h;
        if (fread(&w, sizeof(uint), 1, file) != 1 || fread(&h, sizeof(uint), 1, file) != 1) {
            fclose(file);
            throw runtime_error("Failed to read sceneFloor texture dimensions!");
        }
    
        uint dataSize = w * h * sizeof(uint);
    
        uint* hostTextureData = (uint*)malloc(dataSize);
        if (!hostTextureData) {
            fclose(file);
            throw runtime_error("Failed to allocate memory for texture data!");
        }
    
        if (fread(hostTextureData, sizeof(uint), w * h, file) != w * h) {
            free(hostTextureData);
            fclose(file);
            throw runtime_error("Failed to read sceneFloor texture data!");
        }
    
        fclose(file);

        cudaArray* gpuArray;
        cudaChannelFormatDesc ch = cudaCreateChannelDesc(8, 8, 8, 8, cudaChannelFormatKindUnsigned);
        CSC(cudaMallocArray(&gpuArray, &ch, w, h));
    
        CSC(cudaMemcpyToArray(gpuArray, 0, 0, hostTextureData, dataSize, cudaMemcpyHostToDevice));
    
        free(hostTextureData);
    
        struct cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = gpuArray;
        
        struct cudaTextureDesc texDesc;
        memset(&texDesc, 0, sizeof(texDesc));
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.readMode = cudaReadModeNormalizedFloat;
        texDesc.normalizedCoords = 1;
    
        sceneFloor.gpuTexture = 0;
        CSC(cudaCreateTextureObject(&sceneFloor.gpuTexture, &resDesc, &texDesc, nullptr));
    
        return gpuArray;
    }

    uint* generateFloorOnCPU() {
        FILE* file = fopen(sceneFloorPath.c_str(), "rb");
        if (!file) {
            throw runtime_error("Failed to open sceneFloor texture file!");
        }
    
        uint w, h;
        if (fread(&w, sizeof(uint), 1, file) != 1 || fread(&h, sizeof(uint), 1, file) != 1) {
            fclose(file);
            throw runtime_error("Failed to read sceneFloor texture dimensions!");
        }
    
        uint dataSize = w * h * sizeof(uint);
    
        uint* cpuArray = (uint*)malloc(dataSize);
        if (!cpuArray) {
            fclose(file);
            throw runtime_error("Failed to allocate memory for sceneFloor texture on CPU!");
        }
    
        if (fread(cpuArray, sizeof(uint), w * h, file) != w * h) {
            free(cpuArray);
            fclose(file);
            throw runtime_error("Failed to read sceneFloor texture data!");
        }
    
        fclose(file);
    
        sceneFloor.w = w;
        sceneFloor.h = h;
        sceneFloor.cpuTexture = cpuArray;
        sceneFloor.gpuTexture = 0;
    
        return cpuArray;
    }

    void cleanupFloorOnGPU(){
        cudaDestroyTextureObject(sceneFloor.gpuTexture);
        sceneFloor.gpuTexture = 1;
    }

    void cleanupFloorOnCPU(){
        sceneFloor.cpuTexture = nullptr;
        sceneFloor.gpuTexture = 0;
    }

    void renderOnCPU(const uint recursionLimit = 1) {
        // Проверка параметров окна и текстуры
        if (frame.w == 0 || frame.h == 0 || sceneFloor.gpuTexture == 0) {
            throw runtime_error("Please set sceneFloor and frame parameters first!");
        }
    
        // Размеры изображения
        uint upscaledWidth = frame.w * frame.ssaaRaySqrt;
        uint upscaledHeight = frame.h * frame.ssaaRaySqrt;
    
        color* ssaaColorBuffer; // Цвета лучей - увеличенное изображение для SSAA
    
        // Загрузка материалов
        sceneMaterials.resize(materialHandler.size());
        for (pair<SurfaceMaterial, uint> it : materialHandler) {
            sceneMaterials[it.second] = it.first;
        }
    
        // Информация о параметрах рендеринга
        cout << "Start parameters\n\n"
             << frame.w << "x" << frame.h << " - Image size\n"
             << upscaledWidth << "x" << upscaledHeight << " - Rendering size\n"
             << upscaledWidth  * upscaledHeight << " - Amount of rays\n"
             << sceneTriangles.size() << " - Amount of triangle polygons\n"
             << sceneLights.size() << " - Amount of illumination\n";
    
        uint* cpuArray = generateFloorOnCPU();
    
        uint amountOfActiveRaysCapacity = 2 * upscaledWidth * upscaledHeight;
        vector<RayPayload> rayProcessingBuffer(amountOfActiveRaysCapacity);
    
        ssaaColorBuffer = new float3[upscaledHeight * upscaledWidth];
        if (!ssaaColorBuffer) {
            throw runtime_error("Allocation error for ssaaColorBuffer!");
        }
    
        frame.pixelData = new uint[frame.w * frame.h];
        if (!frame.pixelData) {
            throw runtime_error("Allocation error for pixelData!");
        }
    
        // Основной цикл рендеринга
        cout << "\nStarting frame rendering...\n\n";
        for (int curFrameNumber = 0; curFrameNumber < observer.amountOfFrames; curFrameNumber++) {
            observer.updatePos();
            cout << "---------------------------------------------------\n"
                 << "Frame " << curFrameNumber << "\n";
    
            // ⏱️ Замер общего времени кадра
            auto generalStart = chrono::high_resolution_clock::now();
    
            m3 matrixOfTransformation = observer.orientation;
            float observeDistance = observer.projectionScale;
            float3 observerCoordinates = observer.pc;
    
            uint raysInFlight = upscaledHeight * upscaledWidth;
    
            // 🕒 Замер инициализации лучей
            auto initStart = chrono::high_resolution_clock::now();
            initAntiRaysFromObserverOnCPU(
                rayProcessingBuffer.data(), ssaaColorBuffer, matrixOfTransformation,
                observerCoordinates, observeDistance, upscaledWidth , upscaledHeight
            );
            auto initEnd = chrono::high_resolution_clock::now();
            chrono::duration<float, milli> initDuration = initEnd - initStart;
            cout << "\tInitialization time: " << initDuration.count() << " ms\n";
    
            // 🕒 Замер рекурсивного трассировки
            auto startTrace = chrono::high_resolution_clock::now();
            for (int i = 0; i < recursionLimit  && raysInFlight; ++i) {
                cout << "\tCall from recursion " << i << " use " << raysInFlight << " rays\n";
    
                rayTraceOnCPU(
                    rayProcessingBuffer.data(), raysInFlight, ssaaColorBuffer, sceneMaterials.data(),
                    sceneFloor, sceneTriangles.data(), sceneTriangles.size(),
                    sceneLights.data(), sceneLights.size(),
                    upscaledWidth , upscaledHeight
                );
    
                // Потенциально размер может увеличиться вдвое
                raysInFlight <<= 1;
                raysInFlight = cleanupRaysOnCPU(rayProcessingBuffer, raysInFlight);
    
                // Перевыделение памяти при необходимости
                if (amountOfActiveRaysCapacity < (raysInFlight << 1)) {
                    amountOfActiveRaysCapacity = raysInFlight << 1;
                    rayProcessingBuffer.resize(amountOfActiveRaysCapacity);
                }
            }
            auto endTrace = chrono::high_resolution_clock::now();
            chrono::duration<float, milli> traceDuration = endTrace - startTrace;
            cout << "\tRay tracing time: " << traceDuration.count() << " ms\n";
    
            // 🕒 Замер SSAA
            auto startSSAA = chrono::high_resolution_clock::now();
            ssaaOnCPU(frame.pixelData, ssaaColorBuffer, frame.w, frame.h, frame.ssaaRaySqrt);
            auto endSSAA = chrono::high_resolution_clock::now();
            chrono::duration<float, milli> ssaaDuration = endSSAA - startSSAA;
            cout << "\tSSAA time: " << ssaaDuration.count() << " ms\n";
    
            // 🕒 Замер записи в файл
            auto startSave = chrono::high_resolution_clock::now();
            char pathToFile[256];
            sprintf(pathToFile, fileTemplate.c_str(), curFrameNumber); // Формируем путь к файлу
    
            FILE* fp = fopen(pathToFile, "wb");
            if (!fp) {
                throw runtime_error("File open error!");
            }
    
            fwrite(&frame.w, sizeof(uint), 1, fp);
            fwrite(&frame.h, sizeof(uint), 1, fp);
            fwrite(frame.pixelData, sizeof(uint), frame.w * frame.h, fp);
            fclose(fp);
            auto endSave = chrono::high_resolution_clock::now();
            chrono::duration<float, milli> saveDuration = endSave - startSave;
            cout << "\tFile save time: " << saveDuration.count() << " ms\n";
    
            // 🕒 Общее время кадра
            auto endFrame = chrono::high_resolution_clock::now();
            chrono::duration<float, milli> frameDuration = endFrame - generalStart;
            cout << "Total frame time: " << frameDuration.count() << " ms\n";
        }
    
        // Освобождение ресурсов
        delete[] ssaaColorBuffer;
        delete[] frame.pixelData;
        delete[] cpuArray;
    }
    

    void renderOnGPU(const uint recursionLimit  = 1){
        // Проверка параметров окна и текстуры
        if (frame.w == 0 || frame.h == 0 || sceneFloor.gpuTexture == 0) {
            throw runtime_error("Please set sceneFloor and frame parameters first!");
        }
    
        // Размеры изображения
        uint upscaledWidth  = frame.w * frame.ssaaRaySqrt;
        uint upscaledHeight = frame.h * frame.ssaaRaySqrt;
    
        float3* pixelDataOnGPU;
        MeshTriangle* sceneTrianglesOnGPU;
        PointLight* sceneLightsOnGPU;
        RayPayload* raysDataOnGPU;
        SurfaceMaterial* sceneMaterialsOnGPU;
    
        // Загрузка материалов
        sceneMaterials.resize(materialHandler.size());
        for (pair<SurfaceMaterial, uint> it : materialHandler) {
            sceneMaterials[it.second] = it.first;
        }
    
        // Информация о параметрах рендеринга
        cout << "Start parameters\n\n"
             << frame.w << "x" << frame.h << " - Image size\n"
             << upscaledWidth  << "x" << upscaledHeight << " - Rendering size\n"
             << upscaledWidth  * upscaledHeight << " - Amount of rays\n"
             << sceneTriangles.size() << " - Amount of triangle polygons\n"
             << sceneLights.size() << " - Amount of illumination\n";
    
        CSC(cudaMalloc((void**)&sceneTrianglesOnGPU, sceneTriangles.size() * sizeof(MeshTriangle)));
        CSC(cudaMemcpy(
            sceneTrianglesOnGPU, sceneTriangles.data(),
            sizeof(MeshTriangle) * sceneTriangles.size(),
            cudaMemcpyHostToDevice
        ));
    
        CSC(cudaMalloc((void**)&sceneLightsOnGPU, sceneLights.size() * sizeof(PointLight)));
        CSC(cudaMemcpy(
            sceneLightsOnGPU, sceneLights.data(),
            sizeof(PointLight) * sceneLights.size(),
            cudaMemcpyHostToDevice
        ));
    
        CSC(cudaMalloc((void**)&sceneMaterialsOnGPU, sceneMaterials.size() * sizeof(SurfaceMaterial)));
        CSC(cudaMemcpy(
            sceneMaterialsOnGPU, sceneMaterials.data(),
            sizeof(SurfaceMaterial) * sceneMaterials.size(),
            cudaMemcpyHostToDevice
        ));
    
        cudaArray* cpuArray = generateFloorOnGPU();
    
        CSC(cudaMalloc((void**)&frame.pixelData, frame.h * frame.w * sizeof(uint)));
        CSC(cudaMalloc((void**)&pixelDataOnGPU, upscaledWidth  * upscaledHeight * sizeof(float3)));
        uint amountOfActiveRaysCapacity = 2 * upscaledWidth  * upscaledHeight;
        CSC(cudaMalloc((void**)&raysDataOnGPU, amountOfActiveRaysCapacity * sizeof(RayPayload)));
    
        // Создание событий CUDA для замера времени
        cudaEvent_t start, stop;
        CSC(cudaEventCreate(&start));
        CSC(cudaEventCreate(&stop));
    
        // Основной цикл рендеринга
        cout << "\nStarting frame rendering...\n\n";
        for (int curFrameNumber = 0; curFrameNumber < observer.amountOfFrames; curFrameNumber++) {
            observer.updatePos();
            cout << "---------------------------------------------------\n"
                 << "Frame " << curFrameNumber << "\n";
    
            // Начало замера времени
            CSC(cudaEventRecord(start));
    
            m3 matrixOfTransformation = observer.orientation;
            float observeDistance = observer.projectionScale;
            float3 observerCoordinates = observer.pc;
    
            uint raysInFlight = upscaledHeight * upscaledWidth ;
    
            // Инициализация начальных данных
            initAntiRaysFromObserverOnGPU<<<64, 64>>>(
                raysDataOnGPU, pixelDataOnGPU, matrixOfTransformation,
                observerCoordinates, observeDistance, upscaledWidth , upscaledHeight
            );
            cudaThreadSynchronize();
            CSC(cudaGetLastError());
    
            // Рекурсивный рендеринг
            for (int i = 0; i < recursionLimit  && raysInFlight; ++i) {
                cout << "\tCall from recursion " << i << " use " << raysInFlight << " rays\n";
    
                rayTraceOnGPU<<<64, 64>>>(
                    raysDataOnGPU, raysInFlight, pixelDataOnGPU, sceneMaterialsOnGPU,
                    sceneFloor, sceneTrianglesOnGPU, sceneTriangles.size(),
                    sceneLightsOnGPU, sceneLights.size(),
                    upscaledWidth , upscaledHeight
                );
                cudaThreadSynchronize();
                CSC(cudaGetLastError());
    
                raysInFlight <<= 1;
                raysInFlight = cudaCleanRays(raysDataOnGPU, raysInFlight);
    
                if (amountOfActiveRaysCapacity < (raysInFlight << 1)) {
                    RayPayload* activeRaysOnGPU;
                    amountOfActiveRaysCapacity = raysInFlight << 1;
    
                    CSC(cudaMalloc((void**)&activeRaysOnGPU, amountOfActiveRaysCapacity * sizeof(RayPayload)));
                    CSC(cudaMemcpy(activeRaysOnGPU, raysDataOnGPU, sizeof(RayPayload) * raysInFlight, cudaMemcpyDeviceToDevice));
                    CSC(cudaFree(raysDataOnGPU));
                    raysDataOnGPU = activeRaysOnGPU;
                }
            }
    
            // Антиалиасинг
            ssaaOnGPU<<<dim3(32, 32), dim3(32, 32)>>>(
                frame.pixelData, pixelDataOnGPU, frame.w, frame.h, frame.ssaaRaySqrt
            );
            cudaThreadSynchronize();
    
            // Остановка замера времени
            CSC(cudaEventRecord(stop));
            CSC(cudaEventSynchronize(stop));
    
            float elapsedTime;
            CSC(cudaEventElapsedTime(&elapsedTime, start, stop));
            printf("Frame %d rendered in: %f ms\n", curFrameNumber, elapsedTime);
    
            // Сохранение изображения
            char pathToFile[256];
            sprintf(pathToFile, fileTemplate.c_str(), curFrameNumber);
            FILE* fp = fopen(pathToFile, "wb");
            if (!fp) {
                throw runtime_error("File open error!");
            }
    
            uint imageSize = frame.w * frame.h;
            uint* frameOnGPU = new uint[imageSize];
            CSC(cudaMemcpy(frameOnGPU, frame.pixelData, imageSize * sizeof(uint), cudaMemcpyDeviceToHost));
    
            fwrite(&frame.w, sizeof(uint), 1, fp);
            fwrite(&frame.h, sizeof(uint), 1, fp);
            fwrite(frameOnGPU, sizeof(uint), imageSize, fp);
    
            delete[] frameOnGPU;
            fclose(fp);
    
        }
    
        // Уничтожение событий CUDA
        CSC(cudaEventDestroy(start));
        CSC(cudaEventDestroy(stop));
    
        cleanupFloorOnGPU();
        CSC(cudaFreeArray(cpuArray));
        CSC(cudaFree(frame.pixelData));
        CSC(cudaFree(pixelDataOnGPU));
        CSC(cudaFree(sceneTrianglesOnGPU));
        CSC(cudaFree(sceneLightsOnGPU));
        CSC(cudaFree(sceneMaterialsOnGPU));
        CSC(cudaFree(raysDataOnGPU));
    }

private:
    struct FrameBuffer {
        uint w;
        uint h;
        uint ssaaRaySqrt;
        uint* pixelData;
    };

    vector<MeshTriangle> sceneTriangles;
    vector<PointLight> sceneLights;
    vector<SurfaceMaterial> sceneMaterials;
    Texture sceneFloor;

    bool gpuUsage;

    Observer& observer;
    FrameBuffer frame;

    string fileTemplate;
    string sceneFloorPath;

    int recursionLimit ;
};


#endif