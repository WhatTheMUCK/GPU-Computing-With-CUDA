#ifndef __RAY_CUH__
#define __RAY_CUH__

#include <vector>
#include <algorithm>
#include <vector>

#define COMPUTE_SHARED_MEM_OFFSET(n) ((n) >> 16u + (n) >> (4u << 1))

using namespace std;

#define EPS 3e-6

struct HitRecord {
    float distance;
    uint triangleId;
};

__all__ float calculateTriangleIntersection(const Ray& rayData, const MeshTriangle& curTriangle){
    float3 edge1 = curTriangle.B - curTriangle.A;
    float3 edge2 = curTriangle.C - curTriangle.A;
    point perpendicularVector = crossProduct(rayData.direction, edge2);
    float determinant = dotProduct(perpendicularVector, edge1);

    if (fabs(determinant) < EPS){
        return -1.0f;
    }

    float3 distanceVector = rayData.origin - curTriangle.A;

    float barycentricU = dotProduct(perpendicularVector, distanceVector) / determinant;

    if(barycentricU < 0.0f || barycentricU > 1.0f){
        return -1.0f;
    }

    float3 perpendicularVector2 = crossProduct(distanceVector, edge1);

    float barycentricV = dotProduct(perpendicularVector2, rayData.direction) / determinant;

    if(barycentricV >= 0.0f && barycentricV + barycentricU <= 1.0){
        return dotProduct(perpendicularVector2, edge2) / determinant;
    }

    return -1.0f;
}

__all__ bool findNearestTriangleIntersection(HitRecord & intersectionRecord, const Ray& rayData, const MeshTriangle* sceneTriangles, uint triangleCount){
    intersectionRecord.distance = 1e+32;
    intersectionRecord.triangleId = triangleCount;

    for(int pixelX = 0; pixelX < triangleCount; ++pixelX){
        MeshTriangle curTriangle = sceneTriangles[pixelX];

		float intersectionDistance = calculateTriangleIntersection(rayData, curTriangle);

		if(intersectionDistance >= EPS && intersectionDistance < intersectionRecord.distance){
			intersectionRecord.distance = intersectionDistance;
			intersectionRecord.triangleId = pixelX;
        }
    }

    return intersectionRecord.triangleId < triangleCount;
}

__all__ float3 calculateRadiationLosses(
    const Ray& rayData, const SurfaceMaterial* materialList, const MeshTriangle* sceneTriangles,
    uint triangleCount, uint ignoredTriangleId, float targetDistance
){
    float3 radiationIntensity = {1.0, 1.0, 1.0};
    for(int pixelX = 0; pixelX < triangleCount; ++pixelX){
        MeshTriangle currentTriangle = sceneTriangles[pixelX];

		float intersectionDistance = calculateTriangleIntersection(rayData, currentTriangle);

		if(intersectionDistance >= EPS && intersectionDistance < targetDistance && pixelX != ignoredTriangleId){
            SurfaceMaterial intersectedMaterial = materialList[currentTriangle.materialId];

            radiationIntensity *= intersectedMaterial.albedo;
            radiationIntensity *= intersectedMaterial.ior;
        }
    }

    return radiationIntensity;
}

__all__ float3 calculateReflection(const float3& incomingDirection, const float3& surfaceNormal){
    float3 reflectionVector = surfaceNormal;
    reflectionVector *= 2.0f * dotProduct(surfaceNormal, incomingDirection);

    return incomingDirection - reflectionVector;
}

__all__ float3 adjustNormalDirection(const float3& incomingDirection, const float3& surfaceNormal){
    return dotProduct(incomingDirection, surfaceNormal) > 0.0f ? -surfaceNormal : surfaceNormal;
}

__all__ bool isTexturedTriangle(const Texture& sceneFloor, uint triangleId){
    return (triangleId == sceneFloor.triangle1Ind) || (triangleId == sceneFloor.triangle2Ind);
}

template<uint Backend>
float3 getTextureIntersectionColor(Ray& rayData, const Texture& sceneFloor, const MeshTriangle* triangleArray);


template<>
__device__
float3 getTextureIntersectionColor</*GPU:*/1>(Ray& rayData, const Texture& sceneFloor, const MeshTriangle* triangleArray){
    MeshTriangle triangleOfFloor = triangleArray[sceneFloor.triangle1Ind];

    float3 edge1 = triangleOfFloor.B - triangleOfFloor.A;
    float3 edge2 = triangleOfFloor.C - triangleOfFloor.A;
    float3 perpendicularVector = crossProduct(rayData.direction, edge2);
    float determinant = dotProduct(perpendicularVector, edge1);

    float3 distanceVector = rayData.origin - triangleOfFloor.A;
    float3 perpendicularVector2 = crossProduct(distanceVector, edge1);

    float barycentricU = dotProduct(perpendicularVector, distanceVector) / determinant;
    float barycentricV = dotProduct(perpendicularVector2, rayData.direction) / determinant;

    float4 textureSample = tex2D<float4>(sceneFloor.gpuTexture, barycentricV, barycentricU);
    return {textureSample.x, textureSample.y, textureSample.z};
}

template<>
__host__ __device__
float3 getTextureIntersectionColor</*CPU:*/0>(Ray& rayData, const Texture& sceneFloor, const MeshTriangle* triangleArray){
    MeshTriangle triangleOfFloor = triangleArray[sceneFloor.triangle1Ind];

    float3 edge1 = triangleOfFloor.B - triangleOfFloor.A;
    float3 edge2 = triangleOfFloor.C - triangleOfFloor.A;
    float3 perpendicularVector = crossProduct(rayData.direction, edge2);
    float determinant = dotProduct(perpendicularVector, edge1);

    float3 distanceVector = rayData.origin - triangleOfFloor.A;
    float3 perpendicularVector2 = crossProduct(distanceVector, edge1);

    float barycentricU = dotProduct(perpendicularVector, distanceVector) / determinant;
    float barycentricV = dotProduct(perpendicularVector2, rayData.direction) / determinant;

    uint textureX = sceneFloor.w * barycentricV;
    uint textureY = sceneFloor.h * barycentricU;

    return uintToFloat3(sceneFloor.cpuTexture[textureY*sceneFloor.w + textureX]);
}

__all__ bool isLightSourceOnDarkSide(const float3& lightDirection, const float3& surfaceNormal){
    return dotProduct(lightDirection, surfaceNormal) < EPS;
}

__all__ float3 phongShading(
    const float3& surfaceNormal, const float3& rayToObserver, const float3& lightDirection,
    const PointLight& lightSource, const SurfaceMaterial materialProperties, const float3& radiocityFactor
){
    float phongCoefficient = materialProperties.roughness * dotProduct(surfaceNormal, lightDirection);
    phongCoefficient += materialProperties.reflectivity * max(0.0, powf(dotProduct(calculateReflection(-lightDirection, surfaceNormal), rayToObserver), 64));

    float3 surfaceColor = lightSource.albedo * materialProperties.albedo * radiocityFactor;

    return surfaceColor * lightSource.radiationIntensity * phongCoefficient;
}

template<uint Backend>
void atomicAddFloat3(float3* address, const float3& value);

template<>
__device__
void atomicAddFloat3</*GPU:*/1>(float3* address, const float3& value){
    atomicAdd(&address->x, value.x);
    atomicAdd(&address->y, value.y);
    atomicAdd(&address->z, value.z);
}

template<>
__host__ __device__
void atomicAddFloat3</*CPU:*/0>(float3* address, const float3& value){
    *address += value;
}

template<uint Backend>
__all__ void rayTrace(
    uint startIndex, uint indexStep,
    RayPayload* rayInfoArray, uint activeRayCount,
    float3* image, SurfaceMaterial * materialList, Texture sceneFloor,
    MeshTriangle* sceneTriangles, uint triangleCount,
    PointLight* lightSources, uint lightSourceCount,
    uint w, uint h
){
    for(int rayIndex = startIndex; rayIndex < activeRayCount; rayIndex += indexStep){
        RayPayload& currentRayInfo = rayInfoArray[rayIndex];

        HitRecord  intersectionData;

        if(!findNearestTriangleIntersection(intersectionData, currentRayInfo.rayData, sceneTriangles, triangleCount)){
            rayInfoArray[rayIndex].radiationIntensity = 0.0f;
            rayInfoArray[activeRayCount + rayIndex].radiationIntensity = 0.0f;
            continue;
        }

        float3 surfaceNormal;
        SurfaceMaterial materialProperties;
        {
            uint triangleId = intersectionData.triangleId;
            MeshTriangle intersectedTriangle = sceneTriangles[intersectionData.triangleId];

            surfaceNormal = adjustNormalDirection(currentRayInfo.rayData.direction, calculateNormaltoTrinagle(intersectedTriangle));
            materialProperties = materialList[intersectedTriangle.materialId];
            if(isTexturedTriangle(sceneFloor, triangleId)){
                materialProperties.albedo *= getTextureIntersectionColor<Backend>(currentRayInfo.rayData, sceneFloor, sceneTriangles);
            }
        }

        float3 intersectionPosition = currentRayInfo.rayData.origin + currentRayInfo.rayData.direction*intersectionData.distance;

        float3 totalLightContribution = make_float3(0.0, 0.0, 0.0);

        for(int lightIndex = 0; lightIndex < lightSourceCount; lightIndex++){
            PointLight currentLightSource = lightSources[lightIndex];
            float3 directionToLight = currentLightSource.position - intersectionPosition;
            Ray rayToLightSource = Ray{intersectionPosition, normalization(directionToLight)};

            if(isLightSourceOnDarkSide(rayToLightSource.direction, surfaceNormal)){
                continue;
            }

            {
                float3 lightLoss = calculateRadiationLosses(
                    rayToLightSource, materialList, sceneTriangles, triangleCount, intersectionData.triangleId, length(directionToLight)
                );

                totalLightContribution += phongShading(
                    surfaceNormal, -currentRayInfo.rayData.direction, rayToLightSource.direction, currentLightSource, materialProperties, lightLoss
                );
            }
        }

        totalLightContribution *= currentRayInfo.radiationIntensity;

        atomicAddFloat3<Backend>(&image[currentRayInfo.pixelY * w + currentRayInfo.pixelX], totalLightContribution);
        {
            RayPayload reflectedRay = currentRayInfo;
            reflectedRay.radiationIntensity *= materialProperties.reflectivity;
            reflectedRay.rayData.origin = intersectionPosition;
            reflectedRay.rayData.direction = normalization(calculateReflection(currentRayInfo.rayData.direction, surfaceNormal));


            currentRayInfo.rayData.origin = intersectionPosition;
            currentRayInfo.radiationIntensity *= materialProperties.ior;

            rayInfoArray[rayIndex] = currentRayInfo;
            rayInfoArray[activeRayCount + rayIndex] = reflectedRay;
        }
    }
}

__global__
void rayTraceOnGPU(
    RayPayload* rayInfoArray, uint activeRayCount,
    color* image, SurfaceMaterial * materialList, Texture sceneFloor,
    MeshTriangle* sceneTriangles, uint triangleCount,
    PointLight* lightSources, uint lightSourceCount,
    uint w, uint h
){
    uint threadStep  = blockDim.x * gridDim.x;
    uint threadStart  = threadIdx.x + blockIdx.x*blockDim.x;

    rayTrace</*GPU:*/1>(
        threadStart , threadStep ,
        rayInfoArray, activeRayCount, image, materialList, sceneFloor,
        sceneTriangles, triangleCount, lightSources,
        lightSourceCount, w, h
    );
}

__host__
void rayTraceOnCPU(
    RayPayload* rayInfoArray, uint activeRayCount,
    color* image, SurfaceMaterial * materialList, Texture sceneFloor,
    MeshTriangle* sceneTriangles, uint triangleCount,
    PointLight* lightSources, uint lightSourceCount,
    uint w, uint h
){
    rayTrace</*CPU:*/0>(
        0, 1,
        rayInfoArray, activeRayCount, image, materialList, sceneFloor,
        sceneTriangles, triangleCount, lightSources,
        lightSourceCount, w, h
    );
}

__all__ void rayTrace(
    uint startIndex, uint indexStep,
    RayPayload* rayInfoArray, color* image, m3 transformMatrix,
    float3 observerCoordinates, float depth, uint w, uint h
){
    uint activeRayCount = w * h;

    float pixelStepWidth = 2.0 / (w - 1.0);
    float pixelStepHeight = 2.0 / (h - 1.0);
    float aspectRatio = static_cast<float>(h) / static_cast<float>(w);

    for(int rayIndex = startIndex; rayIndex < activeRayCount; rayIndex += indexStep){
        uint pixelX = rayIndex % w;
        uint pixelY = rayIndex / w;

        RayPayload currentRay;

        currentRay.pixelX = pixelX; currentRay.pixelY = pixelY;
        currentRay.radiationIntensity = 1.0;
        currentRay.rayData.origin = observerCoordinates;

        float3 pixelLocalCoordinates  = {-1.0f + pixelStepWidth * pixelX, (-1.0f + pixelStepHeight * pixelY) * aspectRatio, depth};

        currentRay.rayData.direction = normalization(matrixVectorMult(transformMatrix, pixelLocalCoordinates ));

        rayInfoArray[rayIndex] = currentRay;
        image[rayIndex] = {0.0, 0.0, 0.0}; // BLACK
    }
}

__global__ void initAntiRaysFromObserverOnGPU(
    RayPayload* rayInfoArray, color* image, m3 transformMatrix,
    float3 observerCoordinates, float depth, uint w, uint h
){
    uint threadStep = blockDim.x * gridDim.x;
    uint threadStart = threadIdx.x + blockIdx.x*blockDim.x;

    rayTrace(
        threadStart, threadStep,
        rayInfoArray, image, transformMatrix,
        observerCoordinates, depth, w, h
    );
}

__host__ void initAntiRaysFromObserverOnCPU(
        RayPayload* rayInfoArray, color* image, m3 transformMatrix,
        float3 observerCoordinates, float depth, uint w, uint h
){
    rayTrace(
        0, 1,
        rayInfoArray, image, transformMatrix,
        observerCoordinates, depth, w, h
    );
}

__global__ void ssaaOnGPU(uint* pixelData, const float3* image, uint w, uint h, uint ssaaRaySqrt){
    int32_t globalThreadX = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t globalThreadY  = blockIdx.y * blockDim.y + threadIdx.y;

    uint threadStepX = blockDim.x * gridDim.x;
    uint threadStepY = blockDim.y * gridDim.y;

    uint highResWidth = w * ssaaRaySqrt;

    for(int pixelX = globalThreadX; pixelX < h; pixelX += threadStepX){
        for(int pixelY = globalThreadY ; pixelY < w; pixelY += threadStepY){

            uint startY = pixelX * ssaaRaySqrt;
            uint startX = pixelY * ssaaRaySqrt;

            color averageColor = make_float3(0.0, 0.0, 0.0);

            for(int sampleY = startY; sampleY < startY + ssaaRaySqrt; ++sampleY){
                for(int sampleX = startX; sampleX < startX + ssaaRaySqrt; ++sampleX){
                    averageColor += image[sampleY*highResWidth + sampleX];
                }
            }
            averageColor /= static_cast<float>(ssaaRaySqrt*ssaaRaySqrt);

            pixelData[pixelX*w + pixelY] = float3ToUint(clampColorOfPixel(averageColor));
        }
    }
}

__host__ void ssaaOnCPU(uint* pixelData, const float3* image, uint w, uint h, uint ssaaRaySqrt){
    uint highResWidth = w * ssaaRaySqrt;

    for(int pixelX = 0; pixelX < h; ++pixelX){
        for(int pixelY = 0; pixelY < w; ++pixelY){
            uint startY = pixelX * ssaaRaySqrt;
            uint startX = pixelY * ssaaRaySqrt;

            color averageColor = make_float3(0.0, 0.0, 0.0);

            for(int sampleY = startY; sampleY < startY + ssaaRaySqrt; ++sampleY){
                for(int sampleX = startX; sampleX < startX + ssaaRaySqrt; ++sampleX){
                    averageColor += image[sampleY*highResWidth + sampleX];
                }
            }
            averageColor /= static_cast<float>(ssaaRaySqrt*ssaaRaySqrt);

            pixelData[pixelX*w + pixelY] = float3ToUint(clampColorOfPixel(averageColor));
        }
    }
}

__global__ void computeBinaryClassification(uint* outputBins, const RayPayload* data, const uint dataSize, float threshold){
    uint globalThreadIndex = blockDim.x * gridDim.x;
    uint totalThreads = threadIdx.x + blockIdx.x*blockDim.x;

    for(int pixelX = totalThreads; pixelX < dataSize; pixelX += globalThreadIndex){
        outputBins[pixelX] = data[pixelX].radiationIntensity < threshold ? 0 : 1;
    }
}

__device__ void blockScan(const uint threadId, uint* data, uint* sharedTemp, const uint blockSize){
    uint indexA = threadId, indexB = threadId + (blockSize >> 1);

    uint bankOffsetA = COMPUTE_SHARED_MEM_OFFSET(indexA);
    uint bankOffsetB = COMPUTE_SHARED_MEM_OFFSET(indexB);
    uint stride = 1;

    sharedTemp[indexA + bankOffsetA] = data[indexA];
    sharedTemp[indexB + bankOffsetB] = data[indexB];

    for(int step = blockSize >> 1; step > 0; step >>= 1, stride <<= 1){
        __syncthreads();

        if(threadId < step){
            uint indexLeft = stride*((threadId << 1) + 1) - 1;
            uint indexRight = stride*((threadId << 1) + 2) - 1;

            indexLeft += COMPUTE_SHARED_MEM_OFFSET(indexLeft);
            indexRight += COMPUTE_SHARED_MEM_OFFSET(indexRight);

            sharedTemp[indexRight] += sharedTemp[indexLeft];
        }
    }

    if(!threadId){
        sharedTemp[blockSize - 1 + COMPUTE_SHARED_MEM_OFFSET(blockSize - 1)] = 0; // set last elem zeros(first globalThreadIndex of descent)
    }

    stride >>= 1;
    for(int step = 1; step < blockSize; step <<= 1, stride >>= 1){
        __syncthreads(); 
        if(threadId < step){
            uint indexLeft = stride*((threadId << 1) + 1) - 1;
            uint indexRight = stride*((threadId << 1) + 2) - 1;

            indexLeft += COMPUTE_SHARED_MEM_OFFSET(indexLeft);
            indexRight += COMPUTE_SHARED_MEM_OFFSET(indexRight);

            uint temp = sharedTemp[indexLeft];
            sharedTemp[indexLeft] = sharedTemp[indexRight];
            sharedTemp[indexRight] += temp;
        }
    }

    __syncthreads();
    data[indexA] += sharedTemp[indexA + bankOffsetA];
    data[indexB] += sharedTemp[indexB + bankOffsetB];
}

__global__
void scanStep(uint* inputData, const uint blockSize){
    __shared__ uint sharedTemp[1024u];

    const uint localThreadId = threadIdx.x;
    const uint blockOffset = blockIdx.x * 1024u;
    const uint totalThreads = 1024u * gridDim.x;

    for(int stride = blockOffset; stride < blockSize; stride += totalThreads){
        blockScan(localThreadId, &inputData[stride], sharedTemp, 1024u);
    }
}

__global__ void addBlockSums(uint* data, const uint* blockSums, const uint totalBlockSums){
    uint totalThreads = blockIdx.x + 1;
    uint globalThreadIndex = gridDim.x;
    uint threadId = threadIdx.x;

    for(int pixelX = totalThreads; pixelX < totalBlockSums; pixelX += globalThreadIndex){
        uint add = blockSums[pixelX - 1];
        data[pixelX*1024u + threadId + threadId] += add; // no memory conflicts here
        data[pixelX*1024u + threadId + threadId + 1] += add; // no memory conflicts here
    }
}

__global__ void sortByBins(
    RayPayload* sortedRays, const RayPayload* originalRays,
    const uint* outputBins, const uint* blockSums,
    const uint blockSize
){
    int32_t threadIndex = blockDim.x * blockIdx.x + threadIdx.x;
    int32_t totalThreads = blockDim.x * gridDim.x;

    for(int32_t rayIndex = threadIndex; rayIndex < blockSize; rayIndex += totalThreads){
        if(outputBins[rayIndex]){
            sortedRays[blockSums[rayIndex] - 1] = originalRays[rayIndex];
        }
    }
}

uint computeOffset(uint blockSize, const uint alignmentBase){
    if(blockSize % alignmentBase){
        blockSize -= (blockSize % alignmentBase);
        blockSize += alignmentBase;
    }
    return blockSize;
}

void scan(uint* deviceData, const uint blockSize){
    uint blockCount = blockSize / 1024u;
    uint launchBlockCount  = blockCount > 1024u ? 1024u : blockCount;

    scanStep<<<launchBlockCount , 512u>>>(deviceData, blockSize);
    CSC(cudaGetLastError());
    cudaThreadSynchronize();

    if(blockCount == 1){
        return;
    }

    uint* blockSums  = nullptr;
    uint alignedBlockSize = computeOffset(blockCount, 1024u);
    CSC(cudaMalloc((void**)&blockSums, alignedBlockSize*sizeof(uint)));

    CSC(cudaMemcpy2D(
        blockSums ,
        sizeof(uint),
        deviceData + (1024u - 1), 
        1024u * sizeof(uint), 
        sizeof(uint), blockCount,
        cudaMemcpyDeviceToDevice
    ));

    scan(blockSums, alignedBlockSize);

    addBlockSums<<<launchBlockCount, 512u>>>(deviceData, blockSums, blockCount);
    CSC(cudaGetLastError()); 

    CSC(cudaFree(blockSums ));
}

uint cudaCleanRays(RayPayload* deviceRays, const uint blockSize, const float threshold = 0.005){
    if(!blockSize){
        return 0;
    }

    uint validRayCount = 0;

    uint* deviceBins;
    uint* devicePrefixSums;
    RayPayload* deviceRayCopy;

    uint alignedDataSize = computeOffset(blockSize, 1024u);

    CSC(cudaMalloc(
        (void**)&deviceBins,
        blockSize*sizeof(uint))
    );
    CSC(cudaMalloc(
        (void**)&devicePrefixSums,
        alignedDataSize*sizeof(uint))
    );
    CSC(cudaMalloc(
        (void**)&deviceRayCopy,
        blockSize*sizeof(RayPayload))
    );

    CSC(cudaMemset(deviceBins, 0, blockSize*sizeof(uint)));

    computeBinaryClassification<<<1024u, 512u>>>(deviceBins, deviceRays, blockSize, threshold);
    CSC(cudaGetLastError());
    cudaThreadSynchronize();

    CSC(cudaMemcpy(devicePrefixSums, deviceBins, sizeof(int32_t)*blockSize, cudaMemcpyDeviceToDevice));

    scan(devicePrefixSums, alignedDataSize);

    CSC(cudaMemcpy(&validRayCount, devicePrefixSums + (blockSize - 1), sizeof(int32_t), cudaMemcpyDeviceToHost));

    CSC(cudaMemcpy(deviceRayCopy, deviceRays, sizeof(RayPayload)*blockSize, cudaMemcpyDeviceToDevice));
    sortByBins<<<1024u, 512u>>>(deviceRays, deviceRayCopy, deviceBins, devicePrefixSums, blockSize);
    CSC(cudaGetLastError()); 

    CSC(cudaFree(deviceBins));
    CSC(cudaFree(devicePrefixSums));
    CSC(cudaFree(deviceRayCopy));

    return validRayCount;
}

// for backward sorting
bool operator<(const RayPayload& lhs, const RayPayload& rhs){
    return lhs.radiationIntensity > rhs.radiationIntensity;
}

uint cleanupRaysOnCPU(vector<RayPayload>& sortedRays, const uint blockSize, const float threshold = 0.005){
    sort(sortedRays.begin(), sortedRays.end());

    for(int pixelX = 0; pixelX < blockSize; ++pixelX){
        if(sortedRays[pixelX].radiationIntensity < threshold){
            return pixelX + 1;
        }
    }

    return blockSize;
}

#endif