#ifndef __COMMON_TYPES_CUH__
#define __COMMON_TYPES_CUH__

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector_types.h>

#define CSC(call)                                                   \
do {                                                                \
    cudaError_t res = call;                                         \
    if (res != cudaSuccess) {                                       \
        fprintf(stderr, "ERROR in %s:%d. Message: %s\n",            \
                __FILE__, __LINE__, cudaGetErrorString(res));       \
        exit(0);                                                    \
    }                                                               \
} while(0)

#define __all__ __host__ __device__

using namespace std;

typedef unsigned int uint;

using color = float3;

__all__ bool operator==(const float3& l, const float3& r) {
    return l.x == r.x && l.y == r.y && l.z == r.z;
}

__all__ bool operator!=(const float3& l, const float3& r) {
    return !(l == r);
}

struct SurfaceMaterial {
    color albedo; // Основной цвет материала
    float roughness; // Коэффициент шероховатости поверхности
    float reflectivity; // Коэффициент отражения
    float ior; // Показатель преломления (Index of Refraction)

    __all__ bool operator==(const SurfaceMaterial& other) const {
        return albedo == other.albedo &&
               roughness == other.roughness &&
               reflectivity == other.reflectivity &&
               ior == other.ior;
    }

    __all__ bool operator!=(const SurfaceMaterial& other) const {
        return !(*this == other);
    }
};

namespace std {
    template <>
    struct hash<float3> {
        size_t operator()(const float3& vec) const {
            hash<float> float_hasher;
            size_t h1 = float_hasher(vec.x);
            size_t h2 = float_hasher(vec.y);
            size_t h3 = float_hasher(vec.z);

            return (h1 ^ (h2 << 1)) ^ (h3 << 2);
        }
    };
}

namespace std {
    template <>
    struct hash<SurfaceMaterial > {
        size_t operator()(const SurfaceMaterial & mat) const {
            hash<float3> float3_hasher;
            hash<float> float_hasher;

            size_t h1 = float3_hasher(mat.albedo);
            size_t h2 = float_hasher(mat.roughness);
            size_t h3 = float_hasher(mat.ior);
            size_t h4 = float_hasher(mat.reflectivity);

            return (((h1 ^ (h2 << 1)) >> 1) ^ (h3 << 1)) ^ (h4 << 1);
        }
    };
}

unordered_map<SurfaceMaterial , uint> materialHandler;

using row = float3;

struct m3 {
    row a1, a2, a3;
};

using point = float3;

struct Ray {
    point origin; // Начальная точка луча
    float3 direction; // Направление луча (нормализованный вектор)
};

struct PointLight {
    point position;
    color albedo;
    float radiationIntensity;
};

struct RayPayload {
    Ray rayData; 
    float radiationIntensity;
    uint pixelX;
    uint pixelY;
};

struct Texture{
    uint triangle1Ind;
    uint triangle2Ind;
    cudaTextureObject_t gpuTexture;
    uint* cpuTexture;
    uint w;
    uint h;
};

istream& operator>>(istream& is, float3& vec) {
    is >> vec.x >> vec.y >> vec.z;
    return is;
}

ostream& operator<<(ostream& os, const float3& vec) {
    os << "(" << vec.x << ", " << vec.y << ", " << vec.z << ")";
    return os;
}

__all__ float3 operator+(const float3& l, const float3& r) {
    return make_float3(l.x + r.x, l.y + r.y, l.z + r.z);
}

__all__ float3& operator+=(float3& l, const float3& r) {
    l.x += r.x;
    l.y += r.y;
    l.z += r.z;
    return l;
}

__all__ float3 operator-(const float3& l, const float3& r) {
    return make_float3(l.x - r.x, l.y - r.y, l.z - r.z);
}

__all__ float3& operator-=(float3& l, const float3& r) {
    l.x -= r.x;
    l.y -= r.y;
    l.z -= r.z;
    return l;
}

__all__ float3 operator-(const float3& vec) {
    return make_float3(-vec.x, -vec.y, -vec.z);
}

__all__ float3 operator*(const float3& l, float r) {
    return make_float3(l.x * r, l.y * r, l.z * r);
}

__all__ float3& operator*=(float3& l, float r) {
    l.x *= r;
    l.y *= r;
    l.z *= r;
    return l;
}

__all__ float3 operator*(const float3& l, const float3& r) {
    return make_float3(l.x * r.x, l.y * r.y, l.z * r.z);
}

__all__ float3& operator*=(float3& l, const float3& r) {
    l.x *= r.x;
    l.y *= r.y;
    l.z *= r.z;
    return l;
}

__all__ float3 operator/(const float3& l, float r) {
    return make_float3(l.x / r, l.y / r, l.z / r);
}

__all__ float3& operator/=(float3& l, float r) {
    l.x /= r;
    l.y /= r;
    l.z /= r;
    return l;
}

__all__ float dotProduct(const float3& l, const float3& r) {
    return l.x * r.x + l.y * r.y + l.z * r.z;
}
__all__ float length(const float3& v) {
    return sqrtf(dotProduct(v, v));
}

__all__ int sign(const float l){
    return (l > 0) - (l < 0);
}

__all__ float3 normalization(const float3& v) {
    float len = length(v);
    return (len > 0.0f) ? make_float3(v.x / len, v.y / len, v.z / len) : make_float3(0.0f, 0.0f, 0.0f);
}

__all__ float3 crossProduct(const float3& l, const float3& r) {
    return make_float3(
        l.y * r.z - l.z * r.y,
        l.z * r.x - l.x * r.z,
        l.x * r.y - l.y * r.x
    );
}

__all__ float3 matrixVectorMult(const m3& l, const float3& r) {
    return make_float3(
        l.a1.x * r.x + l.a2.x * r.y + l.a3.x * r.z,
        l.a1.y * r.x + l.a2.y * r.y + l.a3.y * r.z,
        l.a1.z * r.x + l.a2.z * r.y + l.a3.z * r.z
    );
}

__all__ inline uint8_t floatToByte(float channel) {
    return static_cast<uint>(roundf(255.0f * fminf(fmaxf(channel, 0.0f), 1.0f)));
}

__all__ inline uint float3ToUint(const color& albedo) {
    return (floatToByte(albedo.x) << 0) |  // r
           (floatToByte(albedo.y) << 8) |  // g
           (floatToByte(albedo.z) << 16);  // b
}

__all__ inline float extractChannel(const uint albedo, int shift) {
    return ((albedo >> shift) & 255) / 255.0f;
}

__all__ inline float3 uintToFloat3(const uint albedo) {
    return make_float3(
        extractChannel(albedo, 0),   // r
        extractChannel(albedo, 8),   // g
        extractChannel(albedo, 16)   // b
    );
}

__all__ inline float clampChannel(float value) {
    return fminf(fmaxf(value, 0.0f), 1.0f);
}

__all__ inline float3 clampColorOfPixel(const float3& pixel) {
    return make_float3(
        clampChannel(pixel.x),
        clampChannel(pixel.y),
        clampChannel(pixel.z)
    );
}

__device__ inline void atomicAdd(float3* address, const float3& val) {
    float* ptr = reinterpret_cast<float*>(address);
    const float* val_ptr = reinterpret_cast<const float*>(&val);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        atomicAdd(ptr + i, val_ptr[i]);
    }
}

using point = float3;

struct MeshTriangle{
    point A, B, C;
    uint materialId;

    __all__ MeshTriangle translated(const float3& center) const {
        return MeshTriangle{
            A + center,
            B + center,
            C + center,
            materialId
        };
    }
};

__all__ float3 calculateNormaltoTrinagle(const MeshTriangle& trig){
    return normalization(crossProduct(trig.C - trig.A, trig.B - trig.A));
}

#endif