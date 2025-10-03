#ifndef __CAMERA_CUH__
#define __CAMERA_CUH__

#include "common_types.cuh"

#include <cstdio>
#include <stdexcept>
#include <math.h>

class Observer{
public:
    Observer(uint frames, float angle) 
    : deltaTime(2.0 * M_PI / frames), 
      t(-2.0 * M_PI / frames),
      amountOfFrames(frames),
      projectionScale(1.0 / tan(angle * M_PI / 360.0))
    {}
    
    void readAdditionalParameters() {
        float numbers[20];
        for (int i = 0; i < 20; i++){
            cin >> numbers[i];
        }
        
        rc0 = numbers[0];
        zc0 = numbers[1];
        fc0 = numbers[2];
        Acr = numbers[3];
        Acz = numbers[4];
        wcr = numbers[5];
        wcz = numbers[6];
        wcf = numbers[7];
        pcr = numbers[8];
        pcz = numbers[9];

        rn0 = numbers[10];
        zn0 = numbers[11];
        fn0 = numbers[12];
        Anr = numbers[13];
        Anz = numbers[14];
        wnr = numbers[15];
        wnz = numbers[16];
        wnf = numbers[17];
        pnr = numbers[18];
        pnz = numbers[19];
    }

public:
    void updatePos(){
        t += deltaTime;
        rn = rn0 + Anr*sin(wnr*t + pnr);
        zn = zn0 + Anz*sin(wnz*t + pnz);
        fn = fn0 + wnf*t;
        pn = make_float3(rn * cos(fn), rn * sin(fn), zn);

        rc = rc0 + Acr*sin(wcr*t + pcr);
        zc = zc0 + Acz*sin(wcz*t + pcz);
        fc = fc0 + wcf*t;
        pc = make_float3(rc * cos(fc), rc * sin(fc), zc);

        vectorZ = normalization(pn - pc);
        vectorX = normalization(crossProduct(vectorZ, make_float3(0.0, 0.0, 1.0)));
        vectorY = -normalization(crossProduct(vectorX, vectorZ));

        orientation = {vectorX, vectorY, vectorZ};
        return;
    }

public:
    uint amountOfFrames;
    float projectionScale;
    m3 orientation;
    float3 pc;

private:
    float deltaTime;
    float t;

    float rc0, zc0, fc0, Acr, Acz, wcr, wcz, wcf, pcr, pcz;
    float rc, zc, fc;

    float rn0, zn0, fn0, Anr, Anz, wnr, wnz, wnf, pnr, pnz;
    float rn, zn, fn;

    float3 pn, vectorX, vectorY, vectorZ;
};


#endif