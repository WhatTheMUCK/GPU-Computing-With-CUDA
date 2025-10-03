#ifndef __CONSTRUCTOR_CUH__
#define __CONSTRUCTOR_CUH__

#include "common_types.cuh"

#include <iostream>
#include <math.h>
#include <string>
#include <vector>


using namespace std;

#ifndef M_PI
    #define M_PI 3.14159265358979323846
#endif

#define LED_BASE_RADIUS 0.015f               // Радиус диода
#define LED_COLOR make_float3(1.0f, 1.0f, 1.0f) // Цвет энергии диода
#define LED_POWER 0.75f          // Мощность энергии диода
#define MATERIAL_LED {make_float3(1.0f, 1.0f, 1.0f), 1.0f, 1.0f, 0.0f} // Материал диода

#define ADJUSTMENT_FACTOR 0.9995f

#define EDGE_WIDTH 1.5f           // Коэффициент ширины ребра
#define MATERIAL_EDGE {make_float3(0.051f, 0.106f, 0.165f), 0.0f, 0.0f, 0.0f} // Материал ребра

class Constructor{
public:
    virtual void initializeFigure() = 0;

    virtual void readData() {
        float numbers[10];
        for (int i = 0; i < 10; i++) {
            cin >> numbers[i];
        }
        center = {numbers[0], numbers[1], numbers[2]};
        float3 color = {numbers[3], numbers[4], numbers[5]};
        objectRadius = numbers[6];
        faceMaterial = {color, 0.5f, numbers[7], numbers[8]};
        ledsPerLine = numbers[9];

        ledRadius *= objectRadius;
        xScaleFactor = ledRadius * EDGE_WIDTH;

        initializeFigure();
    }

    void assembleObject(vector<MeshTriangle>& geometryBuffer, vector<PointLight>& illumination) const{
        splitEdgesToTriangles(geometryBuffer);
        splitFacesToTriangles(geometryBuffer);
        illumination.push_back({center, LED_COLOR, LED_POWER});
    }

protected:

    void calculateAngleBetweenEdges() {
        int numberOfEdgesOfThePolygon = faces[0].size();
        if (numberOfEdgesOfThePolygon > 2) {
            angleBetweenFaces = (numberOfEdgesOfThePolygon - 2.0f) / numberOfEdgesOfThePolygon * M_PI;
        } else {
            throw invalid_argument("Number of faces must be greater than 2.");
        }
    }

    virtual void populateVertices() = 0;

    void prepareGeometry(){
        populateVertices();
        for(point& p : vertices)
            p *= objectRadius;
    }

    virtual void calculateSquareOfFace() = 0;

    void splitFacesToTriangles(vector<MeshTriangle>& geometryBuffer) const {
        uint faceMaterialId = (materialHandler.find(faceMaterial) != materialHandler.end()) ? materialHandler[faceMaterial] : (materialHandler[faceMaterial] = materialHandler.size());

        for(const vector<uint>& curFace : faces){
            float3 offset = {0.0, 0.0, 0.0};
            for(const uint& vertexInd : curFace)
                offset += vertices[vertexInd];

            float scaleFactor = xScaleFactor / cos(angleBetweenFaces / 2.0);
            offset = normalization(offset) * scaleFactor;

            for (const vector<uint>& polygon : polygonsOfFace) {
                if (polygon.size() == 3) { // Проверяем, что это треугольник
                    geometryBuffer.push_back(MeshTriangle{
                        vertices[curFace[polygon[0]]],
                        vertices[curFace[polygon[1]]],
                        vertices[curFace[polygon[2]]],
                        faceMaterialId
                    }.translated(offset + center));
                } else {
                    throw invalid_argument("Polygon must have 3 corners");
                }
            }
        }
    }

    virtual void calculateVolume() = 0;

    void splitEdgesToTriangles(vector<MeshTriangle>& geometryBuffer) const{
        uint edgeMaterailId = (materialHandler.find(MATERIAL_EDGE) != materialHandler.end()) ? materialHandler[MATERIAL_EDGE] : (materialHandler[MATERIAL_EDGE] = materialHandler.size()); 
        uint ledMaterialId = (materialHandler.find(MATERIAL_LED) != materialHandler.end()) ? materialHandler[MATERIAL_LED] : (materialHandler[MATERIAL_LED] = materialHandler.size());

        for(auto& edgeVerteces : edges){
            float3 yOffset = normalization(vertices[edgeVerteces.first] + vertices[edgeVerteces.second]);
            float3 zOffset = normalization(vertices[edgeVerteces.second] - vertices[edgeVerteces.first]);
            float3 xOffset = normalization(crossProduct(yOffset, zOffset));

            float yScaleFactor = xScaleFactor * tan(angleBetweenFaces / 2.0);

            xOffset *= xScaleFactor;
            yOffset *= yScaleFactor;

            geometryBuffer.push_back(MeshTriangle{
                vertices[edgeVerteces.first] + xOffset,
                vertices[edgeVerteces.first] - xOffset,
                vertices[edgeVerteces.second] - xOffset,
                edgeMaterailId
            }.translated(yOffset + center));

            geometryBuffer.push_back(MeshTriangle{
                vertices[edgeVerteces.second] + xOffset,
                vertices[edgeVerteces.second] - xOffset,
                vertices[edgeVerteces.first] + xOffset,
                edgeMaterailId
            }.translated(yOffset + center));

            yOffset *= ADJUSTMENT_FACTOR;
            xOffset = normalization(xOffset) * ledRadius;
            zOffset = normalization(zOffset) * ledRadius;

            point firstVertex = vertices[edgeVerteces.first];
            point secondVertex = vertices[edgeVerteces.second];

            for(int i = 1; i <= ledsPerLine; ++i){
                float3 offsetOfStart = (secondVertex - firstVertex) * ((float) i) / ((float) (ledsPerLine + 1));

                float3 ledCenter = firstVertex + offsetOfStart + yOffset;

                geometryBuffer.push_back(MeshTriangle{
                    zOffset,
                    -xOffset,
                    xOffset,
                    ledMaterialId
                }.translated(ledCenter + center));
            }
        }
    }

    float ledRadius = LED_BASE_RADIUS;

    float angleBetweenFaces;
    float squareOfFace;
    float volume;
    point center;
    float sideLengthOfThePolyhedron;

    float xScaleFactor;

    vector<pair<uint, uint>> edges;
    vector<vector<uint>> faces;
    vector<vector<uint>> polygonsOfFace;
    vector<point> vertices;

    uint ledsPerLine;
    float objectRadius;
    SurfaceMaterial faceMaterial;

};

#endif