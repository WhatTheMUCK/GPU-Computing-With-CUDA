#ifndef __OBJECTS_CUH__
#define __OBJECTS_CUH__

#include "constructor.cuh"

class Hexahedron : public Constructor{
public:
    void initializeFigure() override {
        sideLengthOfThePolyhedron = 2.0f / sqrt(3.0f);
        angleBetweenFaces = 1.5707963268;
        configureTopology();
        setPolygonsOfFace();
        prepareGeometry();
    }
    
    void readData() override {
        Constructor::readData();
    }

private:
    void calculateSquareOfFace() override {
        squareOfFace = sideLengthOfThePolyhedron * sideLengthOfThePolyhedron;
    }

    void calculateVolume() override {
        volume = squareOfFace * sideLengthOfThePolyhedron;
    }

    void populateVertices() final{
        vertices .resize(8);
        
        float a = sideLengthOfThePolyhedron;
        vertices  = {
            {-a/2, -a/2, -a/2}, // A
            {a/2, -a/2, -a/2}, // B
            {a/2, a/2, -a/2}, // C
            {-a/2, a/2, -a/2}, // D
            {-a/2, -a/2, a/2}, // E
            {a/2, -a/2, a/2}, // F
            {a/2, a/2, a/2}, // G
            {-a/2, a/2, a/2} // H
        };
        
    }

    void setPolygonsOfFace() {
        polygonsOfFace = {
            {0, 1, 2},
            {2, 3, 0}
        };
    }

    void configureTopology(){
        edges = {
            {0, 1}, //AB
            {0, 3}, //AD
            {0, 4}, //AE
            {1, 2}, //BC
            {1, 5}, //BF
            {2, 3}, //CD
            {2, 6}, //CG
            {3, 7}, //DH
            {4, 5}, //EF
            {4, 7}, //EH
            {5, 6}, //FG
            {6, 7}  //GH
        };

        faces = {
            {0, 1, 2, 3}, //ABCD
            {0, 1, 5, 4}, //ABFE
            {1, 2, 6, 5}, //BCGF
            {2, 3, 7, 6}, //CDHG
            {3, 0, 4, 7}, //DAEH
            {4, 5, 6, 7}  //EFGH
        };
    }
};

class Octaeder : public Constructor{
public:
    void initializeFigure() override {
        sideLengthOfThePolyhedron = sqrt(2.0f);
        angleBetweenFaces = 1.9106332362;
        configureTopology();
        setPolygonsOfFace();
        prepareGeometry();
    }
    
    void readData() override {
        Constructor::readData();
    }

private:

    void calculateSquareOfFace() override {
        squareOfFace = sideLengthOfThePolyhedron * sideLengthOfThePolyhedron * sqrt(3.0f) / 4.0f;
    }

    void calculateVolume() override {
        volume = sqrt(2.0f) / 3.0f * sideLengthOfThePolyhedron * sideLengthOfThePolyhedron * sideLengthOfThePolyhedron;
    }

    void populateVertices() final{
        vertices .resize(6);


        vertices  = {
            {0, 0, 1}, // A
            {0, 1, 0}, // B
            {-1, 0, 0}, // C
            {0, -1, 0}, // D
            {1, 0, 0}, // E
            {0, 0, -1} // F
        };
        
    }

    void setPolygonsOfFace() {
        polygonsOfFace = {
            {0, 1, 2}
        };
    }

    void configureTopology(){
        edges = {
            {0, 1}, //AB
            {0, 2}, //AC
            {0, 3}, //AD
            {0, 4}, //AE
            {1, 2}, //BC
            {1, 4}, //BF
            {1, 5}, //BE
            {2, 3}, //CD
            {2, 5}, //CF
            {3, 4}, //DE
            {3, 5}, //DF
            {4, 5}  //EF
        };

        faces = {
            {0, 1, 2}, //ABC
            {0, 2, 3}, //ACD
            {0, 3, 4}, //ADE
            {0, 4, 1}, //AEB
            {5, 1, 2}, //FAB
            {5, 2, 3}, //FCD
            {5, 3, 4}, //FDE
            {5, 4, 1}  //FEB
        };
    }
};

class Icosahedron : public Constructor{
public:
    void initializeFigure() override {
        sideLengthOfThePolyhedron = 4.0f / sqrt(2.0f * (5 + sqrt(5.0f)));
        angleBetweenFaces = 2.4118649974;
        configureTopology();
        setPolygonsOfFace();
        prepareGeometry();
    }
    
    void readData() override {
        Constructor::readData();
    }

private:

    void calculateSquareOfFace() override {
        squareOfFace = sideLengthOfThePolyhedron * sideLengthOfThePolyhedron * sqrt(3.0f) / 4.0f;
    }

    void calculateVolume() override {
        volume = 5.0f / 12.0f * (3 + sqrt(5.0f)) * sideLengthOfThePolyhedron * sideLengthOfThePolyhedron * sideLengthOfThePolyhedron;
    }

    void populateVertices() final {
        vertices .resize(12);
        
        float phi = (1 + sqrt(5.0f)) / 2.0f; // Золотое сечение

        vertices  = {
            {0, 1, phi}, 
            {0, -1, phi}, 
            {0, 1, -phi}, 
            {0, -1, -phi}, 
            {1, phi, 0}, 
            {-1, phi, 0}, 
            {1, -phi, 0}, 
            {-1, -phi, 0}, 
            {phi, 0, 1}, 
            {-phi, 0, 1}, 
            {phi, 0, -1}, 
            {-phi, 0, -1} 
        };

        for (float3& vertex : vertices ) {
            vertex = normalization(vertex);
        }
    }

    void setPolygonsOfFace() {
        polygonsOfFace = {
            {0, 1, 2}
        };
    }

    void configureTopology() {
        // Линии (30 рёбер)
        edges = {
            {0, 4}, {0, 5}, {0, 9}, {0, 1}, {0, 8}, // От вершины 0
            {4, 5}, {5, 9}, {9, 1}, {1, 8}, {8, 4},
            {3, 7}, {3, 11}, {3, 2}, {3, 10}, {3, 6}, // От вершины 3
            {7, 11}, {11, 2}, {2, 10}, {10, 6}, {6, 7},
            {1, 7}, {7, 9}, {9, 11}, {11, 5}, {5, 2}, {2, 4}, {4, 10}, {10, 8}, {8, 6}, {6, 1}
        };

        // Грани (20 треугольников)
        faces = {
            {0, 4, 5}, {0, 5, 9}, {0, 9, 1}, {0, 1, 8}, {0, 8, 4},
            {3, 7, 11}, {3, 11, 2}, {3, 2, 10}, {3, 10, 6}, {3, 6, 7},
            {1, 7, 9}, {7, 9, 11}, {9, 11, 5}, {11, 5, 2}, {5, 2, 4}, {2, 4, 10}, {4, 10, 8}, {10, 8, 6}, {8, 6, 1}, {6, 1, 7}
        };
    }
};

#endif