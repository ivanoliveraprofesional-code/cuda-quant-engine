#pragma once

struct OptionParams {
    float S0;       // Precio Spot
    float K;        // Strike
    float T;        // Tiempo (años)
    float r;        // Tasa libre de riesgo
    float sigma;    // Volatilidad
    int timeSteps;  // Pasos (días)
    int numPaths;   // Cantidad de simulaciones
};