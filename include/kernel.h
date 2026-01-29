#include <iostream>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "types.h"

__global__ void initRNG(curandState* state, unsigned long seed, int numPaths) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < numPaths) {
        curand_init(seed, idx, 0, &state[idx]);
    }
}

__global__ void monteCarloAsianKernel(
    OptionParams* params, 
    curandState* globalState, 
    float* d_payoffs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= params->numPaths) return;

    curandState localState = globalState[idx];

    float dt = params->T / (float)params->timeSteps;
    float drift = (params->r - 0.5f * params->sigma * params->sigma) * dt;
    float vol = params->sigma * sqrtf(dt);

    float currentPrice = params->S0;
    float sumPrice = 0.0f;

    for (int t = 0; t < params->timeSteps; t++) {
        float z = curand_normal(&localState);
        currentPrice *= __expf(drift + vol * z);
        sumPrice += currentPrice;
    }

    float averagePrice = sumPrice / (float)params->timeSteps;
    float payoff = fmaxf(averagePrice - params->K, 0.0f);

    d_payoffs[idx] = payoff * __expf(-params->r * params->T);
    globalState[idx] = localState;
}

void runMonteCarlo(OptionParams h_params) {
    int numPaths = h_params.numPaths;
    size_t sizePayoffs = numPaths * sizeof(float);

    OptionParams* d_params;
    float* d_payoffs;
    curandState* d_rngStates;

    cudaMallocManaged(&d_params, sizeof(OptionParams));
    cudaMallocManaged(&d_payoffs, sizePayoffs);
    cudaMalloc(&d_rngStates, numPaths * sizeof(curandState));

    *d_params = h_params;

    int blockSize = 256;
    int gridSize = (numPaths + blockSize - 1) / blockSize;

    std::cout << ">>> Iniciando Simulacion en RTX 3050..." << std::endl;
    std::cout << "    Paths: " << numPaths << " | Steps: " << h_params.timeSteps << std::endl;

    initRNG<<<gridSize, blockSize>>>(d_rngStates, time(0), numPaths);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    monteCarloAsianKernel<<<gridSize, blockSize>>>(d_params, d_rngStates, d_payoffs);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float totalPayoff = 0.0f;
    for(int i = 0; i < numPaths; i++) {
        totalPayoff += d_payoffs[i];
    }
    float price = totalPayoff / numPaths;

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    std::cout << "------------------------------------------------" << std::endl;
    std::cout << ">>> PRECIO CALCULADO: " << price << std::endl;
    std::cout << "    Tiempo GPU:       " << milliseconds << " ms" << std::endl;
    std::cout << "    Rendimiento:      " << (numPaths / (milliseconds/1000.0f)) / 1e6 << " Millones de caminos/seg" << std::endl;
    std::cout << "------------------------------------------------" << std::endl;

    cudaFree(d_params);
    cudaFree(d_payoffs);
    cudaFree(d_rngStates);
}