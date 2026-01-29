#include <iostream>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/reduce.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include "types.h"

__constant__ OptionParams c_params;

#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
   if (code != cudaSuccess) {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

__device__ __forceinline__ float warpReduceSum(float val) {
    val += __shfl_down_sync(0xffffffff, val, 16);
    val += __shfl_down_sync(0xffffffff, val, 8);
    val += __shfl_down_sync(0xffffffff, val, 4);
    val += __shfl_down_sync(0xffffffff, val, 2);
    val += __shfl_down_sync(0xffffffff, val, 1);
    return val;
}

__global__ void monteCarloAsianKernel_V4(
    unsigned long seed,
    float* d_block_sums, 
    float drift, 
    float vol
) {
    __shared__ float shared[32];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % 32; 
    int warpId = threadIdx.x / 32; 

    float payoff = 0.0f;

    if (idx < c_params.numPaths) {
        curandStatePhilox4_32_10_t localState;
        curand_init(seed, idx, 0, &localState);

        float currentPrice = c_params.S0;
        float sumPrice = 0.0f;
        int steps = c_params.timeSteps;

        for (int t = 0; t < steps; t++) {
            float z = curand_normal(&localState);
            currentPrice *= __expf(drift + vol * z);
            sumPrice += currentPrice;
        }        
        
        float averagePrice = sumPrice / (float)steps;
        payoff = fmaxf(averagePrice - c_params.K, 0.0f);
        payoff *= __expf(-c_params.r * c_params.T);
    }

    payoff = warpReduceSum(payoff);

    if (lane == 0) shared[warpId] = payoff;
    
    __syncthreads();

    payoff = (threadIdx.x < (blockDim.x / 32)) ? shared[lane] : 0.0f;

    if (warpId == 0) payoff = warpReduceSum(payoff);

    if (threadIdx.x == 0) d_block_sums[blockIdx.x] = payoff;
}

void runMonteCarlo(OptionParams h_params) {
    int numPaths = h_params.numPaths;
    int blockSize = 256; 
    int gridSize = (numPaths + blockSize - 1) / blockSize;

    gpuErrchk(cudaMemcpyToSymbol(c_params, &h_params, sizeof(OptionParams)));

    float* d_block_sums; 
    
    size_t sizeBlockSums = gridSize * sizeof(float);
    gpuErrchk(cudaMalloc(&d_block_sums, sizeBlockSums)); 

    float dt = h_params.T / (float)h_params.timeSteps;
    float drift = (h_params.r - 0.5f * h_params.sigma * h_params.sigma) * dt;
    float vol = h_params.sigma * sqrtf(dt);

    std::cout << ">>> [V4 HFT MODE] Philox RNG (Stateless) + Warp Reduction..." << std::endl;
    std::cout << "    State VRAM Traffic: 0 bytes (Pure Compute)" << std::endl;    

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    
    cudaEventRecord(start);

    monteCarloAsianKernel_V4<<<gridSize, blockSize>>>(time(0), d_block_sums, drift, vol);
    gpuErrchk(cudaPeekAtLastError());
    
    thrust::device_ptr<float> d_ptr = thrust::device_pointer_cast(d_block_sums);
    float totalPayoff = thrust::reduce(d_ptr, d_ptr + gridSize, 0.0f, thrust::plus<float>());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float price = totalPayoff / numPaths;
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    std::cout << "------------------------------------------------" << std::endl;
    std::cout << ">>> PRECIO FINAL: " << price << std::endl;
    std::cout << "    Tiempo Total: " << milliseconds << " ms" << std::endl;
    std::cout << "    Throughput:   " << (numPaths / (milliseconds/1000.0f)) / 1e6 << " M paths/sec" << std::endl;
    std::cout << "------------------------------------------------" << std::endl;

    gpuErrchk(cudaFree(d_block_sums));
}