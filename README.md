# CudaQuantEngine: HFT-Grade Asian Option Pricer

A high-performance, GPU-accelerated Monte Carlo pricing engine for path-dependent derivatives. Engineered in **C++20** and **CUDA 12.x**, achieving **~138 Million paths/second** on commodity hardware (RTX 3050).

**Architecture:** Zero-Copy | Zero-Allocation | Compute-Bound

---

## 🚀 Performance Benchmarks

| Device | Metric | Result |
| :--- | :--- | :--- |
| **GPU** | NVIDIA RTX 3050 (Ampere) | **138,336,000 paths/sec** |
| **Time** | End-to-End Latency | **7.22 ms** (1M paths, 252 steps) |
| **CPU Equiv**| Intel Core i7 (Est.) | ~3.5M paths/sec (**40x Speedup**) |

> **Note:** Performance measured on WSL2 (Ubuntu 24.04). Latency includes kernel launch overhead and device-to-host memory reduction.

---

## 🧠 Engineering Highlights

This engine is optimized to the physical limits of the hardware, moving from a standard Memory-Bound architecture to a pure **Compute-Bound** execution model.

### 1. Philox Counter-Based RNG (Stateless)
Moved from `XORWOW` (48-byte state read/write per thread) to `Philox4_32_10`.
* **Impact:** Eliminated **100% of Global Memory traffic** related to RNG state. The simulation is now purely driven by register arithmetic.

### 2. Warp-Level Reduction (`__shfl_down_sync`)
Replaced global atomic adds with Warp Shuffle primitives.
* Threads communicate directly via registers (0ns latency) within a warp.
* Reduced Global Memory writes from `N` (1,000,000) to `N / BlockSize` (~3,900).

### 3. Constant Memory Broadcasting
Option parameters (`S0`, `K`, `Vol`) are loaded into `__constant__` memory.
* Enables hardware broadcasting, allowing all threads to read parameters in a single cycle without L1/L2 cache contention.

---

## 📉 Quantitative Model

Pricing an **Arithmetic Asian Call Option** via Geometric Brownian Motion (GBM):

$$dS_t = rS_tdt + \sigma S_tdW_t$$

Where the payoff depends on the arithmetic average of the price path:

$$Payoff = \max\left( \frac{1}{N} \sum_{i=1}^{N} S_{t_i} - K, 0 \right) e^{-rT}$$

* **Discretization:** Euler-Maruyama method.
* **Precision:** Single Precision (`float`) optimized for FP32 Tensor Cores.

---

## 💻 Proof of Execution

Actual terminal output from a production run:

```text
>>> [V4 HFT MODE] Philox RNG (Stateless) + Warp Reduction...
    State VRAM Traffic: 0 bytes (Pure Compute)
------------------------------------------------
>>> PRECIO FINAL: 5.78393
    Tiempo Total: 7.34858 ms
    Throughput:   136.081 M paths/sec
------------------------------------------------
```

---

## 🛠️ Technical Stack

* **Language:** C++20 / CUDA C++
* **Parallel Primitives:** NVIDIA Thrust, CUDA Intrinsics (`__expf`, `__fma`)
* **Profiling:** Nsight Compute (`ncu`) for bottleneck analysis.
* **Build System:** CMake

---

## ⚡ How to Run

```bash
mkdir build && cd build
cmake ..
make
./QuantEngine
```