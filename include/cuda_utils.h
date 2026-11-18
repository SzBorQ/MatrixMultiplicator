#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <chrono>

#define CHECK_CUDA(call)                                                      \
    do {                                                                      \
        cudaError_t err = call;                                               \
        if (err != cudaSuccess) {                                             \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__       \
                      << " code=" << err << " (" << cudaGetErrorString(err)   \
                      << ")" << std::endl;                                    \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

#define CHECK_LAST_CUDA_ERROR()                                               \
    do {                                                                      \
        cudaError_t err = cudaGetLastError();                                 \
        if (err != cudaSuccess) {                                             \
            std::cerr << "CUDA Kernel Launch Error at " << __FILE__ << ":"    \
                      << __LINE__ << " code=" << err << " ("                  \
                      << cudaGetErrorString(err) << ")" << std::endl;         \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Pomocnicza klasa do pomiaru czasu wykonania
struct CudaTimer {
#if defined(__ACPP__) || defined(__HIPSYCL__)
    std::chrono::high_resolution_clock::time_point start_tp, stop_tp;
    void start(cudaStream_t stream = 0) {
        cudaStreamSynchronize(stream);
        start_tp = std::chrono::high_resolution_clock::now();
    }
    float stop(cudaStream_t stream = 0) {
        cudaStreamSynchronize(stream);
        stop_tp = std::chrono::high_resolution_clock::now();
        std::chrono::duration<float, std::milli> elapsed = stop_tp - start_tp;
        return elapsed.count();
    }
#else
    cudaEvent_t start_event, stop_event;

    CudaTimer() {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
    }

    ~CudaTimer() {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    void start(cudaStream_t stream = 0) {
        cudaEventRecord(start_event, stream);
    }

    float stop(cudaStream_t stream = 0) {
        cudaEventRecord(stop_event, stream);
        cudaEventSynchronize(stop_event);
        float elapsed_ms = 0.0f;
        cudaEventElapsedTime(&elapsed_ms, start_event, stop_event);
        return elapsed_ms; // zwraca czas w milisekundach
    }
#endif
};
