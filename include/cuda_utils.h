#pragma once

#include <cuda_runtime.h>
#include <iostream>
#include <cstdlib>
#include <chrono>

// Checks the result of a CUDA API call; on error prints the location and exits.
#define CHECK_CUDA(call)                                                    \
    do                                                                      \
    {                                                                       \
        cudaError_t err = call;                                             \
        if (err != cudaSuccess)                                             \
        {                                                                   \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__    \
                      << " code=" << err << " (" << cudaGetErrorString(err) \
                      << ")" << std::endl;                                  \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

// Call after a kernel launch — catches launch configuration errors (e.g. invalid grid size).
#define CHECK_LAST_CUDA_ERROR()                                            \
    do                                                                     \
    {                                                                      \
        cudaError_t err = cudaGetLastError();                              \
        if (err != cudaSuccess)                                            \
        {                                                                  \
            std::cerr << "CUDA Kernel Launch Error at " << __FILE__ << ":" \
                      << __LINE__ << " code=" << err << " ("               \
                      << cudaGetErrorString(err) << ")" << std::endl;      \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)

// GPU timing with CUDA events: measures stream work between start() and stop()
struct CudaTimer
{
    cudaEvent_t start_event, stop_event;

    CudaTimer()
    {
        cudaEventCreate(&start_event);
        cudaEventCreate(&stop_event);
    }

    ~CudaTimer()
    {
        cudaEventDestroy(start_event);
        cudaEventDestroy(stop_event);
    }

    void start(cudaStream_t stream = 0)
    {
        cudaEventRecord(start_event, stream);
    }

    float stop(cudaStream_t stream = 0)
    {
        cudaEventRecord(stop_event, stream);
        cudaEventSynchronize(stop_event);
        float elapsed_ms = 0.0f;
        cudaEventElapsedTime(&elapsed_ms, start_event, stop_event);
        return elapsed_ms; // milliseconds
    }
};

// Host-side wall-clock timer
struct HostTimer
{
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    void start() { t0 = std::chrono::steady_clock::now(); }

    double stop_ms() const
    {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    }
};

// Times consecutive algorithm stages: lap() synchronizes the stream and returns the time [ms]
// since the previous lap(). A disabled timer does not synchronize and returns 0.
class StageTimer
{
public:
    explicit StageTimer(bool enabled = true, cudaStream_t stream = 0)
        : enabled_(enabled), stream_(stream) {}

    double lap()
    {
        if (!enabled_)
            return 0.0;
        CHECK_CUDA(cudaStreamSynchronize(stream_));
        const double ms = timer_.stop_ms();
        timer_.start();
        return ms;
    }

private:
    bool enabled_;
    cudaStream_t stream_;
    HostTimer timer_;
};
