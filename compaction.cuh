#pragma once

#include <cuda_runtime.h>
#include <cmath>

#define LOG_NUM_BANKS 5
#define CONFLICT_FREE_OFFSET(n) ((n) >> LOG_NUM_BANKS)

#define BLOCK_SIZE 512
#define ELEMENTS_PER_BLOCK (2 * BLOCK_SIZE)

#define SHARED_MEM_INTS (ELEMENTS_PER_BLOCK + CONFLICT_FREE_OFFSET(ELEMENTS_PER_BLOCK - 1) + 1)

struct Point3D 
{
    float x, y, z;
};

struct SpatialPredicate 
{
    float min_z;
    float max_z;
    float max_range;
    float fov_half_deg;
};

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t _e = (call);                                              \
        if (_e != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                         \
                    __FILE__, __LINE__, cudaGetErrorString(_e));              \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

__global__ void generateMaskKernel(const Point3D* __restrict__ points, int* __restrict__ mask, int n, SpatialPredicate pred);

__global__ void scanBlocksKernel(const int* __restrict__ g_in, int* __restrict__ g_out, int* __restrict__ block_sums, int n);

__global__ void addBlockSumsKernel(int* __restrict__ data, const int* __restrict__ block_sums, int n);

__global__ void scatterKernel(const Point3D* __restrict__ input, const int* __restrict__ mask, const int* __restrict__ prefix, Point3D* __restrict__ output, int n);

void deviceExclusiveScan(int* d_data, int n);

void parallelStreamCompaction(const Point3D* d_points, int n, SpatialPredicate pred, Point3D* d_output, int* h_output_count);

int cpuReferenceCompaction(const Point3D* points, int n, SpatialPredicate pred, Point3D* output);