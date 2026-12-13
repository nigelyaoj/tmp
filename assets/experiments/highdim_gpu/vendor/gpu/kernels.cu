#include <cuda_runtime.h>
#include <cstdint>
#include "cec2013.cu"

// Reference modified Gram-Schmidt. The independent future columns run in
// parallel. Within each column, all pivot updates and sums retain their order.
__global__ void normalize_pivot(double* matrix, int d, int j) {
    __shared__ double norm;
    if (threadIdx.x == 0) {
        double sum = 0.0;
        for (int k = 0; k < d; ++k) {
            double p = matrix[(size_t)k*d+j];
            sum = __dadd_rn(sum, __dmul_rn(p,p));
        }
        norm = __dsqrt_rn(sum);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < d; k += blockDim.x)
        matrix[(size_t)k*d+j] = __ddiv_rn(matrix[(size_t)k*d+j],norm);
}

__global__ void project_pivot(const double* matrix, double* dots, int d, int j) {
    int col = j+1+blockIdx.x*blockDim.x+threadIdx.x;
    if (col >= d) return;
    double sum = 0.0;
    for (int k = 0; k < d; ++k) {
        size_t base = (size_t)k*d;
        sum = __dadd_rn(sum,__dmul_rn(matrix[base+col],matrix[base+j]));
    }
    dots[col]=sum;
}

__global__ void subtract_pivot(double* matrix, const double* dots, int d, int j) {
    int col = j+1+blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=d) return;
    for (int k = blockIdx.y; k < d; k += gridDim.y) {
        size_t base = (size_t)k*d;
        matrix[base+col]=__dadd_rn(matrix[base+col],-__dmul_rn(dots[col],matrix[base+j]));
    }
}

// Columns of the output share the matrix across a tile of candidate rows.
// Accumulate k in reference order with separate FP64 multiply and add.
template<int Tile>
__global__ void ordered_affine(const double* matrix, const double* x,
                               const double* bias, double* out, int d, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int sample = blockIdx.y * Tile;
    if (row >= d) return;
    double accum[Tile];
    #pragma unroll
    for (int b = 0; b < Tile; ++b)
        accum[b] = bias ? bias[(size_t)(sample + b) * d + row] : 0.0;
    for (int k = 0; k < d; ++k) {
        double a = matrix[(size_t)k * d + row];
        #pragma unroll
        for (int b = 0; b < Tile; ++b)
            accum[b] = __dadd_rn(accum[b], __dmul_rn(x[(size_t)(sample + b) * d + k], a));
    }
    #pragma unroll
    for (int b = 0; b < Tile; ++b) out[(size_t)(sample + b) * d + row] = accum[b];
}

extern "C" {
int soea_device(int device) { return cudaSetDevice(device); }
const char* soea_error(int code) { return cudaGetErrorString(static_cast<cudaError_t>(code)); }
int soea_alloc(void** ptr, size_t bytes) { return cudaMalloc(ptr, bytes); }
int soea_free(void* ptr) { return cudaFree(ptr); }
int soea_upload(void* ptr, const void* data, size_t bytes) {
    return cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice);
}
int soea_download(void* data, const void* ptr, size_t bytes) {
    return cudaMemcpy(data, ptr, bytes, cudaMemcpyDeviceToHost);
}
int soea_affine(const double* m, const double* x, const double* b, double* y, int d, int n) {
    int blocks = (d + 127) / 128;
    int aligned = n / 8 * 8;
    if (aligned) ordered_affine<8><<<dim3(blocks, aligned / 8), 128>>>(m, x, b, y, d, aligned);
    if (aligned < n) {
        size_t offset = (size_t)aligned * d;
        ordered_affine<1><<<dim3(blocks, n - aligned), 128>>>(
            m, x + offset, b ? b + offset : nullptr, y + offset, d, n - aligned);
    }
    return cudaGetLastError();
}
int soea_rotation(double* matrix, double* dots, int d) {
    for (int j = 0; j < d; ++j) {
        normalize_pivot<<<1,128>>>(matrix,d,j);
        int remaining=d-j-1;
        if (remaining) {
            int blocks=(remaining+127)/128;
            project_pivot<<<blocks,128>>>(matrix,dots,d,j);
            subtract_pivot<<<dim3(blocks,128),128>>>(matrix,dots,d,j);
        }
    }
    return cudaGetLastError();
}
int soea_cec(const double* x, const int* ids, const double* shifts,
             const double* matrix, const int* offsets, const int* sizes,
             const int* kinds, const int* flags, const double* weights,
             double* work, double* out, int d, int k, int n) {
    cec_components<<<dim3(n, k), 128>>>(x, ids, shifts, matrix, offsets, sizes,
                                       kinds, flags, work, d, k, n);
    auto status = cudaGetLastError();
    if (status) return status;
    cec_finish<<<(n + 127) / 128, 128>>>(work, weights, out, k, n);
    return cudaGetLastError();
}
}
