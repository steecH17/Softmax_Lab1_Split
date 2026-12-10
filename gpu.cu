#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

#define CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess) \
    throw std::runtime_error(cudaGetErrorString(e)); } while(0)

constexpr int BLOCK = 256;

__global__ void softmax_cuda(const float* x, float* y, int n) {
    __shared__ float buf[BLOCK];
    int row = blockIdx.x, tid = threadIdx.x;
    const float* a = x + row*n;
    float* b = y + row*n;
    float mx = -CUDART_INF_F;
    for(int j=tid;j<n;j+=BLOCK) mx=fmaxf(mx,a[j]);
    buf[tid]=mx;
    __syncthreads();
    for(int d=BLOCK/2;d>0;d/=2) {
        if(tid<d) buf[tid]=fmaxf(buf[tid],buf[tid+d]);
        __syncthreads();
    }
    mx=buf[0];
    __syncthreads();
    float sum=0.0f;
    for(int j=tid;j<n;j+=BLOCK) {
        float v=expf(a[j]-mx);
        b[j]=v;
        sum+=v;
    }
    buf[tid]=sum;
    __syncthreads();
    for(int d=BLOCK/2;d>0;d/=2) {
        if(tid<d) buf[tid]+=buf[tid+d];
        __syncthreads();
    }
    sum=buf[0];
    for(int j=tid;j<n;j+=BLOCK) b[j]/=sum;
}

float gpu_bench(const float* x,float* y,int m,int n,int warmup,int repeats) {
    size_t bytes=size_t(m)*n*sizeof(float);
    float *dx=nullptr,*dy=nullptr;
    CHECK(cudaMalloc(&dx,bytes));
    CHECK(cudaMalloc(&dy,bytes));
    CHECK(cudaMemcpy(dx,x,bytes,cudaMemcpyHostToDevice));
    cudaEvent_t start,stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for(int i=0;i<warmup;++i) softmax_cuda<<<m,BLOCK>>>(dx,dy,n);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    std::vector<float> times;
    for(int i=0;i<repeats;++i) {
        CHECK(cudaEventRecord(start));
        softmax_cuda<<<m,BLOCK>>>(dx,dy,n);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms=0;
        CHECK(cudaEventElapsedTime(&ms,start,stop));
        times.push_back(ms);
    }
    CHECK(cudaMemcpy(y,dy,bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(dx));
    CHECK(cudaFree(dy));
    std::sort(times.begin(),times.end());
    return times[times.size()/2];
}
