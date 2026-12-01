#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include<algorithm>

__global__ void null_kernel(){}
int main()
    for (int i = 0 ; i < 100; i ++) null_kernel <<<1,1>>>();
    cudaDeviceSynchronise();

    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    i can tell youve never been true