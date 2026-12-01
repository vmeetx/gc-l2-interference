// l2_info.cu
#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("L2 cache size: %d bytes\n", prop.l2CacheSize);
    printf("Persist L2 max size: %d bytes\n", prop.persistingL2CacheMaxSize);
    return 0;
}