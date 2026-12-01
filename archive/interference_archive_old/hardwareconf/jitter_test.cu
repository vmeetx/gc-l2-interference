#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

__global__ void null_kernel (int* dummy, int flag){
    if(flag != 0){
        *dummy = threadIdx.x;
    }
}
int compare(const void* a, const void* b) {
    return (*(float*)a > *(float*)b) - (*(float*)a < *(float*)b);
}


    int main(){
        int* dummy;
        cudaMalloc(&dummy, sizeof(int));
        cudaEvent_t start,stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        float ms;
        float timings[1000];

        for(int i=0; i <1000; i++)
        {
            cudaEventRecord(start,0);
            null_kernel<<<1,1>>>(dummy,0);
            cudaEventRecord(stop,0);
            cudaEventSynchronize(stop); 
            cudaEventElapsedTime(&ms, start,stop);
            timings[i] = ms;
        }

           qsort(timings, 1000, sizeof(float), compare);
            printf("p50: %f ms\n", timings[499]);
            printf("p95: %f ms\n", timings[949]);
            printf("p99: %f ms\n", timings[989]);

            cudaFree(dummy);
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return 0;

    }


