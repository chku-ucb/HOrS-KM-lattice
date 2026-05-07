#include <iostream>
#include <omp.h>

int main() {
    // Check if OpenMP is actually working
    #ifdef _OPENMP
        std::cout << "OpenMP is enabled!" << std::endl;
    #else
        std::cout << "OpenMP is NOT enabled." << std::endl;
    #endif

    // Run a parallel block
    #pragma omp parallel
    {
        int ID = omp_get_thread_num();
        #pragma omp critical
        std::cout << "Hello from thread " << ID << " out of " << omp_get_num_threads() << std::endl;
    }

    return 0;
}