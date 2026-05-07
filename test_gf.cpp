#include <iostream>
#include <vector>
#include <complex>
#include <fftw3.h>

using Complex = std::complex<double>;

int main() {
    // 1. Define the input signals
    std::vector<double> f = {1.0, 2.0, 3.0};
    std::vector<double> g = {0.5, 0.5};

    // 2. Calculate the required size for linear convolution
    // Linear convolution length is N + M - 1
    int N = f.size() + g.size() - 1;

    // 3. Allocate memory for FFTW
    // FFTW requires specially aligned memory for maximum performance
    fftw_complex *in_f = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex *in_g = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex *out_f = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex *out_g = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex *F_fg = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex *result = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);

    // 4. Create FFTW plans
    // FFTW_ESTIMATE tells it to not run benchmarks to find the absolute fastest method, 
    // which is better for a one-off run. Use FFTW_MEASURE if running this in a heavy loop.
    fftw_plan plan_f_forward = fftw_plan_dft_1d(N, in_f, out_f, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_g_forward = fftw_plan_dft_1d(N, in_g, out_g, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan plan_backward = fftw_plan_dft_1d(N, F_fg, result, FFTW_BACKWARD, FFTW_ESTIMATE);

    // 5. Initialize the arrays with zero-padding
    for (int i = 0; i < N; ++i) {
        // Initialize f
        in_f[i][0] = (i < f.size()) ? f[i] : 0.0; // Real part
        in_f[i][1] = 0.0;                         // Imaginary part

        // Initialize g
        in_g[i][0] = (i < g.size()) ? g[i] : 0.0;
        in_g[i][1] = 0.0;
    }

    // --- STEP 1: Compute F[f] and F[g] ---
    fftw_execute(plan_f_forward);
    fftw_execute(plan_g_forward);

    // --- STEP 2: Pointwise Multiplication F[f] * F[g] ---
    // A neat C++ trick: cast fftw_complex to std::complex for easy math
    Complex* cx_out_f = reinterpret_cast<Complex*>(out_f);
    Complex* cx_out_g = reinterpret_cast<Complex*>(out_g);
    Complex* cx_F_fg = reinterpret_cast<Complex*>(F_fg);

    for (int i = 0; i < N; ++i) {
        cx_F_fg[i] = cx_out_f[i] * cx_out_g[i];
    }

    // --- STEP 3: Inverse FFT ---
    fftw_execute(plan_backward);

    // 6. Print the result and apply scaling
    // FFTW computes an unnormalized inverse transform, so we must divide by N
    std::cout << "Convolution Result: ";
    for (int i = 0; i < N; ++i) {
        double real_val = result[i][0] / N; 
        std::cout << real_val << " ";
    }
    std::cout << "\n";

    // 7. Clean up memory and plans (Crucial in C/C++)
    fftw_destroy_plan(plan_f_forward);
    fftw_destroy_plan(plan_g_forward);
    fftw_destroy_plan(plan_backward);
    
    fftw_free(in_f); fftw_free(in_g);
    fftw_free(out_f); fftw_free(out_g);
    fftw_free(F_fg); fftw_free(result);

    return 0;
}
