#include <iostream>
#include <cmath>
#include <fstream>
#include <fftw3.h>

int main() {
    // 1. Setup Parameters
    const double fs = 1000.0;   // Sample rate (1000 samples per second)
    const int N = 1000;         // Number of samples (1 second of data)

    // 2. Allocate memory using FFTW's aligned allocator
    fftw_complex* in = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);
    fftw_complex* out = (fftw_complex*) fftw_malloc(sizeof(fftw_complex) * N);

    // 3. Create the FFT plan
    fftw_plan plan = fftw_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_ESTIMATE);

    // 4. Generate the mixed signal (Time Domain)
    for (int i = 0; i < N; ++i) {
        double t = (double)i / fs; // Current time in seconds
        
        // Mix 4 sine waves: 15 Hz, 40 Hz, 90 Hz, and 150 Hz with varying amplitudes
        double signal = 1.0 * sin(2.0 * M_PI * 15.0 * t) + 
                        0.5 * sin(2.0 * M_PI * 40.0 * t) + 
                        2.0 * sin(2.0 * M_PI * 90.0 * t) + 
                        1.5 * sin(2.0 * M_PI * 150.0 * t);
                        
        in[i][0] = signal; // Real part
        in[i][1] = 0.0;    // Imaginary part (0 for real signals)
    }

    // 5. Execute the FFT
    fftw_execute(plan);

    // 6. Save results to a CSV file for plotting
    std::ofstream file("signal_and_fft.csv");
    file << "Time,Signal,Frequency,Magnitude\n";

    for (int i = 0; i < N; ++i) {
        double t = (double)i / fs;
        double signal = in[i][0];
        
        double freq = 0.0;
        double mag = 0.0;

        // According to Nyquist, we only care about the first half of the FFT output (up to fs/2)
        if (i < N / 2) {
            freq = (double)i * fs / N;
            
            // Calculate magnitude: sqrt(re^2 + im^2)
            // We multiply by (2.0 / N) to normalize the amplitude back to the original scale
            mag = (2.0 / N) * sqrt(out[i][0] * out[i][0] + out[i][1] * out[i][1]);
        }

        file << t << "," << signal << "," << freq << "," << mag << "\n";
    }
    file.close();
    std::cout << "Data successfully saved to signal_and_fft.csv" << std::endl;

    // 7. Clean up
    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);

    return 0;
}