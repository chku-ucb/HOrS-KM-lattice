using Pkg; Pkg.activate("/Users/chku8451/Library/CloudStorage/OneDrive-UCB-O365/dissertation/second_project/env")
using FFTW
using Statistics
using DelimitedFiles

# ==========================================
# 1. Command Line Arguments for Cluster Sweeps
# ==========================================
# Parse K2 and K3 from the command line, defaulting to 0.5 and 0.0 if not provided
K2 = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 0.5
K3 = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.0
out_file = length(ARGS) >= 3 ? ARGS[3] : "chimera_phase_diagram.csv"

# ==========================================
# 2. FFT Periodic Convolution Function
# ==========================================
function conv_periodic_fft(f::AbstractVector, Gfun::Function, L::Real)
    N = length(f)
    dx = L / N
    x = (0:N-1) .* dx
    r = min.(x, L .- x)
    g = Gfun.(r)
    u = dx .* ifft(fft(f) .* fft(g))
    return u
end

# ==========================================
# 3. Setup & Parameters
# ==========================================
N = round(Int, 2^12)
L = 10 * π
dx = L / N
x = (0:N-1) .* dx

dt = 0.005
T_transient = 200.0  # Time to let the system settle
T_measure = 300.0    # Time to average our metrics
T_total = T_transient + T_measure

n_steps_total = round(Int, T_total / dt)
n_steps_transient = round(Int, T_transient / dt)

ell = 1.0
Δ = 1.0
ω_0 = 0.0

Gfun(r) = exp(-abs(r) / ell) / (2 * ell)

# ==========================================
# 4. Simulation using OA Ansatz (Faster for sweeps)
# ==========================================
# Initialize with a random complex perturbation to allow symmetry breaking
r_oa = complex.(rand(Float64, N) .* 0.1) .+ complex.(floor.(1.1 .* x ./ L))

chimera_variance_sum = 0.0
measure_count = 0

for t in 0:n_steps_total
    R1_oa = conv_periodic_fft(r_oa, Gfun, L)
    ρ3_oa = conv_periodic_fft(r_oa .^ 2, Gfun, L)
    R3_oa = ρ3_oa .* conj.(R1_oa)

    H_oa = K2 .* R1_oa .+ K3 .* R3_oa

    dr_oa = -(Δ - im * ω_0) .* r_oa .- 0.5 .* H_oa .* (r_oa .^ 2) .+ 0.5 .* conj.(H_oa)
    r_oa .+= dt .* dr_oa

    # Start measuring only after the transient period
    if t > n_steps_transient
        # Calculate the spatial variance of the magnitude |r|
        spatial_var = var(abs.(r_oa))
        global chimera_variance_sum += spatial_var
        global measure_count += 1
    end
end

# ==========================================
# 5. Calculate and Save Output
# ==========================================
mean_chimera_variance = chimera_variance_sum / measure_count
mean_global_order = mean(abs.(r_oa))

# Append the results to a CSV file safely
output_data = [K2 K3 mean_global_order mean_chimera_variance]
open(out_file, "a") do io
    writedlm(io, output_data, ',')
end

println("Finished: K2=$K2, K3=$K3 | Var=$mean_chimera_variance")