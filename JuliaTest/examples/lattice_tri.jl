using Pkg; Pkg.activate("/Users/chku8451/Library/CloudStorage/OneDrive-UCB-O365/dissertation/second_project/env")
using FFTW
using Plots
using Distributions

# ==========================================
# 1. Utility Functions
# ==========================================
include("utils.jl")

# ==========================================
# 2. Setup & Parameters
# ==========================================
N = 2048          # Number of grid points / oscillators
L = 10        # Domain length
dx = L / N
x = (0:N-1) .* dx

dt = 0.01        # Time step
T = 1000           # Total time
n_steps = round(Int, T / dt)

K2 = 1.0        # Dyadic coupling strength (K1 in your MATLAB)
K3 = 4.0          # Triadic coupling strength (K2 in your MATLAB)
ell = 0.1         # Green's function spread length
Δ = 1.0           # Spread of the Lorentzian frequency distribution
ω_0 = 0.0         # Mean natural frequency

# Define the Green's function kernel
Gfun(r) = exp(-abs(r)/ell) / (2 * ell)

# ==========================================
# 3. Initial Conditions
# ==========================================
# OA Ansatz: Local order parameter r_oa (complex representation)
r_oa = complex.(floor.(1.1 .* x ./ L))

# Full Kuramoto Model: Phases θ
# We initialize the phases to match the OA macroscopic state:
# Where r ≈ 1 (synchronized), phases are aligned (θ = 0).
# Where r ≈ 0 (desynchronized), phases are uniformly random.
θ = zeros(Float64, N)
for i in 1:N
    if real(r_oa[i]) == 0
        θ[i] = rand(Uniform(0, 2π))
    else
        θ[i] = 0.0
    end
end

# Draw natural frequencies for the full model from a Lorentzian (Cauchy) distribution
ω = clamp.(rand(Cauchy(ω_0, Δ), N), -50.0, 50.0)

# ==========================================
# 4. Time Stepping & Simulation Loop
# ==========================================
params_oa = (L=L, K2=K2, K3=K3, Δ=Δ, ω_0=ω_0, Gfun=Gfun)
params_full = (L=L, K2=K2, K3=K3, ω=ω, Gfun=Gfun)

for t in 0:n_steps
    # ---------------------------------------------------------
    # A. Ott-Antonsen (OA) Ansatz Update
    # ---------------------------------------------------------
    # Step deterministic part with RK4
    r_oa = RK4_solve(:OA, r_oa, params_oa, dt)
    # Add noise explicitly (using Euler-Maruyama for the stochastic part)
    r_oa .+= dt .* 0.05 .* rand(N)

    # ---------------------------------------------------------
    # B. Full Kuramoto Model Update (N-Oscillators)
    # ---------------------------------------------------------
    θ = RK4_solve(:Kuramoto, θ, params_full, dt)

    # ---------------------------------------------------------
    # C. Plotting Comparison
    # ---------------------------------------------------------
    if t % 1000 == 0
        p = plot(x, real.(r_oa), 
                 label="OA Ansatz (r)", 
                 linewidth=2, 
                 color=:blue)
                 
        plot!(p, x, real.(Z1), 
              label="Full Kuramoto (Z_1)", 
              linewidth=2, 
              color=:red, 
              linestyle=:dash, 
              alpha=0.8)
              
        plot!(p, title="Time: $(round(t*dt, digits=2))", 
                 ylims=(-1.1, 1.1), 
                 xlabel="Position (x)", 
                 ylabel="Local Order Parameter",
                 legend=:bottomright,
                 grid=true, 
                 framestyle=:box)
                 
        display(p)
    end
end