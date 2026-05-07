using Pkg
# We will use the same environment as lattice_tri.jl
Pkg.activate("/Users/chku8451/Library/CloudStorage/OneDrive-UCB-O365/dissertation/second_project/env")

using Plots
using Statistics
include("utils.jl")

# 1. Setup & Parameters
N = 2^9         # Total number of points (half and half)
L = 100.0           # Domain length
dx = L / N
x = (0:N-1) .* dx

dt = 0.005          # Time step
T = 60.0          # Total time (might need enough time for full convergence)
n_steps = round(Int, T / dt)
#(K2,K3) = {(2.1, 3.0), (.0, 7.0), (2.0, 7.0)}
K2 = 0.5        # Specified by user
K3 = 8.0           # Specified by user

# Default parameters derived from lattice_tri.jl
ell = 1.0        
Δ = 1.0           
ω_0 = 0.0         

Gfun(r) = exp(-abs(r)/ell) / (2 * ell)

# 2. Initial Conditions
# Half of them r=0, another half r=0.7
set_high = 0.7
r_oa = complex.(zeros(Float64, N))
r_oa[Int(N/2)+1:end] .= set_high

params_oa = (L=L, K2=K2, K3=K3, Δ=Δ, ω_0=ω_0, Gfun=Gfun)

# 3. Time Stepping & Speed Measurement
# We want to measure the speed at which it converges and turns all chain to have the same order parameter.
# We will track the position of the "front" over time.
# The front is the boundary between the synchronized (r ≈ 0.7) and desynchronized (r ≈ 0) regions.
# Let's define the front position as the x-coordinate where |r| crosses some threshold (e.g., 0.35).

threshold = set_high/2.0
front_positions = Float64[]
times = Float64[]

# For animation or visualization
anim = Animation()

println("Starting simulation...")

for t in 0:n_steps
    global r_oa
    r_oa = RK4_solve(:OA, r_oa, params_oa, dt)
    
    # Optional: add noise like in original if desired, but deterministic is better for speed measurement
    # r_oa .+= dt .* 0.05 .* rand(N) 
    
    # Measure front position every single time step (finest resolution)
    amp = abs.(r_oa)
    
    # Track front position
    # Find indices where amplitude crosses the threshold
    crossings = findall(i -> (amp[i] < threshold && amp[mod1(i+1, N)] >= threshold) || 
                             (amp[i] >= threshold && amp[mod1(i+1, N)] < threshold), 1:N)
    
    if !isempty(crossings)
        if isempty(front_positions)
            push!(front_positions, x[crossings[1]])
            push!(times, t * dt)
        else
            # Track the crossing closest to the last known position to prevent jumping between multiple fronts
            last_pos = front_positions[end]
            
            # Find the closest crossing using periodic distance
            last_pos_mod = mod(last_pos, L)
            dists = [min(abs(x[c] - last_pos_mod), L - abs(x[c] - last_pos_mod)) for c in crossings]
            best_idx = argmin(dists)
            best_x = x[crossings[best_idx]]
            
            # Unwrap the position so the trajectory is continuous and diff() doesn't spike
            diff_x = best_x - last_pos_mod
            if diff_x > L/2
                diff_x -= L
            elseif diff_x < -L/2
                diff_x += L
            end
            
            push!(front_positions, last_pos + diff_x)
            push!(times, t * dt)
        end
    end
    
    # Plotting every 500 steps to avoid making a massive GIF
    if t % 50 == 0
        p = plot(x, amp, ylims=(0, 1.0), label="|r|", xlabel="x", ylabel="Order parameter magnitude", title="Time: $(round(t*dt, digits=1))")
        hline!(p, [threshold], linestyle=:dash, color=:red, label="Threshold")
        frame(anim, p)
    end
end

println("Simulation complete.")
gif(anim, "front_propagation.gif", fps=15)

# 4. Calculate Speed
if length(front_positions) > 10
    # The front position might wrap around due to periodic boundary conditions.
    # To calculate speed, we can compute the discrete derivative of unwrapped positions
    # For a simple estimate, let's just use the average speed before any potential wrapping.
    
    # Calculate differences
    dx_dt = diff(front_positions) ./ diff(times)
    
    # Since we continuously unwrapped the positions, dx_dt is already smooth!
    # We just do a safety filter for extreme non-physical jumps
    valid_speeds = filter(v -> abs(v) < L/dt, dx_dt) 
    
    measured_speed = mean(abs.(valid_speeds))
    println("Measured average front speed: ", measured_speed)
else
    println("Could not measure front speed robustly. The front may have dissipated or immediately synchronized.")
end

# 5. Check against theoretical speed
# User formula: 2 \sqrt{ (\Delta - K_2/2) * (L^2/2) * K2 }
# Note: L in the formula likely refers to the interaction length scale `ell` (since L=10 is macroscopic)
# We will compute both to show the comparison.

# v_theory_user = 2 * sqrt(abs(Δ - K2/2) * (L^2/2) * K2)
v_theory_ell = 2 * sqrt(abs(Δ - K2/2) * (ell^2/2) * K2)

# println("Theoretical speed (using macroscopic L=$L): ", v_theory_user)
println("Theoretical speed (using interaction length ℓ=$ell): ", v_theory_ell)
