using Pkg; Pkg.activate("/Users/chku8451/Library/CloudStorage/OneDrive-UCB-O365/dissertation/second_project/env")
using FFTW
using Plots
using Distributions
using Statistics

# ==========================================
# 1. FFT Periodic Convolution Function
# ==========================================
function conv_periodic_fft(f::AbstractVector, Gfun::Function, L::Real)
    N = length(f)
    dx = L / N
    x = (0:N-1) .* dx
    r = min.(x, L .- x)
    g = Gfun.(r)
    u = dx .* ifft(fft(f) .* fft(g))
    if eltype(f) <: Real && eltype(g) <: Real
        return real(u)
    end
    return u
end

# ==========================================
# 2. Setup & Parameters
# ==========================================
N = 1024
L = 10 * π
dx = L / N
x = (0:N-1) .* dx

dt = 0.005
dt_sample = 0.005
T = 500           # Total time
transient_time = 300.0 # Time to ignore transient behavior
n_steps = round(Int, T / dt)

K2 = 2      
K3 = 9.5          
ell = 10.0         
Δ = 1.0          # Spread of frequencies

# CRITICAL CHANGE: Non-zero mean frequency so the system continuously "flashes"
# A period of ~0.65 seconds means omega_0 = 2*pi / 0.65
ω_0 = 2 * π / 1.0 

Gfun(r) = exp(-abs(r)/ell) / (2 * ell)

# Initial conditions (Random phases to allow chimera formation)
θ = rand(Uniform(0, 2π), N)
ω = clamp.(rand(Cauchy(ω_0, Δ), N), ω_0 - 5.0, ω_0 + 5.0)

# ==========================================
# 3. Flash Tracking Initialization
# ==========================================
# Array of arrays to store the exact times each oscillator crosses 2*pi
flash_times = [Float64[] for _ in 1:N]

# Array to store the "Chorus Beats" (when the global order parameter crosses 0)
chorus_beats = Float64[]
prev_global_phase = angle(mean(exp.(im .* θ)))

# ==========================================
# 4. Simulation Loop
# ==========================================
println("Simulating and recording flashes...")
sample_steps = round(Int, dt_sample / dt)

# Initialize prev cycles and prev phase manually before loop,
# but we will update them during the loop only at sample steps.
prev_cycles = floor.(Int, θ ./ (2π))
prev_global_phase = angle(mean(exp.(im .* θ)))

for t in 1:n_steps
    global prev_global_phase, prev_cycles
    
    current_time = t * dt
    
    Z1 = conv_periodic_fft(exp.(im .* θ), Gfun, L)
    Z2 = conv_periodic_fft(exp.(2im .* θ), Gfun, L)
    
    H_full = K2 .* Z1 .+ K3 .* Z2 .* conj.(Z1)
    
    dθ = ω .+ imag.(H_full .* exp.(-im .* θ))
    θ .+= dt .* dθ
    
    # Use dt_sample = 1.0 to check the state for capturing values
    if t % sample_steps == 0
        curr_cycles = floor.(Int, θ ./ (2π))
        
        # If the cycle count increased (even by more than 1), a flash occurred!
        # Note: at dt=1.0, and period~0.65, count might increase by 1 or 2
        for i in 1:N
            if curr_cycles[i] > prev_cycles[i]
                # Log a single flash for this sample point
                push!(flash_times[i], current_time)
            end
        end
        prev_cycles = curr_cycles
        
        # Define the "Chorus Beat" using the global mean phase
        Z_global = mean(exp.(im .* θ))
        curr_global_phase = angle(Z_global)
        
        # If global phase crosses from negative to positive, the chorus flashes
        # Note: at dt=1.0, phase wrapping might happen, making this check less accurate
        if prev_global_phase < 0 && curr_global_phase >= 0
            push!(chorus_beats, current_time)
        end
        prev_global_phase = curr_global_phase
    end
end

# ==========================================
# 5. Extracting Tau and Delta-Tau (Mirroring Fig 2C)
# ==========================================
println("Calculating phase delays (Tau) and stability (Delta-Tau)...")

taus = Float64[]
delta_taus = Float64[]

# We ignore the first few seconds to let transients die out
# transient_time is now defined globally

for i in 1:N
    flashes = filter(t -> t > transient_time, flash_times[i])
    
    # We need at least 2 flashes to calculate a delta-tau
    if length(flashes) >= 2
        for k in 1:(length(flashes)-1)
            t_k = flashes[k]
            t_k1 = flashes[k+1]
            
            # Find the nearest chorus beat for the k-th flash
            dist_k, idx_k = findmin(abs.(chorus_beats .- t_k))
            # Calculate delay tau (positive if flasher is AFTER the chorus, negative if BEFORE)
            tau_k = t_k - chorus_beats[idx_k]
            
            # Find the nearest chorus beat for the (k+1)-th flash
            dist_k1, idx_k1 = findmin(abs.(chorus_beats .- t_k1))
            tau_k1 = t_k1 - chorus_beats[idx_k1]
            
            # Calculate the change in delay
            delta_tau = tau_k1 - tau_k
            
            push!(taus, tau_k)
            push!(delta_taus, delta_tau)
        end
    end
end

# ==========================================
# 6. Plotting the Results
# ==========================================
# We use a 2D histogram to mimic the heat map in Figure 2C
p = histogram2d(taus, delta_taus, 
                bins=(50, 50), 
                color=:viridis, 
                title="Chimera Stability (Δτ vs τ)",
                xlabel="Initial Delay to Chorus, τ (s)", 
                ylabel="Change in Delay, Δτ (s)",
                colorbar_title="Frequency")

# Add a reference line at Delta-Tau = 0
hline!(p, [0], color=:red, linestyle=:dash, linewidth=2, label="Perfect Stability")

display(p)
savefig(p,"res_compare.pdf")


# ==========================================
# 7. Replicating Figure 1F (Time Series)
# ==========================================
println("Generating Fig 1F: Interlaced Time Series...")

# Define the bin width for the histogram (e.g., 0.1 seconds)
bin_width = 0.1
time_bins = transient_time:bin_width:T

# Arrays to hold the flash counts for each time bin
chorus_counts = zeros(Int, length(time_bins) - 1)
character_counts = zeros(Int, length(time_bins) - 1)

# Define a time threshold (in seconds) to classify a flash as part of the chorus.
# If a flash is within 0.1 seconds of a global mean-field beat, it is "Chorus".
chorus_threshold = 0.1 

for i in 1:N
    for t_flash in flash_times[i]
        # Find the time difference to the nearest global chorus beat
        if length(chorus_beats) > 0
            min_dist, _ = findmin(abs.(chorus_beats .- t_flash))
        else
            min_dist = Inf
        end
        
        # Find which time bin this flash belongs to
        bin_idx = floor(Int, t_flash / bin_width) + 1
        
        # Safely add the flash to the correct array
        if bin_idx <= length(chorus_counts)
            if min_dist <= chorus_threshold
                chorus_counts[bin_idx] += 1
            else
                character_counts[bin_idx] += 1
            end
        end
    end
end

# Create the time axis for the plot (using the center of each bin)
t_plot = time_bins[1:end-1] .+ bin_width/2

# Plot the Chorus (blue) and Characters (orange) as overlaid bar charts
p1f = plot(t_plot, chorus_counts,  
           color=:blue, 
           linecolor=:match,
           alpha=0.8, 
           label="Chorus (χ_o)")
           
plot!(p1f, t_plot, character_counts, 
    #   st=:bar, 
      color=:orange, 
      linecolor=:match,
      alpha=0.8, 
      label="Characters (χ_a)")

# Format the plot to match the paper's style
plot!(p1f, title="Interlaced Synchronized Groups",
           xlabel="Time (s)",
           ylabel="Number of Flashes (N)",
        #    xlims=(transient_time, transient_time+50.0), # Zoom in to a 20-second window to see the spikes clearly
           grid=false,
           framestyle=:box,
           legend=:topright)

display(p1f)
savefig(p1f, "replicate_1F_K2_$(K2)_K3_$(K3).pdf")

# ==========================================
# 8. Replicating Figure 3C (Pairwise Distances)
# ==========================================
println("Generating Fig 3C: Spatial Pairwise Distances...")

# 1. Classify each oscillator's identity
is_chorus = falses(N)
chorus_threshold = 0.1

for i in 1:N
    flashes = filter(t -> t > transient_time, flash_times[i])
    if length(flashes) > 0 && length(chorus_beats) > 0
        # Calculate this oscillator's average time delay to the nearest chorus beat
        mean_delay = mean([minimum(abs.(chorus_beats .- t)) for t in flashes])
        
        # If it usually flashes on-beat, it belongs to the Chorus
        if mean_delay <= chorus_threshold
            is_chorus[i] = true
        end
    end
end

# 2. Calculate spatial distances on the periodic 1D ring
dist_oo = Float64[] # Chorus-Chorus (o-o)
dist_aa = Float64[] # Character-Character (a-a)
dist_oa = Float64[] # Chorus-Character (a-o)

for i in 1:N
    for j in (i+1):N
        # Calculate shortest distance on a periodic domain
        d = abs(x[i] - x[j])
        d = min(d, L - d)
        
        if is_chorus[i] && is_chorus[j]
            push!(dist_oo, d)
        elseif !is_chorus[i] && !is_chorus[j]
            push!(dist_aa, d)
        else
            push!(dist_oa, d)
        end
    end
end

# 3. Plot the Probability Density Functions (PDF)
# We use normalize=:pdf to match the paper's y-axis
p3c = plot(title="Spatial Pairwise Distances",
           xlabel="Distance, r",
           ylabel="pdf",
           framestyle=:box,
           grid=false, dpi=200)

# Plot Character-Character (Orange)
if !isempty(dist_aa)
    histogram!(p3c, dist_aa, bins=30, normalize=:pdf, alpha=0.5, 
               color=:orange, linecolor=:orange, label="a ↔ a (Characters)")
end

# Plot Chorus-Chorus (Blue)
if !isempty(dist_oo)
    histogram!(p3c, dist_oo, bins=30, normalize=:pdf, alpha=0.5, 
               color=:blue, linecolor=:blue, label="o ↔ o (Chorus)")
end

# Plot Chorus-Character (Black)
if !isempty(dist_oa)
    histogram!(p3c, dist_oa, bins=30, normalize=:pdf, alpha=0.5, 
               color=:black, linecolor=:black, label="a ↔ o (Mixed)")
end

display(p3c)
savefig(p3c, "compare_3C_K2_$(K2)_K3_$(K3).pdf")


# ==========================================
# 9. Replicating Figure 3A (1D Spatial Delay Map - Snapshot)
# ==========================================
println("Generating Fig 3A: 1D Spatial Chimera Map (Snapshot)...")

x_vals = Float64[]
tau_vals = Float64[]

# Choose a specific time point after transient behavior to take a snapshot
snapshot_time = transient_time + 150.0

if length(chorus_beats) > 0
    # Find the nearest chorus beat to the snapshot time
    _, target_idx = findmin(abs.(chorus_beats .- snapshot_time))
    target_beat = chorus_beats[target_idx]
    
    println("Taking snapshot at chorus beat: t = $(round(target_beat, digits=2))")
    
    for i in 1:N
        if length(flash_times[i]) > 0
            # Find the flash for oscillator i closest to the target beat
            min_dist, flash_idx = findmin(abs.(flash_times[i] .- target_beat))
            
            # To ensure it belongs to the target beat, make sure the flash is within one natural cycle (e.g., 0.65s)
            if min_dist <= 0.65
                tau = flash_times[i][flash_idx] - target_beat
                push!(x_vals, x[i])
                push!(tau_vals, tau)
            end
        end
    end
else
    println("Warning: No chorus beats found for snapshot.")
end

# Create a scatter plot of position vs delay for this specific time snapshot
p3a = scatter(x_vals, tau_vals,
              zcolor=abs.(tau_vals), # Color by magnitude of delay
              markerstrokewidth=0,
              markersize=4,
              alpha=0.8,
              cmap=:turbo,           # A vibrant colormap
              title="Spatial Chimera Snapshot (t ≈ $(round(snapshot_time, digits=1))s)",
              xlabel="Spatial Position, x",
              ylabel="Phase Delay to Chorus, τ (s)",
              colorbar_title="|τ| (s)",
              legend=false,
              grid=true,
              framestyle=:box, dpi=200)

display(p3a)
savefig(p3a,"compare_3A_K2_$(K2)_K3_$(K3).pdf")