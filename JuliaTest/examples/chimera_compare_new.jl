using Pkg; Pkg.activate("/Users/chku8451/Library/CloudStorage/OneDrive-UCB-O365/dissertation/second_project/env")
using FFTW
using Plots
using Distributions
using Statistics
using StatsBase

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
T = 550          # Run until T=550
n_steps = round(Int, T / dt)

K2 = 2.0       
K3 = 9.0          
ell = 1.0         
Δ = 1.0           # Spread of frequencies

# CRITICAL CHANGE: Non-zero mean frequency so the system continuously "flashes"
# A period of ~0.65 seconds means omega_0 = 2*pi / 0.65
ω_0 = 2 * π / 0.65 

Gfun(r) = exp(-abs(r)/ell) / (2 * ell)

# Initial conditions (Random phases to allow chimera formation)
θ = rand(Uniform(0, 2π), N)
ω = clamp.(rand(Cauchy(ω_0, Δ), N), ω_0 - 10.0, ω_0 + 10.0)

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
for t in 1:n_steps
    global prev_global_phase
    current_time = t * dt
    
    # Track integer cycles before the step
    prev_cycles = floor.(Int, θ ./ (2π))
    
    Z1 = conv_periodic_fft(exp.(im .* θ), Gfun, L)
    Z2 = conv_periodic_fft(exp.(2im .* θ), Gfun, L)
    
    H_full = K2 .* Z1 .+ K3 .* Z2 .* conj.(Z1)
    
    dθ = ω .+ imag.(H_full .* exp.(-im .* θ))
    θ .+= dt .* dθ
    
    # Track integer cycles after the step
    curr_cycles = floor.(Int, θ ./ (2π))
    
    # If the cycle count increased, a flash occurred!
    for i in 1:N
        if curr_cycles[i] > prev_cycles[i]
            push!(flash_times[i], current_time)
        end
    end
    
    # Define the "Chorus Beat" using the global mean phase
    Z_global = mean(exp.(im .* θ))
    curr_global_phase = angle(Z_global)
    
    # If global phase crosses from negative to positive, the chorus flashes
    if prev_global_phase < 0 && curr_global_phase >= 0
        push!(chorus_beats, current_time)
    end
    prev_global_phase = curr_global_phase
end

# ==========================================
# 5. Extracting Tau and Delta-Tau (Mirroring Fig 2C)
# ==========================================
println("Calculating phase delays (Tau) and stability (Delta-Tau)...")

taus = Float64[]
delta_taus = Float64[]

# We ignore the first few seconds to let transients die out
transient_time = 500.0 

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
savefig(p, "rep_2C_K2_$(K2)_K3_$(K3).pdf")


# ==========================================
# 7. Classifying Flashes & Recreating Fig 1F
# ==========================================
println("Classifying flashes into Chorus and Characters...")

# Define a time window around the chorus beat to classify a flash as "chorus"
# The paper's flash duration is ~20-30ms. We use a +/- tolerance of 0.05s.
tolerance = 0.05 

chorus_flashes = Float64[]
character_flashes = Float64[]

# Categorize every flash recorded in the simulation
all_flashes = reduce(vcat, flash_times)
for t in all_flashes
    if isempty(chorus_beats)
        push!(character_flashes, t)
        continue
    end
    
    # Find distance to the nearest chorus beat
    dist, _ = findmin(abs.(chorus_beats .- t))
    
    if dist <= tolerance
        push!(chorus_flashes, t)
    else
        push!(character_flashes, t)
    end
end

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
           label="Chorus (χ_o)",
           xlim=(530, 550))
           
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
# 8. Replicating Figure 2A (Power Spectra)
# ==========================================
println("Generating Fig 2A: Power Spectra from binned data...")

# Calculate sampling frequency directly from your existing bin_width
# (Make sure bin_width = 0.05 in Section 7 so we can resolve up to 10 Hz!)
fs = 1.0 / bin_width 

# Step 1: Remove the mean (DC component) from the counts to prevent a massive spike at 0 Hz
chorus_signal = chorus_counts .- mean(chorus_counts)
character_signal = character_counts .- mean(character_counts)

# Step 2: Perform FFT
N_fft = length(chorus_signal)
F_chorus = fft(chorus_signal)
F_character = fft(character_signal)

# Calculate frequencies corresponding to FFT output bins
freqs = fftfreq(N_fft, fs)

# Step 3: Extract positive frequencies up to 10 Hz
pos_idx = findall(x -> 0 < x <= 10.0, freqs)
f_plot = freqs[pos_idx]

# Calculate Power |FFT|^2 and take log10 (adding a small epsilon to avoid log(0) errors)
P_chorus = log10.(abs.(F_chorus[pos_idx]).^2 .+ 1e-10)
P_character = log10.(abs.(F_character[pos_idx]).^2 .+ 1e-10)

# Shift the spectra so the peaks align near 0 (mimicking the paper's normalized y-axis)
P_chorus .-= maximum(P_chorus)
P_character .-= maximum(P_character)

# Step 4: Plotting the stacked spectra
# Top plot for Chorus
p_chorus = plot(f_plot, P_chorus, 
                color=:steelblue, 
                fill=(minimum(P_chorus), 0.5, :steelblue), 
                label="", 
                ylabel="Log P",
                xlims=(0, 5),
                grid=false,
                framestyle=:box)

# Bottom plot for Characters
p_char = plot(f_plot, P_character, 
              color=:orangered, 
              fill=(minimum(P_character), 0.5, :orangered),
              label="", 
              xlabel="f (Hz)", 
              ylabel="Log P",
              xlims=(0,  5),
              grid=false,
              framestyle=:box)

# Combine into a 2-subplot layout to mimic Figure 2A
p2A = plot(p_chorus, p_char, layout=(2, 1), size=(500, 400))

display(p2A)
savefig(p2A, "replicate_2A_K2_$(K2)_K3_$(K3).pdf")