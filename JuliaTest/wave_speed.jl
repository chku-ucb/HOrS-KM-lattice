using Pkg
Pkg.activate("/Users/chku8451/Library/CloudStorage/OneDrive-UCB-O365/dissertation/second_project/env")
using Plots
include("utils.jl")

N = 100
L = 10.0
dx = L / N
x = (0:N-1) .* dx

dt = 0.01
T = 100.0
n_steps = round(Int, T / dt)

K2 = 0.575
K3 = 8.0
ell = 0.1
Δ = 0.1 # Guessing Delta so K2/2 - Delta > 0
ω_0 = 0.0

Gfun(r) = exp(-abs(r)/ell) / (2 * ell)

# Initial condition
r_oa = zeros(ComplexF64, N)
# Half 0, Half 0.7
r_oa[26:75] .= 0.7 

params_oa = (L=L, K2=K2, K3=K3, Δ=Δ, ω_0=ω_0, Gfun=Gfun)

# To measure speed, we can track the front position. 
# Front position could be defined as the point where |r| = 0.35.
front_positions = Float64[]
times = Float64[]

for t in 0:n_steps
    global r_oa
    r_oa = RK4_solve(:OA, r_oa, params_oa, dt)
    
    if t % 10 == 0
        amp = abs.(r_oa)
        # Find the index where amplitude crosses 0.35
        crossings = findall(diff(sign.(amp .- 0.35)) .!= 0)
        if length(crossings) >= 1
            push!(front_positions, x[crossings[1]])
            push!(times, t * dt)
        end
    end
end

if length(front_positions) > 10
    # calculate speed
    speed = abs(front_positions[end] - front_positions[1]) / (times[end] - times[1])
    println("Measured speed: ", speed)
else
    println("Could not measure speed, front didn't propagate clearly.")
end

# Theory
v_theory_ell = 2 * sqrt(abs(Δ - K2/2) * (ell^2/2) * K2)
v_theory_L = 2 * sqrt(abs(Δ - K2/2) * (L^2/2) * K2)
println("v_theory using ell: ", v_theory_ell)
println("v_theory using L: ", v_theory_L)

