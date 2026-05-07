using FFTW

"""
    conv_periodic_fft(f::AbstractVector, Gfun::Function, L::Real)

Computes the periodic convolution of a function `f` with a kernel `Gfun` 
over a domain of length `L` using FFT.
"""
function conv_periodic_fft(f::AbstractVector, Gfun::Function, L::Real)
    N = length(f)
    dx = L / N
    x = (0:N-1) .* dx
    
    # Sample the kernel G at periodic distances
    r = min.(x, L .- x)
    g = Gfun.(r)
    
    # Circular convolution via FFT, multiply by dx for integration
    u = dx .* ifft(fft(f) .* fft(g))
    
    # Clean up small imaginary parts if inputs are strictly real
    if eltype(f) <: Real && eltype(g) <: Real
        return real(u)
    end
    return u
end

"""
    RK4_solve(model::Symbol, u, params, dt)

Advances the state `u` by one time step `dt` using the 4th order Runge-Kutta method.
`model` can be either `:OA` (Ott-Antonsen ansatz) or `:Kuramoto` (Full Kuramoto model).

`params` is expected to be a NamedTuple (or struct) with the required parameters:
- For `:OA`: `L`, `K2`, `K3`, `Δ`, `ω_0`, `Gfun`
- For `:Kuramoto`: `L`, `K2`, `K3`, `ω`, `Gfun`
"""
function RK4_solve(model::Symbol, u, params, dt)
    L = params.L
    K2 = params.K2
    K3 = params.K3
    Gfun = params.Gfun

    if model == :OA
        Δ = params.Δ
        ω_0 = params.ω_0
        
        f = (val) -> begin
            R1 = conv_periodic_fft(val, Gfun, L)
            ρ3 = conv_periodic_fft(val.^2, Gfun, L)
            R3 = ρ3 .* conj.(R1) 
            H = K2 .* R1 .+ K3 .* R3
            return -(Δ - im*ω_0) .* val .- 0.5 .* conj.(H) .* (val.^2) .+ 0.5 .* H
        end
    elseif model == :Kuramoto
        ω = params.ω
        
        f = (val) -> begin
            Z1 = conv_periodic_fft(exp.(im .* val), Gfun, L)
            Z2 = conv_periodic_fft(exp.(2im .* val), Gfun, L)
            H_full = K2 .* Z1 .+ K3 .* Z2 .* conj.(Z1)
            return ω .+ imag.(H_full .* exp.(-im .* val))
        end
    else
        error("Unknown model: choose :OA or :Kuramoto")
    end

    k1 = f(u)
    k2 = f(u .+ (dt/2) .* k1)
    k3 = f(u .+ (dt/2) .* k2)
    k4 = f(u .+ dt .* k3)
    
    return u .+ (dt/6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
end
