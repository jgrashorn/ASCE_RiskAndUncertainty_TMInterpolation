using BSplineKit
using Optim
using CairoMakie

struct map_interpolation_1d
    param_values::Vector{Float64}
    maps::Vector{ComposedMap}
    interpolants::Vector{}
    xᵢ::Vector{Float64} # integration points in reference space

    # Constructor
    function map_interpolation_1d(param_values::Vector{Float64}, out_samples::Vector{<:AbstractVecOrMat{Float64}}; order::Int = 4)

        maps = build_maps(out_samples, order)
        integration_vals = Vector{}()
        interpolants = Vector{}()

        if length(param_values) == 1
            error("Not enouth training points!")
        end

        map_params = hcat([vcat(map_n.linearmap.μ..., map_n.linearmap.σ..., getcoefficients(map_n.polynomialmap)...) for map_n in maps]...)

        bsplineorder = length(param_values)==2 ? 2 : 3

        for i in axes(map_params, 1)
            itp = BSplineKit.interpolate(param_values, map_params[i,:], BSplineKit.BSplineOrder(bsplineorder))
            push!(interpolants, itp)
        end

        return new(param_values, maps, interpolants)
    end
end

function interpolate_integration_points(tmi::map_interpolation_1d, param_value::Float64)

    interpolated_vals = Vector{Float64}()

    for itp in tmi.interpolants
        val = itp(param_value)
        push!(interpolated_vals, val)
    end

    return interpolated_vals

end

function interpolate_map(tmi::map_interpolation_1d, param_value::Float64)

    # integration_points = interpolate_integration_points(tmi, param_value)
    parameters = interpolate_integration_points(tmi, param_value)
    idx = argmin(abs.(tmi.param_values .- param_value))

    dims = size(tmi.maps[1].linearmap.μ)[1]

    map_n = deepcopy(tmi.maps[idx])
    setparameters!(map_n.linearmap, parameters[1:dims], parameters[dims+1:2*dims])
    setcoefficients!(map_n.polynomialmap, parameters[2*dims+1:end])

    return map_n
end

function condition_on_y(tmi::map_interpolation_1d, y_new::Vector{Float64}; n_theta::Int = 100)

    theta_new = range(minimum(tmi.param_values), stop=maximum(tmi.param_values), length=n_theta)
    map_i = [interpolate_map(tmi, θ) for θ in theta_new]

    post = zeros(Float64, length(theta_new))

    for (i, m) in enumerate(map_i)
        post[i] = TransportMaps.pullback(m, y_new)
    end

    return post, theta_new
end

function condition_on_y(tmi::map_interpolation_1d, y_new::Float64; n_theta::Int = 100)
    condition_on_y(tmi, [y_new]; n_theta=n_theta)
end

function kl_divergence_slices(pdf_approx::AbstractMatrix, pdf_reference::AbstractMatrix; y_grid::Union{Nothing,AbstractVector,AbstractRange}=nothing, normalize::Bool=true, ϵ::Float64=eps(Float64))
    size(pdf_approx) == size(pdf_reference) || error("pdf matrices must have the same size")

    if y_grid !== nothing
        length(y_grid) == size(pdf_approx, 1) || error("y_grid length must match the number of rows in the pdf matrices")
    end

    function trapz_local(x::AbstractVector, y::AbstractVector)
        length(x) == length(y) || error("x and y must have the same length")
        n = length(x)
        n >= 2 || error("trapz requires at least two points")

        s = zero(promote_type(eltype(x), eltype(y)))
        for i in 1:(n - 1)
            s += (x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2
        end
        return s
    end

    kl_vals = zeros(Float64, size(pdf_approx, 2))

    for j in axes(pdf_approx, 2)
        p = max.(Float64.(pdf_approx[:, j]), ϵ)
        q = max.(Float64.(pdf_reference[:, j]), ϵ)

        if normalize
            if y_grid === nothing
                p ./= sum(p)
                q ./= sum(q)
            else
                p ./= trapz_local(y_grid, p)
                q ./= trapz_local(y_grid, q)
            end
        end

        integrand = p .* log.(p ./ q)
        kl_vals[j] = y_grid === nothing ? sum(integrand) : trapz_local(y_grid, integrand)
    end

    return kl_vals
end

function build_maps(out_samples::Vector{<:AbstractVecOrMat{Float64}}, order)

    tms = Vector{ComposedMap}(undef, length(out_samples))

    dim = size(out_samples[1], 2)

    Threads.@threads for i in eachindex(out_samples)
        samples = out_samples[i]
        mb = isa(samples, Vector{Float64}) ? reshape(samples, length(samples), 1) : samples
        # println(mb)
        L = LinearMap(mb)
        tm = PolynomialMap(dim, order, :normal, Softplus())
        TransportMaps.optimize!(tm, mb, L)
        tms[i] = ComposedMap(L, tm)
    end

    return tms

end