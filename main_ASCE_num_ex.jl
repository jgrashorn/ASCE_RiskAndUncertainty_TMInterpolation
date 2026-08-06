using UncertaintyQuantification
using TransportMaps
using DataFrames
using LaTeXStrings
using CairoMakie
using Random

include("src/interpolate_map.jl")
include("src/utils.jl")

Random.seed!(42)

const FONT_SIZE = 20
const DEF_WIDTH = 900
const DEF_HEIGHT = 560

NSIM_VALUES = [100, 1000, 10000]
# NSIM_VALUES = [10000]
ILLUSTRATION_NSIM_INDEX = length(NSIM_VALUES)
σ_data = 0.5
n_interp = 5

γ_true = 2.5
n_data = 20

y_meas = 2.5

example_pdf(y, γ) = 0.5 .* pdf(Normal(γ + (γ - 2.5)^2, σ_data), y) .+ 0.5 .* pdf(Normal(γ - (γ - 2.5)^2, σ_data), y)

fc = df -> begin
    result = fill((df.γ .- 2.5)^2, length(df.a))
    signs = rand([-1, 1], size(result))
    result .*= signs
    result .+= df.a
    return result
end

rndmodel = df -> begin
    b = [fc(df_) for df_ in eachrow(df)]
    return b
end

γ_vec = collect(range(0.0, stop=5.0, length=n_interp))
γ_new = range(minimum(γ_vec), stop=maximum(γ_vec), length=100)
y_discr = range(-10.0, stop=10.0, length=200)

pdf_vals_verify = hcat([[example_pdf(x, y) for x in y_discr] for y in γ_new]...)
pdf_vals_verify_plot = align_plot_matrix(γ_new, y_discr, pdf_vals_verify)

df_template = DataFrame(γ=γ_vec, σ=fill(σ_data, length(γ_vec)))

kl_curves = Vector{Vector{Float64}}()
pdf_vals_new_by_nsim = Dict{Int, Matrix{Float64}}()

selected_nsim = NSIM_VALUES[ILLUSTRATION_NSIM_INDEX]
selected_tms = nothing
selected_pdf_vals_new = nothing
selected_pdf_vals_orig = nothing

for nsim in NSIM_VALUES
    samplemodel = df -> [rand(Normal(df_.γ, df_.σ), nsim) for df_ in eachrow(df)]

    df_run = deepcopy(df_template)
    df_data = DataFrame(γ = γ_true, σ = σ_data)

    m_a = Model(samplemodel, :a)
    m_b = Model(rndmodel, :b)
    UncertaintyQuantification.evaluate!([m_a, m_b], df_run)
    UncertaintyQuantification.evaluate!([m_a, m_b], df_data)

    data_meas = df_data.b[1][randperm(nsim)[1:n_data]]

    data = [row.b for row in eachrow(df_run)]
    tms = map_interpolation_1d(γ_vec, data; order=6)
    maps = [interpolate_map(tms, γ) for γ in γ_new]

    post_approx, theta_post = condition_on_y(tms, y_meas; n_theta=length(γ_new))
    post_analytical = [example_pdf(y_meas[1], γ) for γ in γ_new]

    pdf_vals_new = hcat([[TransportMaps.pullback(map_n, [x]) for x in y_discr] for map_n in maps]...)
    pdf_vals_orig = hcat([[TransportMaps.pullback(map_n, [x]) for x in y_discr] for map_n in tms.maps]...)
    pdf_vals_new_by_nsim[nsim] = Matrix{Float64}(pdf_vals_new)

    pdf_vals_new_plot = align_plot_matrix(γ_new, y_discr, pdf_vals_new)
    pdf_vals_diff_plot = abs.(pdf_vals_new_plot .- pdf_vals_verify_plot)
    shared_colorrange = (
        min(minimum(pdf_vals_new_plot), minimum(pdf_vals_verify_plot)),
        max(maximum(pdf_vals_new_plot), maximum(pdf_vals_verify_plot)),
    )

    with_theme(theme_latexfonts()) do

        save_joined_heatmap_with_training_lines(
            γ_new,
            y_discr,
            pdf_vals_new_plot,
            pdf_vals_verify_plot,
            pdf_vals_diff_plot,
            γ_vec,
            "ASCE_numerical_example/testfct_map_interpolation_nsim$(nsim).pdf",
            L"p(y|\gamma)",
            colorrange=shared_colorrange,
        )

        save_posterior_interpolation_plot(
            "ASCE_numerical_example/testfct_map_interpolation_posterior_nsim$(nsim).pdf",
            γ_new,
            y_discr,
            y_meas,
            post_approx,
            post_analytical,
            pdf_vals_verify_plot,
        )

        push!(kl_curves, kl_divergence_slices(pdf_vals_new, pdf_vals_verify; y_grid=y_discr))
    end

    if nsim == selected_nsim
        selected_tms = tms
        selected_pdf_vals_new = pdf_vals_new
        selected_pdf_vals_orig = pdf_vals_orig
    end
end