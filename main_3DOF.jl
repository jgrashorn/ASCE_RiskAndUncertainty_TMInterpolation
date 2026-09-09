using UncertaintyQuantification
using TransportMaps
using CairoMakie
using LaTeXStrings
using Random
using DataFrames

include("src/interpolate_map.jl")
include("src/dyn_model.jl")
include("src/utils.jl")

Random.seed!(42)

const FONT_SIZE = 20
const DEF_WIDTH = 900
const DEF_HEIGHT = 560

n_data = 20
n_hybrid_samples = 5000
k_idx = 2

k = [1200.0, 1000.0, 750.0]
COV_k = 0.1 # coefficient of variation of the aleatory stiffnesses
k_symb = [:k1, :k2, :k3]
m = [10.0, 20.0, 30.0]

COV_data = 0.01
# σ_data = 0.0

p_aleatory = [
        Parameter(m[1], :m1),
        Parameter(m[2], :m2),
        Parameter(m[3], :m3),
        [RandomVariable(Normal(k[i], k[i]*COV_k), k_symb[i]) for i in filter(a->a≠k_idx,1:3)]...
    ]

freqs = calculate_frequencies(k, m)

inner_model = df -> begin
    out_ = calculate_frequencies([df.k1, df.k2, df.k3], [df.m1, df.m2, df.m3])
    mvn = MvNormal(out_,(Diagonal(COV_data.*abs.(out_)).^2))
    return rand(mvn,1)
end

freq_model = Model(df -> map(df -> inner_model(df), eachrow(df)), :freqs)

hybrid_model = k -> begin
    df_ = UncertaintyQuantification.sample([p_aleatory..., RandomVariable(Normal(k, k*COV_k), k_symb[k_idx])], n_hybrid_samples)
    UncertaintyQuantification.evaluate!(freq_model, df_)
    return Matrix(hcat(df_.freqs...)')
end

meas_full = hybrid_model(k[k_idx])

meas = meas_full[randperm(n_hybrid_samples)[1:n_data], :]

k_values = collect(range(500.0, 2000.0, 10))

data = Vector{Matrix{Float64}}()

for k_ in k_values
    df_ = hybrid_model(k_)
    push!(data, df_)
end

@time tms = map_interpolation_1d(k_values, data; order = 3)

k_new = range(500.0, 2000.0, 100)

n_theta = 200

@time tmi = [interpolate_map(tms, k_) for k_ in k_new]
@time lkl, theta_vec = condition_on_y(tms, meas[1, :]; n_theta=n_theta)

lkl_vec = zeros(Float64, size(meas,1), n_theta)
post_vec = zeros(Float64, size(meas,1), n_theta)

theta_post = nothing

@time begin
    for i in axes(meas,1)
        global theta_post
        meas_ = meas[i,:]

        lkl_vec[i,:], theta_post = condition_on_y(tms, meas_; n_theta=n_theta)
        if i==1
            post_vec[i,:] = log.(lkl_vec[i,:]./ (sum(lkl_vec[i,:]) .* (theta_post[2]-theta_post[1])))
        else
            post_vec[i,:] = log.(lkl_vec[i,:] .* exp.(post_vec[i-1,:]) .* 1/(sum(lkl_vec[i,:] .* exp.(post_vec[i-1,:])) .* (theta_post[2]-theta_post[1])))
        end
    end
end

## TMCMC

prior = RandomVariable(Uniform(500.0,2000.0), k_symb[k_idx])

function gauss_loglikelihood(s, data::Matrix{Float64})
    μ, Σ = mean(s, dims=1), cov(s, dims=1)
    d = size(s, 2)
    log_norm = -0.5 * d * log(2π) - 0.5 * logdet(Σ)
    logK = sum([logpdf(MvNormal(vec(μ), Σ), data[i,:]) for i in axes(data,1)])
    # return log_norm + logsumexp(logK) - log(size(s, 1))
    return logK
end

function gauss_loglikelihood(s, data::Vector{Float64})
    μ, Σ = mean(s, dims=1), cov(s, dims=1)
    d = size(s, 2)
    log_norm = -0.5 * d * log(2π) - 0.5 * logdet(Σ)
    logK = logpdf(MvNormal(vec(μ), Σ), data)
    # return log_norm + logsumexp(logK) - log(size(s, 1))
    return logK
end

loglikelihood = (df, data) -> begin

    n = size(df, 1)
    lkl = zeros(n)

    for i in 1:n
        s = hybrid_model(df[i, k_symb[k_idx]])
        mb = s isa AbstractVector ? reshape(s, :, 1) : s
        lkl[i] = gauss_loglikelihood(s, data)
        # lkl[i] = gmm_loglikelihood(s, data)
    end

    return lkl
end

tmcmc = TransitionalMarkovChainMonteCarlo([prior], 1000, 0)
tmcmc_samples_full, S = bayesianupdating(df -> loglikelihood(df, meas), tmcmc)
tmcmc_samples_single, S = bayesianupdating(df -> loglikelihood(df, meas[1,:]), tmcmc)

## "analytical" likelihood
df_theta = DataFrame(k_symb[k_idx] => theta_vec)
analytical_logl = loglikelihood(df_theta, meas[1,:])

## model predictions
freq_out = hybrid_model(k[k_idx])
freq_out_2 = hybrid_model(k[k_idx]*1.1)

## Plotmatrix of frequencies
with_theme(theme_latexfonts()) do
    f = Figure(size=(DEF_WIDTH*1.5, DEF_HEIGHT*1.5))
    mainax = f[1,1] = GridLayout()

    p1 = nothing
    p2 = nothing

    ax = Vector{Any}()

    for i=1:3
        for j=1:i
            xl_ = i==3 ? L"f_%$i" : ""
            if i==j
                yl_ = j==1 ? L"p(f_%$i)" : ""
                ax_ = Axis(mainax[i, i], xlabel = xl_, ylabel = yl_, xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
                hist!(ax_, freq_out[:,i], bins=30, color=:blue, alpha=0.5, normalization=:pdf)
                hist!(ax_, freq_out_2[:,i], bins=30, color=:red, alpha=0.5, normalization=:pdf)
                push!(ax, ax_)
            else
                yl_ = j==1 ? L"f_%$j" : ""
                ax_ = Axis(mainax[i, j], xlabel = xl_, ylabel = yl_, xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
                p1 = plot!(ax_, freq_out[:,j], freq_out[:,i], color=:blue, alpha=0.5)
                p2 = plot!(ax_, freq_out_2[:,j], freq_out_2[:,i], color=:red, alpha=0.5)
                push!(ax, ax_)
            end
        end
    end
    colgap!(mainax, 5)
    rowgap!(mainax, 5)
    leg = Legend(mainax[1,2], [p1, p2], [L"\mu_{k_%$(k_idx)}^1", L"\mu_{k_%$(k_idx)}^2"], labelsize=FONT_SIZE)
    leg.tellwidth = false
    display(f)
end

## Plotting of posterior distribution of k, single data point
with_theme(theme_latexfonts()) do
    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    ax = Axis(f[1, 1], xlabel = L"\mu_{k_%$(k_idx)}\ \left[\frac{\mathrm{N}}{\mathrm{m}}\right]", ylabel = L"\pi_{\mu_{k_%$(k_idx)} \mid Y}", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
    ll1 = lines!(f[1, 1], theta_vec, lkl ./ (sum(lkl.* (theta_vec[2] .- theta_vec[1]))), color=:blue, linewidth=2)
    # lla = lines!(f[1, 1], theta_vec, exp.(analytical_logl) ./ (sum(exp.(analytical_logl) .* (theta_vec[2] .- theta_vec[1]))), color=:green, linewidth=2)
    hi1 = hist!(f[1, 1], tmcmc_samples_single[!,k_symb[k_idx]], bins=30, color=:blue, alpha=0.5, normalization=:pdf)
    vl = vlines!(f[1, 1], [k[k_idx]], color=:red, linestyle=:dash, label=L"\mu_{k_%$(k_idx)}^{\mathrm{true}}", linewidth=3)

    ll2 = lines!(ax, theta_vec, exp.(post_vec[end,:]), color=:green, linestyle=:solid, linewidth=2)
    # lla = lines!(f[1, 1], theta_vec, exp.(analytical_logl) ./ (sum(exp.(analytical_logl) .* (theta_vec[2] .- theta_vec[1]))), color=:green, linewidth=2)
    hi2 = hist!(ax, tmcmc_samples_full[!,k_symb[k_idx]], bins=30, color=:green, alpha=0.5, normalization=:pdf)
    vl = vlines!(ax, [k[k_idx]], color=:red, linestyle=:dash, label=L"\mu_{k_%$(k_idx)}^{\mathrm{true}}", linewidth=3)
    axislegend(ax, [ll1, ll2, hi1, hi2, vl], [L"TM, $n_y = 1$", L"TM, $n_y = %$(n_data)$", L"TMCMC, $n_y = 1$", L"TMCMC, $n_y = %$(n_data)$", L"\mu_{k_%$(k_idx)}^{\mathrm{true}}"], labelsize=FONT_SIZE)
    save("3DOF_example/BMU_3DOF_posterior_full.pdf", f)
end
# display(f)

## Output plotting
with_theme(theme_latexfonts()) do
    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    ax = Axis(f[1, 1], xlabel = L"\mu_{k_%$(k_idx)}\ \left[\frac{\mathrm{N}}{\mathrm{m}}\right]", ylabel = L"f_1(\mu_{k_%$(k_idx)}) \frac{\mathrm{N}}{\mathrm{m}}", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
    plot!(f[1, 1], meas[:, 1], meas[:, 2], meas[:, 3], color=:blue, alpha=0.5, label="Measurements")
    display(f)
end
## Sequential updating
with_theme(theme_latexfonts()) do
    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    ax = Axis(f[1, 1], xlabel = L"n_y", ylabel = L"\mu_{k_%$(k_idx)}\ \left[\frac{\mathrm{N}}{\mathrm{m}}\right]", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
    contourf!(f[1, 1], 1:size(meas,1), theta_post, exp.(post_vec), colormap=Reverse(:RdBu_4), levels=20)
    lines!(f[1, 1], 1:size(meas,1), fill(k[k_idx], size(meas,1)), color=:red, linestyle=:dash, label=L"\mathrm{True}\ \mu_{k_%$(k_idx)}", linewidth=3)
    axislegend(ax, labelsize=FONT_SIZE)
    save("3DOF_example/BMU_3DOF_surface_multi_y_$(k[k_idx]).pdf", f)

    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    ax = Axis(f[1, 1], xlabel = L"n_y", ylabel = L"\log \pi_{\mu_{k_%$(k_idx)} \mid y}(\mu_{k_%$(k_idx)} \mid \hat{y})", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
    contourf!(f[1, 1], 1:size(meas,1), theta_post, post_vec, colormap=Reverse(:RdBu_4), levels=20)
    lines!(f[1, 1], 1:size(meas,1), fill(k[k_idx], size(meas,1)), color=:red, linestyle=:dash, label=L"\mathrm{True}\ \mu_{k_%$(k_idx)}", linewidth=3)
    axislegend(ax, labelsize=FONT_SIZE)
    # save("3DOF_example/BMU_3DOF_surface_multi_logy_$(k[k_idx]).pdf", f)
end

with_theme(theme_latexfonts()) do 
    density_ranges = extrema(exp.(post_vec))

    f = Figure(size = (DEF_WIDTH, DEF_HEIGHT))
    scale_factor = 70.0
    n_max = n_data
    colormap = cgrad(:RdYlBu_10, n_max, rev = true)

    ax = Axis(f[1, 1], xlabel = L"n_y", ylabel = L"\mu_{k_%$(k_idx)}\ \left[\frac{\mathrm{N}}{\mathrm{m}}\right]", xlabelsize = FONT_SIZE, ylabelsize = FONT_SIZE, xticklabelsize = FONT_SIZE, yticklabelsize = FONT_SIZE)

    for n in 1:n_max
        density = exp.(post_vec[n, :])
        baseline = Point2f.(n, theta_post)
        curve = Point2f.(n .+ density .* scale_factor, theta_post)

        ridge = band!(
            ax, baseline, curve;
            color = density,
            colormap = colormap,
            colorrange = density_ranges,
            alpha = 0.75
        )
        lines!(
            ax, n .+ density .* scale_factor, theta_post;
            color = density,
            colormap = colormap,
            colorrange = density_ranges,
            linewidth = 1
        )
    end

    hlines!(
        ax, k[k_idx];
        color = :gray,
        linestyle = :dash,
        label = L"\mathrm{True}\ \mu_{k_%$(k_idx)}",
        linewidth = 2
    )
    ylims!(ax, extrema(theta_post)...)

    display(f)
    save("3DOF_example/BMU_3DOF_pdfs.png", f)
    
end

## output paths
fig = plot_output_paths(tms, 
                collect(theta_post);
                bounds = [(0.12, 0.16), (0.5, 0.59), (0.65, 0.85)],
                discr=25,
                cmap=Reverse(:RdBu_4),
                FONT_SIZE=FONT_SIZE,
                axislabels=ω->L"\omega_%$(ω)",
                # data=meas[1, :],
                k_idx=k_idx
            )
save("3DOF_example/BMU_3DOF_output_path.pdf", fig)
display(fig)
## animation!
# n_frames = 100
# theta_plot = range(800.0, 1500.0, n_frames)
# figs = Array{Figure,1}(undef, n_frames)

# @Threads.threads for i in 1:n_frames
#     figs[i] = plot_output_marginals(tms, theta_plot[i]; bounds=[(0.12, 0.16), (0.5, 0.59), (0.65, 0.85)])
# end

# fig = figs[1]

# for (i, fig) in enumerate(figs)
#     save("3DOF_example/gif/frame_$(lpad(i, 4, '0')).png", fig)
# end

# record(fig, "evolution.gif", 1:length(figs); framerate=15) do t
#     fig = figs[t]
# end