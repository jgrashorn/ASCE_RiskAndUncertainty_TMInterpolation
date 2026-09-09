using UncertaintyQuantification
using TransportMaps
using CairoMakie
using LaTeXStrings
using Random
include("src/interpolate_map.jl")

const FONT_SIZE = 20
const DEF_WIDTH = 900
const DEF_HEIGHT = 560

subplot_labels = ["a)", "b)", "c)", "d)"]
Random.seed!(42)

set_theme!(Theme(fontsize=FONT_SIZE, font="Computer Modern"))

println(Threads.nthreads())

p = [
        Parameter(10e3, :L), # [mm]
        Parameter(1e9, :I), # [mm^4]
        RandomVariable(Beta(20.0, 2.0), :a), # [-]
        RandomVariable(Weibull(6.5, 2), :f) # [kN]
    ]

E_min = 10.0
E_max = 200.0

E_true = [50.0, 130.0] # [GPa]

prior = RandomVariable(Uniform(E_min, E_max), :E) # [GPa]
logprior = x -> logpdf(prior, x)

N_samples = 1000
n_hybrid_samples = 1000

σ_data = 1.0

model = Model(df -> map(df -> df.f .* (df.a.*df.L).^2 ./ (6 .*df.E.*df.I) .*(3df.L - df.a .*df.L) + randn()*σ_data, eachrow(df)),:s)

hybrid_model = E -> begin
    df = UncertaintyQuantification.sample([p..., Parameter(E, :E)], n_hybrid_samples)
    UncertaintyQuantification.evaluate!(model, df)
    return df.s
end

n_data = 30

data_meas = [hybrid_model(E_true_) for E_true_ in E_true]
data_meas = [data_meas_[randperm(n_hybrid_samples)[1:n_data]] for data_meas_ in data_meas]

loglikelihood = (df, data) -> begin

    n = size(df, 1)
    lkl = zeros(n)

    Threads.@threads for i in 1:n
        s = hybrid_model(df.E[i])
        mb = s isa AbstractVector ? reshape(s, :, 1) : s
        L = LinearMap(mb)
        tm = PolynomialMap(size(mb, 2), 3, :normal, Softplus())
        TransportMaps.optimize!(tm, mb, L)
        map_ = ComposedMap(L, tm)
        lkl[i] = sum([log(TransportMaps.pullback(map_, [data[i]])) for i in axes(data,1)])
    end

    return lkl
end

E_values = Float64.([0.1, 0.2, 0.3, 0.4, 0.6, 1.0, 1.5, 2.0]).* 100.0

full_dfs = []
data = Vector{Vector{Float64}}()

for E in E_values
    df = hybrid_model(E)
    push!(data, df)
end

tms = map_interpolation_1d(E_values, data; order = 3)

tmcmc = TransitionalMarkovChainMonteCarlo([prior], 1000, 0)

tmcmc_samples_single = Vector{Any}(undef,2)
tmcmc_samples_full = Vector{Any}(undef,2)

@Threads.threads for i=axes(data_meas,1)
    tmcmc_samples_single_, S = bayesianupdating(df -> loglikelihood(df, data_meas[i][1]), tmcmc)
    tmcmc_samples_full_, S = bayesianupdating(df -> loglikelihood(df, data_meas[i]), tmcmc)

    tmcmc_samples_full[i] = tmcmc_samples_full_
    tmcmc_samples_single[i] = tmcmc_samples_single_
end

n_theta = 500

post_vec = map(data_meas_ -> begin
        post_vec_ = zeros(Float64, length(data_meas_), n_theta)
        lkl_vec = zeros(Float64, length(data_meas_), n_theta)
        theta_post = nothing
        for (i, data) in enumerate(data_meas_)
            global theta_post_
            lkl_vec[i,:], theta_post = condition_on_y(tms, data; n_theta=n_theta)
            if i==1
                post_vec_[i,:] = log.(lkl_vec[i,:]./ (sum(lkl_vec[i,:]) .* (theta_post[2]-theta_post[1])))
            else
                post_vec_[i,:] = log.(lkl_vec[i,:] .* exp.(post_vec_[i-1,:]) .* 1/(sum(lkl_vec[i,:] .* exp.(post_vec_[i-1,:])) .* (theta_post[2]-theta_post[1])))
            end
        end
        return post_vec_
    end, data_meas)

E_new = range(E_values[1], E_values[end], n_theta)
maps_new = [interpolate_map(tms, E) for E in E_new]
post_new = zeros(n_theta, length(E_new))

y_discr = range(minimum(minimum(data)), stop=maximum(maximum(data)), length=200)
pdf_vals_new = hcat([[TransportMaps.pullback(map_n, [x]) for x in y_discr] for map_n in maps_new]...)

with_theme(theme_latexfonts()) do

    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    ax = Axis(f[1, 1], xlabel = L"E\ [\mathrm{GPa}]", ylabel = L"y\ [\mathrm{mm}]", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
    cf = contourf!(f[1, 1], E_new, y_discr, pdf_vals_new', colormap=Reverse(:RdBu_4), levels=20)
    vlines!(f[1, 1], E_values, color=:black, linestyle=:dash, label=L"E_{\mathrm{train}}", linewidth=2)
    axislegend(ax, labelsize=FONT_SIZE)
    xlims!(ax,E_new[1]-.005,E_new[end]+.005)
    save("beam_example/BMU_beam_surface_interpolated.pdf", f)

    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    for i=1:2
        ax = Axis(f[1, i], xlabel = L"E\ [\mathrm{GPa}]", ylabel = L"\pi_{E \mid y}", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
        ll1 = lines!(f[1, i], E_new, exp.(post_vec[i][1,:]), color=:blue, linewidth=3)
        hi1 = hist!(f[1, i], tmcmc_samples_single[i].E, bins=30, color=:blue, alpha=0.5, normalization=:pdf)
        vl = vlines!(f[1, i], E_true[i], color=:red, linestyle=:dash, linewidth=3)
        
        ll2 = lines!(ax, E_new, exp.(post_vec[i][end,:]), color=:green, linestyle=:solid, linewidth=3)
        hi2 = hist!(ax, tmcmc_samples_full[i].E, bins=30, color=:green, alpha=0.5, normalization=:pdf)
        vl = vlines!(ax, E_true[i], color=:red, linestyle=:dash, label=L"E^{\mathrm{true}}", linewidth=3)
        if i==1
            axislegend(ax, [ll1, ll2, hi1, hi2, vl], [L"TM, $n_y = 1$", L"TM, $n_y = %$(n_data)$", L"TMCMC, $n_y = 1$", L"TMCMC, $n_y = %$(n_data)$", "True E"], labelsize=FONT_SIZE)
        end
        gl = GridLayout(f[1,i],
                tellwidth = false, tellheight = false,
                halign = :left, valign = :top)
        box = Box(gl[1, 1], color = (:white,1.0), strokevisible=false)
        lbl = Label(gl[1, 1], subplot_labels[i], padding = (2, 2, 2, 2),fontsize=FONT_SIZE*1.2, valign=:center, halign=:center)
    end
    save("beam_example/BMU_beam_TMCMC_Posterior.pdf", f)

    f = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    for i=1:2
        ax = Axis(f[1, i], xlabel = L"n_y\ [-]", ylabel = L"E\ [\mathrm{GPa}]", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
        contourf!(f[1, i], 1:length(data_meas[i]), E_new, exp.(post_vec[i]), colormap=Reverse(:RdBu_4), levels=20)
        lines!(f[1, i], 1:length(data_meas[i]), fill(E_true[i], length(data_meas[i])), color=:red, linestyle=:dash, label=L"\mathrm{True}\ E", linewidth=3)
        if i==1
            axislegend(ax, labelsize=FONT_SIZE)
        end
        gl = GridLayout(f[1,i],
                tellwidth = false, tellheight = false,
                halign = :left, valign = :top)
        box = Box(gl[1, 1], color = (:white,1.0), strokevisible=false)
        lbl = Label(gl[1, 1], subplot_labels[i], padding = (2, 2, 2, 2),fontsize=FONT_SIZE*1.2, valign=:center, halign=:center)
    end
    save("beam_example/BMU_beam_surface_multi_y.pdf", f)

    density_ranges = [extrema(exp.(posterior)) for posterior in post_vec]

    f = Figure(size = (DEF_WIDTH, DEF_HEIGHT))
    scale_factor = [9.0, 25.0]
    n_max = 30
    colormap = cgrad(:RdYlBu_10, n_max, rev = true)

    for i in 1:2
        ax = Axis(f[i, 1], xlabel = L"n_y", ylabel = L"E\ [\mathrm{GPa}]", xlabelsize = FONT_SIZE, ylabelsize = FONT_SIZE, xticklabelsize = FONT_SIZE, yticklabelsize = FONT_SIZE)
        n_max = length(data_meas[i])

        for n in 1:n_max
            density = exp.(post_vec[i][n, :])
            baseline = Point2f.(n, E_new)
            curve = Point2f.(n .+ density .* scale_factor[i], E_new)

            ridge = band!(
                ax, baseline, curve;
                color = density,
                colormap = colormap,
                colorrange = density_ranges[i],
                alpha = 0.75
            )
            lines!(
                ax, n .+ density .* scale_factor[i], E_new;
                color = density,
                colormap = colormap,
                colorrange = density_ranges[i],
                linewidth = 1
            )
        end

        hlines!(
            ax, E_true[i];
            color = :gray,
            linestyle = :dash,
            label = L"\mathrm{True}\ E",
            linewidth = 2
        )
        ylims!(ax, extrema(E_new)...)

        if i == 1
            axislegend(ax, labelsize = FONT_SIZE)
        end

        gl = GridLayout(f[i, 1],
                tellwidth = false, tellheight = false,
                halign = :left, valign = :top)
        box = Box(gl[1, 1], color = (:white,1.0), strokevisible=false)
        lbl = Label(gl[1, 1], subplot_labels[i], padding = (2, 2, 2, 2),fontsize=FONT_SIZE*1.2, valign=:center, halign=:center)

    end

    # for i in 1:2
    #     Colorbar(
    #         f[2, i];
    #         colormap = colormap,
    #         limits = density_ranges[i],
    #         label = L"\pi_{E \mid y_{1:n_y}}",
    #         vertical = false
    #     )
    # end

    display(f)
    save("beam_example/BMU_beam_pdfs.png", f)
end 