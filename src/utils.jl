function calculate_marginals(tmi, param_value; discr::Int=100, bounds::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing)

    tm = interpolate_map(tmi, param_value)

    ndim = numberdimensions(tm)
    plot_x = []

    if !isnothing(bounds)
        plot_x = [
            range(bounds[i][1], bounds[i][2], discr)
            for i in axes(bounds, 1)
        ]
    else
        plot_x = [
            range(tm.linearmap.μ[i] - 3*tm.linearmap.σ[i],
                  tm.linearmap.μ[i] + 3*tm.linearmap.σ[i],
                  discr) for i in range(1,ndim)
            ]
    end

    f_ = map(t -> TransportMaps.pullback(tm, collect(t)), Iterators.product(plot_x...))

    p = Array{AbstractArray{Float64}}(undef,ndim,ndim)

    nplt = sum(1:ndim)
    idx = []

    for i in 1:ndim
        for j in 1:ndim
            if i >= j
                push!(idx, [i,j])
            end
        end
    end

    @Threads.threads for idx_ in idx
        i = idx_[1]
        j = idx_[2]

        if i == j
            # 1D marginal
            dims = Tuple(k for k in 1:ndim if k != i)
            Δ = [step(x) for x in plot_x]

            weight = prod(Δ[k] for k in dims)
            p[i,i] = vec(sum(f_, dims=dims) .* weight)

        elseif i > j
            # 2D marginal
            dims = Tuple(k for k in 1:ndim if k != i && k != j)
            Δ = [step(x) for x in plot_x]

            weight = prod(Δ[k] for k in dims)
            p_ = sum(f_, dims=dims) .* weight

            p[i,j] = dropdims(p_; dims = dims)
        end
    end

    return p, plot_x
end

function plot_output_marginals(tmi::map_interpolation_1d, param_value::Float64; f::Union{Nothing,Figure}=nothing, discr::Int=100, FIGSIZE=(800,600), bounds::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing)
    if isnothing(f)
        f = Figure(size=FIGSIZE)
    end
    p, plot_x = calculate_marginals(tmi, param_value; discr=discr, bounds=bounds)

    ndim = numberdimensions(tm[1])

    for i in 1:ndim
        for j in 1:ndim

            ax = Axis(fig[i, j])

            if i == j
                # 1D marginal
                lines!(ax, plot_x[i], p[i,i])
            elseif i > j
                # 2D marginal
                heatmap!(ax, plot_x[j], plot_x[i], p[i,j])
            else
                # Upper triangle left empty
                hidedecorations!(ax)
                hidespines!(ax)
            end
        end
    end
    return fig
end

function plot_output_paths(tmi::map_interpolation_1d, param_values::Vector{Float64}; discr::Int=100, FIGSIZE=(800,600), bounds::Union{Nothing,Vector{Tuple{Float64,Float64}}}=nothing, FONT_SIZE::Int=15, axislabels::Function=s->L"f_%$s", cmap::Union{Symbol,Makie.Reverse{Symbol}}=:viridis, data::Union{Nothing,Vector{Float64}}=nothing, k_idx::Int=0)
    
    with_theme(theme_latexfonts()) do
        fig = Figure(size=FIGSIZE)
        tms = [interpolate_map(tmi, p_) for p_ in param_values]

        ndim = numberdimensions(tms[1])
        n_param = length(param_values)
        mid_idx = Int(floor(n_param/2))
        sn_points = SparseSmolyakWeights(1,ndim).points

        clr = (param_values .- param_values[1]) ./ (param_values[end] - param_values[1])

        mapped = cat([TransportMaps.inverse(map_, sn_points) for map_ in tms]..., dims=3)

        p_start, plot_x_start = calculate_marginals(tmi, param_values[1]; discr=discr)
        p_mid, plot_x_mid = calculate_marginals(tmi, param_values[mid_idx]; discr=discr)
        p_end, plot_x_end = calculate_marginals(tmi, param_values[end]; discr=discr)

        println("size mapped: ", size(mapped))
        println("subsize: ", size(mapped[1,1,:]))

        cs = Makie.resample_cmap(cmap, n_param)

        start_color = cs[1]                     # only if clr[1] == 0
        end_color   = cs[end]                   # only if clr[end] == 1
        mid_color   = cs[mid_idx]

        for i=1:ndim-1
            for j=i+1:ndim
                ax = Axis(fig[j-1, i], xlabel=axislabels(i), ylabel=axislabels(j), xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
                for i_ in axes(mapped,1)
                    x_ = mapped[i_,i,:]
                    y_ = mapped[i_,j,:]

                    lines!(ax, x_, y_, linestyle=:solid, alpha = 1.0, linewidth=2, color = clr, colormap=cmap)
                    lines!(ax, x_, y_, linestyle=:dash, alpha = 0.8, linewidth=2, color = :white, colormap=cmap)
                end
                contour!(ax, plot_x_start[i], plot_x_start[j], p_start[j,i], color=start_color)
                contour!(ax, plot_x_end[i], plot_x_end[j], p_end[j,i], color=end_color)
                contour!(ax, plot_x_mid[i], plot_x_mid[j], p_mid[j,i], color=mid_color)
                plot!(ax,mapped[:,i,1],mapped[:,j,1],color=start_color)
                plot!(ax,mapped[:,i,end],mapped[:,j,end],color=end_color)
                plot!(ax,mapped[:,i,mid_idx],mapped[:,j,mid_idx],color=mid_color)
                if !isnothing(data)
                    scatter!(ax, data[i], data[j], color=:red, marker=:star6, markersize=20)
                end
                if i==1 && j==ndim
                    text!(ax, mean(plot_x_start[i]), maximum(plot_x_start[j])+0.1, text = L"\mu_{k_%$(k_idx)} = %$(param_values[1])", align=(:center, :center), fontsize=FONT_SIZE, color=start_color)
                    text!(ax, minimum(plot_x_end[i])-0.025, mean(plot_x_end[j]), text = L"\mu_{k_%$(k_idx)} = %$(param_values[end])", align=(:center, :center), fontsize=FONT_SIZE, color=end_color)
                end
            end
        end
        cbar = Colorbar(fig[1,ndim-1], limits=(param_values[1], param_values[end]), colormap = cmap, label=L"\mu_{k_%$(k_idx)}", halign = :left, labelsize=FONT_SIZE)
        cbar.tellwidth = false
        return fig
    end
end

function align_plot_matrix(xvals, yvals, zvals)
    nx = length(xvals)
    ny = length(yvals)

    if size(zvals, 1) == nx && size(zvals, 2) == ny
        return zvals
    elseif size(zvals, 1) == ny && size(zvals, 2) == nx
        return permutedims(zvals)
    else
        error("Plot matrix has size $(size(zvals)); expected either ($(nx), $(ny)) or ($(ny), $(nx)).")
    end
end

function save_joined_heatmap_with_training_lines(xvals, yvals, zvals_interp, zvals_analytical, zvals_diff, γ_train, outfile, cbar_label; colorrange=nothing)
    fig = Figure(size=(DEF_WIDTH, 1.5DEF_HEIGHT))

    zvals = [zvals_interp, zvals_analytical, zvals_diff]
    labels = [L"\mathrm{Interpolated}", L"\mathrm{Analytical}", L"\mathrm{Absolute\ error}"]

    hm = Vector{Any}(undef, 3)

    for i in 1:3
        ax = Axis(
            fig[i, 1],
            xlabel= i==3 ? L"\gamma" : "",
            ylabel=L"y",
            xlabelsize=FONT_SIZE,
            ylabelsize=FONT_SIZE,
            xticklabelsize=FONT_SIZE,
            yticklabelsize=FONT_SIZE,
        )

        hm_ = if colorrange === nothing || i == 3
            heatmap!(ax, xvals, yvals, zvals[i]; colormap=Reverse(:RdBu_4), interpolate=true, label=labels[i])
        else
            heatmap!(ax, xvals, yvals, zvals[i]; colormap=Reverse(:RdBu_4), interpolate=true, colorrange=colorrange, label=labels[i])
        end
        hm[i] = hm_
        for γ_ in γ_train
            lines!(ax, [γ_, γ_], [first(yvals), last(yvals)]; linestyle=:dash, color=:white, linewidth=2)
        end
        axislegend(ax, position=:rb, labelsize=FONT_SIZE)
    end
    hm_main = hm[1]
    hm_diff = hm[3]

    Colorbar(fig[1:2, 2], hm_main, label=L"\pi_{Y \mid \Gamma}", labelsize=FONT_SIZE, ticklabelsize=FONT_SIZE)
    Colorbar(fig[3, 2], hm_diff, label=L"|\mathrm{Interpolated} - \mathrm{Analytical}|", labelsize=FONT_SIZE, ticklabelsize=FONT_SIZE)
    save(outfile, fig)
end

function save_interpolation_training_plot(outfile, γ_vals, yvals, pdf_vals_orig, plotscale)
    fig = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    ax = Axis(fig[1, 1], ylabel=L"y", xlabelsize=FONT_SIZE, ylabelsize=FONT_SIZE, xticklabelsize=FONT_SIZE, yticklabelsize=FONT_SIZE)
    plot_colors = [:red, :blue, :green, :orange, :purple, :brown]

    for (i, γ_i) in enumerate(γ_vals)
        label_interp = i == 1 ? L"\mathrm{Interpolated}\ p(y|\theta_i)" : nothing
        label_true = i == 1 ? L"\mathrm{Analytical}\ p(y|\theta_i)" : nothing
        clr = plot_colors[mod1(i, length(plot_colors))]

        lines!(ax, γ_i .+ plotscale .* pdf_vals_orig[:, i], yvals; linewidth=2, color=clr, label=label_interp)
        analytical_vals = [example_pdf(y, γ_i) for y in yvals]
        lines!(ax, γ_i .+ plotscale .* analytical_vals, yvals; linewidth=2, linestyle=:dash, color=clr, label=label_true)
        lines!(ax, fill(γ_i, length(yvals)), yvals; linestyle=:dot, color=(clr, 0.5))
    end

    ax.xticks = (γ_vals, [L"\theta_{%$(i)}" for i in 1:length(γ_vals)])
    axislegend(ax, position=:rt, labelsize=FONT_SIZE)
    save(outfile, fig)
end

function save_multiple_errors_plot(outfile, yvals, γ_vals, pdf_vals_verify, pdf_vals_by_nsim, nsim_values, γ_interp_vec)
    err_pltidx = [12, 38, 64, 87]
    # styles = [:dash, :dot, :dashdot, :dash]
    nsim_colors = [:red, :blue, :green, :orange, :purple, :brown]

    verify_plot = align_plot_matrix(γ_vals, yvals, pdf_vals_verify)

    γ_sel = [γ_vals[i] for i in err_pltidx]
    γ_spacing = minimum(diff(sort(γ_sel)))

    max_pdf = maximum(vcat([pdf_vals_verify[:, idx] for idx in err_pltidx]...))
    for nsim in nsim_values
        max_pdf = max(max_pdf, maximum(vcat([pdf_vals_by_nsim[nsim][:, idx] for idx in err_pltidx]...)))
    end
    ridge_scale = 0.8 * γ_spacing / max_pdf

    fig = Figure(size=(Int(1.25 * DEF_WIDTH), DEF_HEIGHT))
    ax_hm = Axis(
        fig[1, 1],
        xlabel=L"y",
        ylabel=L"\gamma",
        xlabelsize=FONT_SIZE,
        ylabelsize=FONT_SIZE,
        xticklabelsize=FONT_SIZE,
        yticklabelsize=FONT_SIZE,
        limits=(minimum(yvals), maximum(yvals), minimum(γ_vals), maximum(γ_vals))
    )
    heatmap!(ax_hm, yvals, γ_vals, verify_plot'; colormap=Reverse(:RdBu_4), interpolate=true)
    for γ_ in γ_interp_vec
        lines!(ax_hm, [first(yvals), last(yvals)], [γ_, γ_]; linestyle=:dash, color=:white, linewidth=2)
    end
    for γ_ in γ_sel
        lines!(ax_hm, [first(yvals), last(yvals)], [γ_, γ_]; linestyle=:dash, color=:red, linewidth=2)
    end

    ax = Axis(
        fig[1, 2],
        xlabel=L"y",
        xlabelsize=FONT_SIZE,
        ylabelsize=FONT_SIZE,
        xticklabelsize=FONT_SIZE,
        yticklabelsize=FONT_SIZE,
        limits=(minimum(yvals), maximum(yvals), minimum(γ_vals), maximum(γ_vals))
    )

    for (i, idx) in enumerate(err_pltidx)
        γi = γ_vals[idx]
        ls = :solid

        lines!(ax, [first(yvals), last(yvals)], [γi, γi]; color=(:black, 0.25), linewidth=1)
        lines!(ax, yvals, γi .+ ridge_scale .* pdf_vals_verify[:, idx]; linewidth=2.5, color=:black, linestyle=ls, label=i == 1 ? L"\mathrm{Analytical}" : nothing)

        for (j, nsim) in enumerate(nsim_values)
            clr = nsim_colors[mod1(j, length(nsim_colors))]
            lines!(
                ax,
                yvals,
                γi .+ ridge_scale .* pdf_vals_by_nsim[nsim][:, idx];
                linewidth=2,
                color=(clr, 0.5),
                linestyle=ls,
                label=i == 1 ? L"N_{MC}=%$(nsim)" : nothing,
            )
        end
    end

    ax.yticks = (γ_sel, [L"%$(round(γ, digits=2))" for γ in γ_sel])
    colsize!(fig.layout, 1, Relative(0.2))
    colsize!(fig.layout, 2, Relative(0.8))
    axislegend(ax, position=:lt, labelsize=FONT_SIZE)
    save(outfile, fig)
end

function posterior_interpolation(tmi::map_interpolation_1d, θ, y)

    map_i = [interpolate_map(tmi, θ_i) for θ_i in θ]

    post = []

    for (i, m) in enumerate(map_i)
        append!(post, pullback(m, [y]))
    end
    return post
end

function save_posterior_interpolation_plot(outfile, θ, y, y_meas, post_approx, post_analytical, pdf_analytical=nothing)
    fig = Figure(size=(DEF_WIDTH, DEF_HEIGHT))
    row = 1

    if !isnothing(pdf_analytical)
        pdf_plot = pdf_analytical
        ax_heatmap = Axis(
            fig[1, 1],
            ylabel=L"y",
            xlabelsize=FONT_SIZE,
            ylabelsize=FONT_SIZE,
            xticklabelsize=FONT_SIZE,
            yticklabelsize=FONT_SIZE,
            limits=(minimum(θ), maximum(θ), minimum(y), maximum(y))
        )
        heatmap!(ax_heatmap, θ, y, pdf_plot; colormap=Reverse(:RdBu_4), interpolate=true)
        lines!(ax_heatmap, [first(θ), last(θ)], [y_meas, y_meas]; color=:red, linestyle=:dash, linewidth=2)
        row = 2
    end

    ax = Axis(
        fig[row, 1],
        xlabel=L"\gamma",
        ylabel=L"\pi_{\Gamma \mid Y}(\gamma | y = %$(y_meas))",
        xlabelsize=FONT_SIZE,
        ylabelsize=FONT_SIZE,
        xticklabelsize=FONT_SIZE,
        yticklabelsize=FONT_SIZE,
        limits=(minimum(θ), maximum(θ), nothing, nothing)
    )
    lines!(ax, θ, post_approx; linewidth=2, color=:red, label=L"\mathrm{Interpolated\ Posterior}")
    lines!(ax, θ, post_analytical; linewidth=2, linestyle=:dash, color=:blue, label=L"\mathrm{Analytical\ Posterior}")
    axislegend(ax, position=:rt, labelsize=FONT_SIZE)
    rowsize!(fig.layout, 1, Relative(0.35))
    rowsize!(fig.layout, 2, Relative(0.65))
    save(outfile, fig)
end

function save_posterior_n_data(outfile, tms::map_interpolation_1d, data_meas::Vector{Float64}, n_theta::Int)

    lkl_vec = zeros(Float64, length(data_meas), n_theta)
    post_vec = zeros(Float64, length(data_meas), n_theta)

    theta_post = nothing

    for (i, data) in enumerate(data_meas)
        lkl_vec[i,:], theta_post = condition_on_y(tms, data; n_theta=n_theta)
        if i==1
            post_vec[i,:] = log.(lkl_vec[i,:]./ (sum(lkl_vec[i,:]) .* (theta_post[2]-theta_post[1])))
        else
            post_vec[i,:] = log.(lkl_vec[i,:] .* exp.(post_vec[i-1,:]) .* 1/(sum(lkl_vec[i,:] .* exp.(post_vec[i-1,:])) .* (theta_post[2]-theta_post[1])))
        end
    end
    
    fig = Figure()
    Axis(fig[1, 1], xlabel = L"n_y", ylabel = L"\theta")
    contourf!(fig[1, 1], 1:length(data_meas), theta_post, exp.(post_vec), colormap=Reverse(:RdBu_4), levels=20)
    lines!(fig[1, 1], 1:length(data_meas), fill(γ_true, length(data_meas)), color=:red, linestyle=:dash, label=L"\mathrm{True}\ \theta")
    axislegend()
    save(outfile, fig)
end