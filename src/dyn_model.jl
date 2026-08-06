using LinearAlgebra

function assemble_mass(m::Vector{Float64})

    n = length(m)
    M = zeros(n, n)
    for i in 1:n
        M[i,i] = m[i]
    end
    return M

end

function assemble_stiffness(k)
    n = length(k)
    K = zeros(n,n)

    # Wall spring
    K[1,1] += k[1]

    # springs between masses
    for j in 2:n
        i = j - 1
        K[i,i]     += k[j]
        K[j,j]     += k[j]
        K[i,j]     -= k[j]
        K[j,i]     -= k[j]
    end

    return K
end

function calculate_frequencies(k::Vector{Float64}, m::Vector{Float64})

    K = assemble_stiffness(k)
    M = assemble_mass(m)

    evals, evecs = eigen(K, M)
    freqs = sqrt.(evals) ./ (2 * π)

    return freqs

end