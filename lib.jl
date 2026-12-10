using LinearAlgebra
using BlackBoxOptim

const R = Float64
const C = ComplexF64

struct Model{N, A, B} end
Model(n::Int, a::Int, b::Int) = Model{n, a, b}()

function generate_vectors(theta_m::R, phi_m::R)
    vec = C[cos(theta_m * pi/2), sin(theta_m * pi/2) * exp(2im * phi_m * pi)]
    vec_b = C[sin(theta_m * pi/2) * exp(2im * phi_m * pi), cos(theta_m * pi/2)]
    return vec, vec_b
end

function generate_H(
    model::Model{2, 2, 1},
    parameters::AbstractVector{R}
)
    v1_a, _ = generate_vectors(parameters[1], parameters[2])
    v1_b, v1_bb = generate_vectors(parameters[3], parameters[4])

    v2_a, _ = generate_vectors(parameters[5], parameters[6])
    v2_b, v2_bb = generate_vectors(parameters[7], parameters[8])

    v_a12 = kron(v1_a, v2_a)
    v_b12 = kron(v1_b, v2_b)
    v_bb1 = kron(v1_bb, v2_a)
    v_bb2 = kron(v1_a, v2_bb)

    return (v_a12 * v_a12') - (v_b12 * v_b12') - (v_bb1 * v_bb1') - (v_bb2 * v_bb2')
end

function hardy_value(
    model::Model{2, 2, 1},
    pure_state::AbstractVector{C},
    parameters::AbstractVector{R}
)
    return real(tr(generate_H(model, parameters) * (pure_state * pure_state')))
end

function highest_hardy_model(
    model::Model{2, 2, 1}
)
    res = bboptimize(
        params -> -eigmax(generate_H(model, params)),
        SearchRange = fill((0, 1), 8),
        NumDimensions = 8,
        MaxFuncEvals=500_000,
        Method = :de_rand_1_bin,
        TraceMode = :silent
    )
    # println(best_fitness(res))
    # println(best_candidate(res))
    return -best_fitness(res)
end

function highest_hardy_pure(
    model::Model{2, 2, 1},
    pure_state::AbstractVector{C}
)
    res = bboptimize(
        params -> -hardy_value(model, pure_state, params),
        SearchRange = fill((0, 1), 8),
        NumDimensions = 8,
        MaxFuncEvals=500_000,
        Method = :de_rand_1_bin,
        TraceMode = :silent
    )
    # println(best_fitness(res))
    # println(best_candidate(res))
    return -best_fitness(res)
end