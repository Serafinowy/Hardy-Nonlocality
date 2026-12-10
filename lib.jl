using LinearAlgebra
using BlackBoxOptim

const R = Float64
const C = ComplexF64

struct Model{N,A,B} end
Model(n::Int, a::Int, b::Int) = Model{n,a,b}()

function generate_vectors(theta_m::R, phi_m::R)
    vec = C[cos(theta_m * pi/2), sin(theta_m*pi/2)*exp(im*phi_m*2pi)]
    vec_b = C[sin(theta_m * pi/2), cos(theta_m*pi/2)*exp(im*(phi_m*2pi+pi))]
    return vec, vec_b
end

function generate_H(
    model::Model{2,2,1},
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

function generate_H(
    model::Model{3,2,1},
    parameters::AbstractVector{R}
)
    v1_a, _ = generate_vectors(parameters[1], parameters[2])
    v1_b, v1_bb = generate_vectors(parameters[3], parameters[4])

    v2_a, _ = generate_vectors(parameters[5], parameters[6])
    v2_b, v2_bb = generate_vectors(parameters[7], parameters[8])

    v3_a, _ = generate_vectors(parameters[9], parameters[10])
    v3_b, v3_bb = generate_vectors(parameters[11], parameters[12])

    v_a12 = kron(v1_a, v2_a, v3_a)

    v_b12 = kron(v1_b, v2_b, v3_a)
    v_b23 = kron(v1_a, v2_b, v3_b)
    v_b13 = kron(v1_b, v2_a, v3_b)

    v_bb1 = kron(v1_bb, v2_a, v3_a)
    v_bb2 = kron(v1_a, v2_bb, v3_a)
    v_bb3 = kron(v1_a, v2_a, v3_bb)

    return 2*(v_a12 * v_a12') - (v_b12 * v_b12') - (v_b23 * v_b23') - (v_b13 * v_b13') - (v_bb1 * v_bb1') - (v_bb2 * v_bb2') - (v_bb3 * v_bb3')
end

function generate_H(
    model::Model{3,2,2},
    parameters::AbstractVector{R}
)
    v1_a, _ = generate_vectors(parameters[1], parameters[2])
    v1_b, v1_bb = generate_vectors(parameters[3], parameters[4])

    v2_a, _ = generate_vectors(parameters[5], parameters[6])
    v2_b, v2_bb = generate_vectors(parameters[7], parameters[8])

    v3_a, _ = generate_vectors(parameters[9], parameters[10])
    v3_b, v3_bb = generate_vectors(parameters[11], parameters[12])

    v_a12 = kron(v1_a, v2_a, v3_a)

    v_b12 = kron(v1_b, v2_b, v3_a)
    v_b23 = kron(v1_a, v2_b, v3_b)
    v_b13 = kron(v1_b, v2_a, v3_b)

    v_bb12 = kron(v1_bb, v2_bb, v3_a)
    v_bb23 = kron(v1_a, v2_bb, v3_bb)
    v_bb13 = kron(v1_bb, v2_a, v3_bb)

    return (v_a12 * v_a12') - (v_b12 * v_b12') - (v_b23 * v_b23') - (v_b13 * v_b13') - (v_bb12 * v_bb12') - (v_bb23 * v_bb23') - (v_bb13 * v_bb13')
end

function generate_H(
    model::Model{3,3,1},
    parameters::AbstractVector{R}
)
    v1_a, _ = generate_vectors(parameters[1], parameters[2])
    v1_b, v1_bb = generate_vectors(parameters[3], parameters[4])

    v2_a, _ = generate_vectors(parameters[5], parameters[6])
    v2_b, v2_bb = generate_vectors(parameters[7], parameters[8])

    v3_a, _ = generate_vectors(parameters[9], parameters[10])
    v3_b, v3_bb = generate_vectors(parameters[11], parameters[12])

    v_a12 = kron(v1_a, v2_a, v3_a)

    v_b123 = kron(v1_b, v2_b, v3_b)

    v_bb1 = kron(v1_bb, v2_a, v3_a)
    v_bb2 = kron(v1_a, v2_bb, v3_a)
    v_bb3 = kron(v1_a, v2_a, v3_bb)

    return (v_a12 * v_a12') - (v_b123 * v_b123') - (v_bb1 * v_bb1') - (v_bb2 * v_bb2') - (v_bb3 * v_bb3')
end

function hardy_value(
    model::Model{N,A,B},
    pure_state::AbstractVector{C},
    parameters::AbstractVector{R}
) where {N,A,B}
    return real(tr(generate_H(model, parameters) * (pure_state * pure_state')))
end

function highest_hardy_model(
    model::Model{N,A,B}
) where {N,A,B}
    res = bboptimize(
        params -> -eigmax(generate_H(model, params)),
        SearchRange=fill((0, 1), 4 * N),
        NumDimensions=4 * N,
        MaxFuncEvals=500_000,
        Method=:de_rand_1_bin,
        TraceMode=:silent
    )
    # println(best_fitness(res))
    # println(best_candidate(res))
    return -best_fitness(res)
end

function highest_hardy_pure(
    model::Model{N,A,B},
    pure_state::AbstractVector{C}
) where {N,A,B}
    res = bboptimize(
        params -> -hardy_value(model, pure_state, params),
        SearchRange=fill((0, 1), 4 * N),
        NumDimensions=4 * N,
        MaxFuncEvals=500_000,
        Method=:de_rand_1_bin,
        TraceMode=:silent
    )
    # println(best_fitness(res))
    # println(best_candidate(res))
    return -best_fitness(res)
end