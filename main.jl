using CairoMakie

include("lib.jl")

function hardy2_ghz()
    angles = collect(0:0.1:(pi/2))
    data = zeros(R, length(angles))
    Threads.@threads for idx in eachindex(angles)
        println("Calculating θ=$(angles[idx])")
        state = C[cos(angles[idx]), 0, 0, sin(angles[idx])]
        res = highest_hardy_pure(Model(2, 2, 1), state)
        data[idx] = res
    end

    f = Figure()
    ax = Axis(f[1, 1], xlabel="θ", ylabel="I(θ)", title="GHZ state cos(θ)|00>+sin(θ)|11>")
    scatter!(ax, angles, data)
    lines!(ax, angles, data)
    save("2_ghz.png", f)
end

function hardy3_ghz()
    angles = collect(0:0.1:(pi/2))
    data331 = zeros(R, length(angles))
    data321 = zeros(R, length(angles))
    data322 = zeros(R, length(angles))
    Threads.@threads for idx in eachindex(angles)
        println("Calculating θ=$(angles[idx])")
        state = C[cos(angles[idx]), 0, 0, 0, 0, 0, 0, sin(angles[idx])]
        data331[idx] = highest_hardy_pure(Model(3, 3, 1), state)
        data321[idx] = highest_hardy_pure(Model(3, 2, 1), state)
        data322[idx] = highest_hardy_pure(Model(3, 2, 2), state)
    end

    f = Figure()
    ax = Axis(f[1, 1], xlabel="θ", ylabel="I(θ)", title="GHZ state cos(θ)|000>+sin(θ)|111>")
    scatter!(ax, angles, data331, label="α = 3, β = 1")
    scatter!(ax, angles, data321, label="α = 2, β = 1")
    scatter!(ax, angles, data322, label="α = 2, β = 2")

    lines!(ax, angles, data331)
    lines!(ax, angles, data321)
    lines!(ax, angles, data322)
    axislegend(position=:lt)
    save("3_ghz.png", f)
end

function hardy3_bs()
    angles = collect(0:0.02:(pi/2))
    data331 = zeros(R, length(angles))
    data321 = zeros(R, length(angles))
    data322 = zeros(R, length(angles))
    Threads.@threads for idx in eachindex(angles)
        println("Calculating θ=$(angles[idx])")
        state = C[cos(angles[idx]), 0, 0, sin(angles[idx]), 0, 0, 0, 0]
        data331[idx] = highest_hardy_pure(Model(3, 3, 1), state)
        data321[idx] = highest_hardy_pure(Model(3, 2, 1), state)
        data322[idx] = highest_hardy_pure(Model(3, 2, 2), state)
    end

    f = Figure()
    ax = Axis(f[1, 1], xlabel="θ", ylabel="I(θ)", title="BS state cos(θ)|000>+sin(θ)|011>")
    scatter!(ax, angles, data331, label="α = 3, β = 1")
    scatter!(ax, angles, data321, label="α = 2, β = 1")
    scatter!(ax, angles, data322, label="α = 2, β = 2")

    lines!(ax, angles, data331)
    lines!(ax, angles, data321)
    lines!(ax, angles, data322)
    axislegend(position=:lt)
    save("3_bs.png", f)
end