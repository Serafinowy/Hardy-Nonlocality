using CairoMakie

include("lib.jl")

angles = collect(0:0.1:pi/2)
data = zeros(R, length(angles))

Threads.@threads for idx in eachindex(angles)
    state = C[cos(angles[idx]), 0, 0, sin(angles[idx])]
    res = highest_hardy_pure(Model(2,2,1), state)
    data[idx] = res
end

print(data)
f = Figure()
ax = Axis(f[1,1])
scatter!(ax, angles, data)
f