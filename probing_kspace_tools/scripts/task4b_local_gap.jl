# probing_kspace_tools: Task 4b supplement — the true gap the Se potential opens at the nodal lines.
#   (from the Photocurrents folder)  julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task4b_local_gap.jl
# task4b_se_stagger.jl [C] measures E_b − E_a at the ORIGINAL line points; when a line only moves (uniform
# control) that reads as a gap. Here: for 30 random points per family, the minimum of E_b − E_a in a box of
# ±0.01 (fractional) around the point, refined 6 times by a factor 3. Output: stdout + results/task4_counterfactuals/local_gap.txt
using LinearAlgebra, StaticArrays, HDF5, Printf, Random
BLAS.set_num_threads(1)
import Photocurrents as pc
TOOLS = normpath(joinpath(@__DIR__, ".."))
include(joinpath(TOOLS, "src", "hk_eigen.jl"))
m = load_wannier_model(normpath(joinpath(TOOLS, "..", "../PbTaSe2 DFT outputs/w90data")); trs=true)
LP = h5open(joinpath(TOOLS, "results/task2_nodal_line/step3_distance/distances.h5")) do f
    Dict(k => read(f["line_points/$k"]) for k in ("H_rings", "NL3", "A_rings")) end
gap(k, s, a, b) = (E = eigvals(Hermitian(Matrix(hk(m, k)) + Diagonal(s))); E[b] - E[a])
function localmin(k0, s, a, b)
    best = k0; g = gap(k0, s, a, b); h = 0.01
    for it in 1:6
        c = best
        for i in -3:3, j in -3:3, l in -3:3
            k = c + SVector(i, j, l) .* (h / 3)
            gg = gap(k, s, a, b); gg < g && (g = gg; best = k)
        end
        h /= 3
    end
    return g
end
s(δ, kind) = (v = zeros(28); v[17:22] .= δ; v[23:28] .= kind == :stag ? -δ : δ; v)
rng = MersenneTwister(1)
for (set, a, b) in (("H_rings", 16, 17), ("NL3", 15, 16), ("A_rings", 15, 16))
    K = LP[set]; K = size(K, 1) == 3 ? K : permutedims(K)
    idx = randperm(rng, size(K, 2))[1:30]
    for (kind, δ) in ((:none, 0.0), (:stag, 0.02), (:stag, 0.05), (:unif, 0.05))
        g = zeros(30)
        Threads.@threads for i in 1:30
            g[i] = localmin(SVector{3}(K[:, idx[i]]), s(δ, kind), a, b)
        end
        @printf("%-8s (%d,%d) %-5s δ=%2.0f meV: local-min gap min %.3f  median %.3f  max %.3f meV\n", set, a, b, kind, 1e3δ, 1e3minimum(g), 1e3*sort(g)[15], 1e3maximum(g))
    end
end
