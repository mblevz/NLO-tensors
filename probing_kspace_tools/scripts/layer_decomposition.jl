# χ_yyy split by the layer character of the transition: each band-pair contribution z_ij(k) (attribution of
# chi2_kpoint_terms!, as in Fig. 4a) is shared among the classes A → B (A: layer of the lower band, B: of the upper band)
# with weights w_lower^A w_upper^B, w = |eigenvector|² summed over the orbitals of the TaSe₂ layer (Ta, Se) or the Pb layer.
# Each band's two weights sum to 1, so the four classes add up to χ exactly.
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/layer_decomposition.jl
# Output: results/task2_nodal_line/step5_attribution/layer_decomposition.{h5,txt}

using LinearAlgebra, HDF5, TOML, Printf
BLAS.set_num_threads(1)
import Photocurrents as pc
TOOLS = normpath(joinpath(@__DIR__, ".."))
include(joinpath(TOOLS, "src", "mirror.jl"))
include(joinpath(TOOLS, "src", "nodal_families.jl"))

LAYERS = ["TaSe2", "Pb"]                     # class index 1, 2

cfg = TOML.parsefile(joinpath(TOOLS, "configs", "task2_perk.toml"))
ncfg = TOML.parsefile(joinpath(TOOLS, "configs", cfg["nodal_config"]))
c2 = cfg["chi2"]
seed = normpath(joinpath(TOOLS, "..", ncfg["model"]["seedname"]))
tab = orbital_table([(p[1], p[2], p[3]) for p in ncfg["mirror"]["projections"]]; spin_interleaved=ncfg["mirror"]["spin_interleaved"])
onPb = [startswith(orbital_group(t), "Pb") for t in tab]          # Wannier function → Pb layer, else TaSe₂ layer

"""Σ_k w(k) z_ij(k) w_lower^A w_upper^B in `sum[i, j, iω, ic, A, B]`."""
mutable struct LayerPairSum <: pc.Chi2Accumulator
    sum::Array{ComplexF64,6}
end
pc._acc_needs(::LayerPairSum) = :pair
pc._acc_prepare!(a::LayerPairSum, ws, nk) = (a.sum = zeros(ComplexF64, size(ws.pair)..., 2, 2); a)
pc._acc_local(a::LayerPairSum, ws) = LayerPairSum(zero(a.sum))
pc._acc_merge!(a::LayerPairSum, b::LayerPairSum) = (a.sum .+= b.sum; nothing)
function pc._acc_add!(a::LayerPairSum, ik, k, w, ws)
    _, V = eigen(ws.get_hamiltonian(k)[1])                       # the kernel's own call, so the same eigenvectors
    wPb = vec(sum(abs2, V[onPb, :]; dims=1))
    L = hcat(1 .- wPb, wPb)                                      # [band, layer]
    @inbounds for ic in axes(ws.pair, 4), iω in axes(ws.pair, 3), j in axes(ws.pair, 2), i in axes(ws.pair, 1)
        z = w * ws.pair[i, j, iω, ic]
        lo, up = ws.E[i] <= ws.E[j] ? (i, j) : (j, i)
        for A in 1:2, B in 1:2
            a.sum[i, j, iω, ic, A, B] += z * L[lo, A] * L[up, B]
        end
    end
    return nothing
end

ω = Float64.(c2["omega"])
Hd2, _, _ = pc.get_dft_hamiltonian_function_d2(seed; trs=ncfg["model"]["trs"])
kpts = pc.kmesh_frac(100, 100, 18; shift=(0.0, 0.0, 0.5))           # production mesh
comps = [Tuple(c) for c in c2["comps"]]
t = @elapsed acc = pc.integrate_chi2_terms(Hd2, ω, kpts; comps, accumulators=(LayerPairSum(zeros(ComplexF64, 0, 0, 0, 0, 0, 0)), pc.TermSum()),
    Efermi=ncfg["model"]["Efermi"], eps=c2["eps"], η=c2["eta"], eps_ω=c2["eps_omega"], eps_res=c2["eps_res"],
    scissor=c2["scissor"], scissor_bands=c2["scissor_bands"])
S, T = acc[1].sum, acc[2].sum
C = 181.603                                                      # e/(ε₀ V_cell), pm/V (attribute prefactor_pm_per_V of the step-4 files)

out = joinpath(TOOLS, "results", "task2_nodal_line", "step5_attribution")
h5open(joinpath(out, "layer_decomposition.h5"), "w") do f
    f["omega_eV"] = ω
    f["layer_pair"] = S
    f["terms"] = T
    attributes(f)["prefactor_pm_per_V"] = C
    attributes(f)["layers"] = LAYERS
    attributes(f)["conventions"] = "layer_pair [i, j, iω, ic, A, B] (Julia order): band pair (i, j) as in chi2_kpoint_terms!, " *
        "A = layer of the lower band, B = of the upper band; ic = yyy, yxx; terms [iω, term, ic]; × prefactor → pm/V"
end
# summary: components along χ_yyy (Re(z χ*)/|χ|, as in Fig. 4a), pm/V
open(joinpath(out, "layer_decomposition.txt"), "w") do io
    println(io, @sprintf("# 100×100×18, %.0f s; check: max |Σ classes − χ| / |χ| = %.1e", t,
        maximum(abs(sum(S[:, :, iω, 1, :, :]) - sum(T[iω, :, 1])) / abs(sum(T[iω, :, 1])) for iω in eachindex(ω))))
    println(io, "# ω (eV)   |χyyy|   TaSe2→TaSe2   TaSe2→Pb   Pb→TaSe2   Pb→Pb   (pm/V along χyyy)")
    for iω in sortperm(ω)
        χ = sum(T[iω, :, 1])
        along(z) = C * real(z * conj(χ)) / abs(χ)
        println(io, @sprintf("%.3f  %8.1f", ω[iω], C * abs(χ)),
                join([@sprintf("  %10.1f", along(sum(S[:, :, iω, 1, A, B]))) for A in 1:2 for B in 1:2]))
    end
end
println(read(joinpath(out, "layer_decomposition.txt"), String))
