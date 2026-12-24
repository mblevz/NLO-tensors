# Mesh convergence of the k-integrated χ (length gauge, step-4 parameters) on the dense ω grid of
# results/task3_masks/robustness/dense_omega.h5 (100×100×18), so the curves compare point by point.
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/mesh_convergence.jl 150

using LinearAlgebra, HDF5, TOML, Printf
BLAS.set_num_threads(1)
import Photocurrents as pc

TOOLS = normpath(joinpath(@__DIR__, ".."))
NK = parse(Int, ARGS[1])                     # in-plane mesh NK×NK; k_z stays 18 layers, half-shifted as in production
cfg = TOML.parsefile(joinpath(TOOLS, "configs", "task2_perk.toml"))
ncfg = TOML.parsefile(joinpath(TOOLS, "configs", cfg["nodal_config"]))
c2 = cfg["chi2"]
seed = normpath(joinpath(TOOLS, "..", ncfg["model"]["seedname"]))
dense = joinpath(TOOLS, "results", "task3_masks", "robustness", "dense_omega.h5")
ω = h5read(dense, "omega_eV")
ref = h5read(dense, "baseline/terms")        # [iω, term, ic]
C = h5readattr(dense, "/")["prefactor_pm_per_V"]

Hd2, _, _ = pc.get_dft_hamiltonian_function_d2(seed; trs=ncfg["model"]["trs"])
kpts = pc.kmesh_frac(NK, NK, 18; shift=(0.0, 0.0, 0.5))
comps = [Tuple(c) for c in c2["comps"]]
t = @elapsed acc = pc.integrate_chi2_terms(Hd2, ω, kpts; comps, accumulators=(pc.TermSum(),), progress=true,
    Efermi=ncfg["model"]["Efermi"], eps=c2["eps"], η=c2["eta"], eps_ω=c2["eps_omega"], eps_res=c2["eps_res"],
    scissor=c2["scissor"], scissor_bands=c2["scissor_bands"])
T = acc[1].sum

out = joinpath(TOOLS, "results", "mesh_convergence")
mkpath(out)
h5open(joinpath(out, "chi_$(NK)x$(NK)x18.h5"), "w") do f
    f["omega_eV"] = ω
    f["terms"] = T
    attributes(f)["prefactor_pm_per_V"] = C
    attributes(f)["conventions"] = "terms [iω, term, ic] (Julia order), ic = yyy, yxx; × prefactor → pm/V"
end
open(joinpath(out, "chi_$(NK)x$(NK)x18.txt"), "w") do io
    println(io, @sprintf("# %d×%d×18 vs 100×100×18, %d k, %.0f s", NK, NK, length(kpts), t))
    println(io, "# ω (eV)  |χyyy| 100   |χyyy| $NK   rel. change   D3h resid. $NK")
    for i in sortperm(ω)
        a, b = C * abs(sum(ref[i, :, 1])), C * abs(sum(T[i, :, 1]))
        println(io, @sprintf("%.4f  %9.1f  %9.1f  %+7.3f  %6.3f", ω[i], a, b, (b - a) / a,
                             abs(sum(T[i, :, 1]) + sum(T[i, :, 2])) / abs(sum(T[i, :, 1]))))
    end
end
println("done, $(round(t)) s")
