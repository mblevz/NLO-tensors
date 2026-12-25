# PbTaSe2: velocity-gauge χ(2) (Parker et al. Eq. 43: includes the Fermi-surface terms) vs the stored length-gauge
# results (Sipe–Shkrebtii kernel, used in the main figure) at the 10 measured photon energies, or at low ω.
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/velocity_gauge/compare_PbTaSe2.jl 50       (50×50×18, ~5 min)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/velocity_gauge/compare_PbTaSe2.jl 100      (100×100×18, ~20 min)
#   … compare_PbTaSe2.jl 50 low   /   … 100 low                                                                (0.1–0.5 eV)
# (from the Photocurrents folder). The length-gauge numbers are read from the step-4 files, whose settings are asserted
# to match the ones below. Output: results/velocity_gauge/compare_<mesh>[_low].txt and velocity_<mesh>[_low].h5.

using LinearAlgebra, StaticArrays, Printf, HDF5
BLAS.set_num_threads(1)
import Photocurrents as pc
include(joinpath(@__DIR__, "velocity_gauge.jl"))

TOOLS = normpath(joinpath(@__DIR__, ".."))
SEED = normpath(joinpath(TOOLS, "../../PbTaSe2 DFT outputs/w90data"))
EF = 5.0615183631                        # eV, as in configs/task2_nodal_line.toml
GAMMA = 0.03                             # eV, ω → ω + iγ (eps of the length-gauge runs)
COMPS = [(2, 2, 2), (2, 1, 1)]           # χ_yyy, χ_yxx (D3h: χ_yyy = −χ_yxx)
nk = parse(Int, ARGS[1])                 # 50 or 100: in-plane mesh; 18 layers in k_z, shift (0, 0, 0.5), as in step 4
low = get(ARGS, 2, "") == "low"          # low ω: the runs of configs/task2_perk_lowomega.toml
OMEGAS = low ? [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5] :                                    # eV
               [1.550, 1.503, 1.459, 1.417, 1.378, 1.340, 1.305, 1.204, 1.127, 1.078]   # eV, the measured photon energies
D4 = joinpath(TOOLS, "results/task2_nodal_line", low ? "step4_perk_lowomega" : "step4_perk")
LENGTH_FILES = nk == 100 ? ["η = 0.10" => "perk_100x100x18.h5"] :
               ["η = 0.10" => "perk_50x50x18_ref.h5", "η = 0.05" => "perk_50x50x18_eta0.05.h5",
                (low ? ["η = 0.15" => "perk_50x50x18_eta0.15.h5"] : [])...]
TAG = "$(nk)x$(nk)x18" * (low ? "_low" : "")
OUT = mkpath(joinpath(TOOLS, "results/velocity_gauge"))

# stored length-gauge χ at the same ω, k-mesh, E_F, broadening
len = Dict{String,Matrix{ComplexF64}}()
for (lab, file) in LENGTH_FILES
    h5open(joinpath(D4, file)) do f
        a = attrs(f)
        @assert a["Efermi_eV"] == EF && a["eps_eV"] == GAMMA && a["mesh"] == [nk, nk, 18] && a["mesh_shift"] == [0, 0, 0.5] && a["trs"] == 1
        @assert read(f, "comp_tags") == ["yyy", "yxx"]
        iω = [findfirst(≈(w), read(f, "omega_eV")) for w in OMEGAS]
        len[lab] = read(f, "total/chi")[iω, :]               # [iω, yyy/yxx], kernel units
    end
end

m = load_model(SEED; trs=true)            # TRS-symmetrised H(R), as in all the length-gauge runs
kpts = pc.kmesh_frac(nk, nk, 18; shift=(0.0, 0.0, 0.5))
t = @elapsed vel = shg_chi(m, kpts, OMEGAS .+ im * GAMMA, COMPS, EF)
h5open(joinpath(OUT, "velocity_$TAG.h5"), "w") do f
    f["omega_eV"] = OMEGAS; f["chi"] = vel; f["comp_tags"] = ["yyy", "yxx"]    # chi [iω, comp], kernel units
    attrs(f)["Efermi_eV"] = EF; attrs(f)["gamma_eV"] = GAMMA; attrs(f)["mesh"] = [nk, nk, 18]
end

C = 181.60343648833154                    # pm/V per kernel unit for PbTaSe2 (step-4 prefactor)
d3h(χ) = abs.(χ[:, 1] .+ χ[:, 2]) ./ abs.(χ[:, 1])
io = IOBuffer()
say(s) = (println(s); println(io, s))
say("PbTaSe2, $(nk)×$(nk)×18, E_F = $EF eV, γ = $GAMMA eV; velocity gauge $(round(t; digits=0)) s on $(Threads.nthreads()) threads")
say("|χ_yyy| in pm/V. Δ = |χ_vel − χ_len| / |χ_len| (complex difference). D3h = |χ_yyy + χ_yxx| / |χ_yyy| (0 if exact).")
labs = first.(LENGTH_FILES)
say("  ħω (eV)   velocity" * join([@sprintf("   length %s", l) for l in labs]) * join([@sprintf("   Δ vs %s", l) for l in labs]) *
    "   D3h vel" * join([@sprintf("   D3h len %s", l) for l in labs]))
for i in eachindex(OMEGAS)
    say(@sprintf("  %6.3f  %9.1f", OMEGAS[i], C * abs(vel[i, 1])) * join([@sprintf("   %14.1f", C * abs(len[l][i, 1])) for l in labs]) *
        join([@sprintf("   %11.3f", abs(vel[i, 1] - len[l][i, 1]) / abs(len[l][i, 1])) for l in labs]) *
        @sprintf("   %7.3f", d3h(vel)[i]) * join([@sprintf("   %13.3f", d3h(len[l])[i]) for l in labs]))
end
write(joinpath(OUT, "compare_$TAG.txt"), String(take!(io)))
