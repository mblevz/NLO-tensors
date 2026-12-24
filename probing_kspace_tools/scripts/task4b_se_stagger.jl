# probing_kspace_tools: Task 4b — break σ_h with a staggered on-site potential on the two Se layers.
#
#   (from the Photocurrents folder; needs step 3's distances.h5 and step 4's perk_50x50x18_ref.h5)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task4b_se_stagger.jl [config.toml]
#
# H(k) → H(k) + diag(s), with s = +δ on Se atom 1 and −δ (staggered; breaks σ_h) or +δ (uniform; keeps σ_h,
# control) on Se atom 2 (Wannier ranges in configs/task4b_se_stagger.toml). The diagonal Wannier-centre phase is 1,
# so ∂H and ∂²H are unchanged. Everything else as the step-4 sensitivity "ref" run (50×50×18, same χ parameters).
# Checks, written before any production run:
#   [A] δ = 0 through the wrapper reproduces perk_50x50x18_ref.h5 (total/terms) to < 1e-10
#   [B] σ_h residual max_k ‖U H'(k) U† − H'(σk)‖ (U from src/mirror.jl): grows ∝ δ for staggered, stays at the
#       model's own level for uniform
#   [C] gaps E_{n+1} − E_n at the nodal-line points of step 3 (crossing pair of each family): min / median
# Output: probing_kspace_tools/<output.dir>/se_stagger.h5, summary_se_stagger.txt

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
using Printf
using Dates
using TOML
using HDF5
using Random
import Photocurrents as pc

const TOOLS = normpath(joinpath(@__DIR__, ".."))
const PCROOT = normpath(joinpath(TOOLS, ".."))
include(joinpath(TOOLS, "src", "hk_eigen.jl"))
include(joinpath(TOOLS, "src", "mirror.jl"))

cfgfile = length(ARGS) >= 1 ? ARGS[1] : joinpath(TOOLS, "configs", "task4b_se_stagger.toml")
cfg = TOML.parsefile(cfgfile)
pcfgfile = normpath(joinpath(dirname(cfgfile), cfg["perk_config"])); pcfg = TOML.parsefile(pcfgfile)
ncfgfile = normpath(joinpath(dirname(pcfgfile), pcfg["nodal_config"])); ncfg = TOML.parsefile(ncfgfile)
seed = normpath(joinpath(PCROOT, ncfg["model"]["seedname"]))
trs = ncfg["model"]["trs"]; EF = ncfg["model"]["Efermi"]
c2 = pcfg["chi2"]
outdir = joinpath(TOOLS, cfg["output"]["dir"]); mkpath(outdir)
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end
report = IOBuffer()
say(args...) = (println(args...); println(report, args...); flush(stdout))
say("# Task 4b: staggered Se on-site potential — $(now()), git $gitcommit, threads $(Threads.nthreads())")
say("# config: $cfgfile")

Hd2, nw, Vcell = pc.get_dft_hamiltonian_function_d2(seed; trs)
m = load_wannier_model(seed; trs)
const QE = 1.602176634e-19; const EPS0 = 8.8541878128e-12
Cpm = 1e12 * QE / EPS0 / Vcell
comps = [Tuple(Int.(c)) for c in c2["comps"]]
tagof(c) = join(("x", "y", "z")[collect(c)])
P = (; Efermi=EF, eps=c2["eps"], η=c2["eta"], eps_ω=c2["eps_omega"], eps_res=c2["eps_res"],
       scissor=c2["scissor"], scissor_bands=c2["scissor_bands"])
ωvec = Float64.(c2["omega"])

# orbital table: check the Se ranges against the Wannier table and the centres
tab = orbital_table(ncfg["mirror"]["projections"]; spin_interleaved=ncfg["mirror"]["spin_interleaved"])
r1 = cfg["se1"][1]:cfg["se1"][2]; r2 = cfg["se2"][1]:cfg["se2"][2]
all(t.species == "Se" && t.atom == 1 for t in tab[r1]) || error("se1 range is not Se atom 1")
all(t.species == "Se" && t.atom == 2 for t in tab[r2]) || error("se2 range is not Se atom 2")
z1, z2 = m.wc[3, first(r1)], m.wc[3, first(r2)]
say(@sprintf("# Se atom 1: Wannier %d–%d, z = %+.3f Å; Se atom 2: Wannier %d–%d, z = %+.3f Å", first(r1), last(r1), z1, first(r2), last(r2), z2))
abs(z1 + z2) < 1e-3 || error("Se centres are not σ_h partners")
function shifts(δ, kind)
    s = zeros(nw); s[r1] .= δ; s[r2] .= kind == "staggered" ? -δ : δ
    return s
end
"Hamiltonian function with the on-site shifts s added (thread safe, like Hd2)."
function shifted(s)
    D = Diagonal(s)
    return k -> (o = Hd2(k); (Hermitian(Matrix(o[1]) + D), o[2], o[3], o[4], o[5]))
end

# baseline
mesh = Tuple(cfg["mesh"]); shift = Tuple(Float64.(ncfg["mesh"]["shift"]))
kpts = pc.kmesh_frac(mesh...; shift); NK = length(kpts)
bfile = joinpath(TOOLS, pcfg["output"]["dir"], "perk_$(join(mesh, "x"))_ref.h5")
TB = h5open(bfile, "r") do f
    maximum(abs.(read(f["omega_eV"]) .- ωvec)) < 1e-12 || error("ω differ")
    read(f["total/terms"])
end
χB = dropdims(sum(TB; dims=2); dims=2)
integ(H) = pc.integrate_chi2_terms(H, ωvec, kpts; comps, accumulators=(pc.TermSum(),), progress=false, P...)[1].sum
say("# baseline: $bfile ($(join(mesh, "×")), $NK k)")

# [A]
t = @elapsed T0 = integ(shifted(zeros(nw)))
eA = maximum(abs.(T0 .- TB)) / maximum(abs.(TB))
say(@sprintf("\n[A] δ = 0 through the wrapper vs perk_50x50x18_ref: rel. err %.2e  %s  (%.0f s)", eA, eA < 1e-10 ? "PASS" : "FAIL", t))
eA < 1e-10 || error("check A failed")

# [B]
U, _, _ = mirror_matrix(m, tab; center_tol=ncfg["mirror"]["center_tol"])
rng = MersenneTwister(5)
krand = [SVector(rand(rng), rand(rng), rand(rng)) for _ in 1:50]
resid(s) = maximum(opnorm(U * (Matrix(hk(m, k)) + Diagonal(s)) * U' - (Matrix(hk(m, (k[1], k[2], -k[3]))) + Diagonal(s))) for k in krand)
say("\n[B] σ_h residual max_k ‖U H'(k) U† − H'(σk)‖₂ (eV), 50 random k:")
say(@sprintf("    δ = 0: %.2e", resid(zeros(nw))))

# [C] line points
d3file = joinpath(TOOLS, ncfg["output"]["dir"], "step3_distance", "distances.h5")
LPts = h5open(d3file, "r") do f
    Dict(k => read(f["line_points/$k"]) for k in keys(f["line_points"]))
end
function linegaps(s, set, a, b)
    K = LPts[set]; K = size(K, 1) == 3 ? K : permutedims(K)
    g = zeros(size(K, 2))
    Threads.@threads for i in axes(K, 2)
        E = eigvals(Hermitian(Matrix(hk(m, SVector{3}(K[:, i]))) + Diagonal(s)))
        g[i] = E[b] - E[a]
    end
    return g
end
gc = cfg["gap_check"]
say("\n[C] gap E_b − E_a at the nodal-line points (meV): min / median")
for (set, a, b) in gc
    g = linegaps(zeros(nw), set, a, b)
    say(@sprintf("    δ = 0          %-8s (%d,%d): %7.2f / %7.2f", set, a, b, 1e3minimum(g), 1e3 * sort(g)[end÷2]))
end

h5open(joinpath(outdir, "se_stagger.h5"), "w") do f
    a = attributes(f)
    a["description"] = "Task 4b: χ(2) with an on-site potential on the Se layers (staggered: breaks σ_h; uniform: control)"
    a["config_toml"] = read(cfgfile, String); a["perk_config_toml"] = read(pcfgfile, String)
    a["git_commit"] = gitcommit; a["date"] = string(now()); a["model"] = seed; a["baseline_file"] = bfile
    a["mesh"] = collect(mesh); a["mesh_shift"] = collect(shift); a["n_k"] = NK
    a["Efermi_eV"] = EF; a["eps_eV"] = P.eps; a["eta_eV"] = P.η; a["eps_omega_eV"] = P.eps_ω; a["eps_res_eV"] = P.eps_res
    a["prefactor_pm_per_V"] = Cpm; a["term_names"] = String.(collect(pc.CHI2_TERM_NAMES))
    a["se1_wannier"] = collect(r1); a["se2_wannier"] = collect(r2)
    a["conventions"] = "terms [iω, term, ic] Julia order (h5py reversed); kernel units (× prefactor_pm_per_V → pm/V)"
    f["omega_eV"] = ωvec; f["comp_tags"] = tagof.(comps); f["baseline/terms"] = TB
end

for kind in ("staggered", "uniform"), δm in cfg["delta_meV"]
    s = shifts(δm / 1000, kind)
    rB = resid(s)
    gl = [(set, a, b, linegaps(s, set, a, b)) for (set, a, b) in gc]
    t = @elapsed T = integ(shifted(s))
    χ = dropdims(sum(T; dims=2); dims=2)
    say(@sprintf("\n== %s, δ = %.0f meV (%.0f s); σ_h residual %.2e eV ==", kind, δm, t, rB))
    for (set, a, b, g) in gl
        say(@sprintf("    gap %-8s (%d,%d): min %7.2f, median %7.2f meV", set, a, b, 1e3minimum(g), 1e3 * sort(g)[end÷2]))
    end
    iy = findfirst(==((2, 2, 2)), comps); ix = findfirst(==((2, 1, 1)), comps)
    say("      ω (eV)  |χ_yyy| base → new (pm/V)   Δχ_yyy/|χ_yyy,base|   D3h residual |χ_yyy+χ_yxx|/|χ_yyy| base → new")
    for iω in eachindex(ωvec)
        d = (χ[iω, iy] - χB[iω, iy]) / abs(χB[iω, iy])
        say(@sprintf("      %6.3f  %8.1f → %8.1f   %+.4f%+.4fi   %.3f → %.3f", ωvec[iω], Cpm * abs(χB[iω, iy]), Cpm * abs(χ[iω, iy]),
                     real(d), imag(d), abs(χB[iω, iy] + χB[iω, ix]) / abs(χB[iω, iy]), abs(χ[iω, iy] + χ[iω, ix]) / abs(χ[iω, iy])))
    end
    h5open(joinpath(outdir, "se_stagger.h5"), "r+") do f
        g = create_group(f, "$kind/delta_$(δm)meV")
        g["terms"] = T; g["chi"] = χ; g["onsite_shift_eV"] = s
        for (set, a, b, gg) in gl
            g["line_gap_eV/$set"] = gg
        end
        attributes(g)["sigma_h_residual_eV"] = rB; attributes(g)["delta_meV"] = δm; attributes(g)["kind"] = kind
        attributes(g)["runtime_s"] = t
    end
end
write(joinpath(outdir, "summary_se_stagger.txt"), String(take!(copy(report))))
