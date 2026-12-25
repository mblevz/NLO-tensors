# probing_kspace_tools: robustness of the Task 3 (band masks) and Task 4a (gap opening) results.
#
#   (from the Photocurrents folder; needs distances.h5 (step 3), perk_*.h5 (step 4), masks.h5 (Task 3))
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task3_robustness.jl [mode] [config.toml]
#   mode: sens | fine | dense | all (= sens, fine, dense)
#
# sens   near-line masks on 50×50×18 for each sensitivity run (η = 0.05 eV, E_F + 0.05 eV, and the reference)
# fine   near-line masks and Task 4a gaps on a 3× finer mesh, computed only on the k-points they change
#        (Δχ = Σ_S w [χ_k(changed) − χ_k(base)], w = 1/N_fine); first, the same code on the production mesh
#        must reproduce masks.h5 (check_coarse)
# dense  baseline + whole-BZ + near-line masks on the production mesh at ~54 photon energies
# Masks and gap rules are the ones of task34_counterfactuals.jl (src/counterfactuals.jl holds the same definitions).
# Output: probing_kspace_tools/<output.dir>/{sens,fine_mesh,dense_omega}.h5 and summary_<mode>.txt

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
using Printf
using Dates
using TOML
using HDF5
using NearestNeighbors
import Photocurrents as pc

const TOOLS = normpath(joinpath(@__DIR__, ".."))
const PCROOT = normpath(joinpath(TOOLS, ".."))
include(joinpath(TOOLS, "src", "nodal_distance.jl"))
include(joinpath(TOOLS, "src", "counterfactuals.jl"))

mode = length(ARGS) >= 1 ? ARGS[1] : "all"
mode in ("sens", "fine", "dense", "all") || error("unknown mode $mode")
cfgfile = length(ARGS) >= 2 ? ARGS[2] : joinpath(TOOLS, "configs", "task3_robustness.toml")
cfg = TOML.parsefile(cfgfile)
pcfgfile = normpath(joinpath(dirname(cfgfile), cfg["perk_config"])); pcfg = TOML.parsefile(pcfgfile)
mcfgfile = normpath(joinpath(dirname(cfgfile), cfg["masks_config"])); mcfg = TOML.parsefile(mcfgfile)
ncfgfile = normpath(joinpath(dirname(pcfgfile), pcfg["nodal_config"])); ncfg = TOML.parsefile(ncfgfile)
seed = normpath(joinpath(PCROOT, ncfg["model"]["seedname"]))
trs = ncfg["model"]["trs"]; EF0 = ncfg["model"]["Efermi"]
c2 = pcfg["chi2"]
outdir = joinpath(TOOLS, cfg["output"]["dir"]); mkpath(outdir)
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end
report = IOBuffer()
say(args...) = (println(args...); println(report, args...); flush(stdout))
say("# Task 3 robustness ($mode) — $(now()), git $gitcommit, threads $(Threads.nthreads())")

Hd2, nw, Vcell = pc.get_dft_hamiltonian_function_d2(seed; trs)
const QE = 1.602176634e-19; const EPS0 = 8.8541878128e-12
Cpm = 1e12 * QE / EPS0 / Vcell
comps = [Tuple(Int.(c)) for c in c2["comps"]]
tagof(c) = join(("x", "y", "z")[collect(c)])
iy = findfirst(==((2, 2, 2)), comps)
prm(; η=c2["eta"], Efermi=EF0) = (; Efermi, eps=c2["eps"], η, eps_ω=c2["eps_omega"], eps_res=c2["eps_res"],
                                  scissor=c2["scissor"], scissor_bands=c2["scissor_bands"])
ω12 = Float64.(c2["omega"])
MASKS = Dict(M["name"] => M for M in mcfg["masks"])

d3file = joinpath(TOOLS, ncfg["output"]["dir"], "step3_distance", "distances.h5")
D3 = h5open(d3file, "r") do f
    (b1=read(attributes(f)["b1_invA"]), B=read(attributes(f)["blatt_invA"]),
     pts=Dict(k => read(f["line_points/$k"]) for k in keys(f["line_points"])),
     k=read(f["mesh/k_frac"]), dist=Dict(k => read(f["distance/$k"]) for k in keys(f["distance"])))
end
b1 = D3.b1
perkdir = joinpath(TOOLS, pcfg["output"]["dir"])

integ(kp, ωv, w, p; kw...) = pc.integrate_chi2_terms(Hd2, ωv, kp; comps, kweight=w, accumulators=(pc.TermSum(),),
                                                    progress=false, p..., kw...)[1].sum
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))
function common_attrs!(f)
    a = attributes(f)
    a["config_toml"] = read(cfgfile, String); a["perk_config_toml"] = read(pcfgfile, String)
    a["masks_config_toml"] = read(mcfgfile, String)
    a["git_commit"] = gitcommit; a["date"] = string(now()); a["model"] = seed
    a["prefactor_pm_per_V"] = Cpm; a["b1_invA"] = b1
    a["term_names"] = String.(collect(pc.CHI2_TERM_NAMES)); a["comp_tags"] = tagof.(comps)
    a["conventions"] = "terms [iω, term, ic] Julia order (h5py: reversed); kernel units (× prefactor_pm_per_V → pm/V). " *
                       "Δ arrays are changes of the k-integrated χ (weights 1/N_k of the mesh used)."
end
backup(file) = isfile(file) && mv(file, file * ".old_$(Dates.format(now(), "yyyymmdd_HHMMSS"))")

# ---------------------------------------------------------------- sens
function sens()
    say("\n== sens: near-line masks on 50×50×18 for each sensitivity run ==")
    out = joinpath(outdir, "sens.h5"); backup(out)
    h5open(out, "w") do f; common_attrs!(f); f["omega_eV"] = ω12; end
    near = [n for (n, M) in MASKS if M["region"] != "BZ"]
    for r in pcfg["sensitivity"]["runs"]
        name = r["name"]; name in cfg["sens"]["runs"] || continue
        p = prm(; η=get(r, "eta", c2["eta"]), Efermi=EF0 + get(r, "dEfermi", 0.0))
        file = joinpath(perkdir, "perk_50x50x18_$name.h5")
        TB, K, dist, NK, pk = h5open(file, "r") do f
            read(f["total/terms"]), read(f["k_frac"]), Dict(k => read(f["distance/$k"]) for k in keys(f["distance"])),
            Int(read(attributes(f)["n_k"])), read(f["perk/terms"])            # perk/terms: [iω, term, ic, ik] ComplexF32
        end
        kp = [SVector{3}(K[:, i]) for i in axes(K, 2)]
        χB = dropdims(sum(TB; dims=2); dims=2)
        h5open(out, "r+") do f
            f["$name/baseline_terms"] = TB
            attributes(f[name])["eta_eV"] = p.η; attributes(f[name])["Efermi_eV"] = p.Efermi
        end
        for mn in sort(near)
            M = MASKS[mn]
            S = findall(<(M["r_b1"] * b1), dist[M["region"]])
            Tb = integ(kp[S], ω12, 1 / NK, p); Tm = integ(kp[S], ω12, 1 / NK, p; maskkw(Int.(M["bands"]), M["kind"])...)
            # check: the base on S equals the stored per-k sum on S (ComplexF32 storage)
            eb = relerr(dropdims(sum(pk[:, :, :, S]; dims=4); dims=4), Tb)
            d = dropdims(sum(Tm .- Tb; dims=2); dims=2)[:, iy] ./ abs.(χB[:, iy])
            say(@sprintf("  %-8s %-32s %5d k  base-on-subset vs stored per-k: %.1e   |Δχ_yyy|/|χ| (exp. ω): %s", name, mn,
                         length(S), eb, join([@sprintf("%.3f", abs(x)) for x in d[3:10]], " ")))
            h5open(out, "r+") do f
                f["$name/$mn/delta_terms"] = Tm .- Tb
                f["$name/$mn/subset_ik"] = S
                attributes(f["$name/$mn"])["n_k"] = length(S); attributes(f["$name/$mn"])["n_k_mesh"] = NK
            end
        end
    end
    write(joinpath(outdir, "summary_sens.txt"), String(take!(copy(report))))
end

# ---------------------------------------------------------------- fine
function fine_on(meshdims, shift, label; gaps=true)
    kpts = pc.kmesh_frac(meshdims...; shift=Tuple(Float64.(shift)))
    NK = length(kpts)
    Km = reduce(hcat, Vector.(kpts))
    sets = unique(vcat([MASKS[n]["region"] for n in keys(MASKS) if MASKS[n]["region"] != "BZ"], cfg["fine"]["gap_lines"]))
    t = @elapsed dist = Dict(s => nodal_distance(NodalSet(D3.B, D3.pts[s]), D3.B, Km) for s in sets)
    say(@sprintf("  [%s] %s mesh, %d k; distances %.0f s", label, join(meshdims, "×"), NK, t))
    p = prm()
    R = Dict{String,Any}("n_k_mesh" => NK)
    basecache = Dict{Tuple{String,Float64},Any}()          # base on the subset, shared by masks of the same region
    for mn in sort([n for (n, M) in MASKS if M["region"] != "BZ"])
        M = MASKS[mn]
        S = findall(<(M["r_b1"] * b1), dist[M["region"]])
        t = @elapsed begin
            Tb = get!(() -> integ(kpts[S], ω12, 1 / NK, p), basecache, (M["region"], M["r_b1"]))
            Tm = integ(kpts[S], ω12, 1 / NK, p; maskkw(Int.(M["bands"]), M["kind"])...)
        end
        R[mn] = (delta=Tm .- Tb, base_S=Tb, nk=length(S))
        say(@sprintf("    %-32s %7d k (%.2f%% of the mesh)  %.0f s", mn, length(S), 100 * length(S) / NK, t))
    end
    if gaps
        gc = mcfg["gap"]
        for L in gc["lines"]
            L["set"] in cfg["fine"]["gap_lines"] || continue
            S = findall(<(L["r_b1"] * b1), dist[L["set"]])
            pairs = [Tuple(Int.(q)) for q in L["pairs"]]
            for Δm in gc["gaps_meV"]
                gm = make_gapmod(Δm / 1000, pairs, gc["window_eV"], EF0)
                alt, occ, ord = gap_stats(Hd2, kpts[S], gm, EF0)
                Sa = S[alt]
                t = @elapsed begin
                    Tb = integ(kpts[Sa], ω12, 1 / NK, p); Tm = integ(kpts[Sa], ω12, 1 / NK, p; gap_mod=gm)
                end
                R["gap_$(L["set"])_$(Δm)meV"] = (delta=Tm .- Tb, nk=count(alt), occ=count(occ), ord=count(ord), nregion=length(S))
                say(@sprintf("    gap %-8s Δ = %5.1f meV: %7d of %7d k altered, %6d occupation changed (%.0f s)",
                             L["set"], Δm, count(alt), length(S), count(occ), t))
            end
        end
    end
    return R
end
function fine()
    say("\n== fine: near-line masks and gaps on a finer mesh ==")
    χB = h5open(joinpath(perkdir, "perk_100x100x18.h5"), "r") do f; dropdims(sum(read(f["total/terms"]); dims=2); dims=2) end
    if cfg["fine"]["check_coarse"]
        mc = ncfg["mesh"]
        R0 = fine_on((mc["nk"], mc["nk"], mc["nkz"]), mc["shift"], "check on the production mesh"; gaps=false)
        mfile = joinpath(TOOLS, mcfg["output"]["masks_dir"], "masks.h5")
        e = maximum(h5open(mfile, "r") do f
            [relerr(R0[mn].delta, read(f["$mn/subset_terms_mask"]) .- read(f["$mn/subset_terms_base"])) for mn in keys(R0) if mn != "n_k_mesh"]
        end)
        say(@sprintf("  check: same code on the production mesh vs masks.h5: max rel. err %.1e  %s", e, e < 1e-10 ? "PASS" : "FAIL"))
        e < 1e-10 || error("coarse check failed")
    end
    R = fine_on(cfg["fine"]["mesh"], cfg["fine"]["shift"], "fine")
    out = joinpath(outdir, "fine_mesh.h5"); backup(out)
    h5open(out, "w") do f
        common_attrs!(f)
        attributes(f)["mesh"] = Int.(cfg["fine"]["mesh"]); attributes(f)["mesh_shift"] = Float64.(cfg["fine"]["shift"])
        attributes(f)["n_k_mesh"] = R["n_k_mesh"]
        f["omega_eV"] = ω12; f["baseline_chi_production"] = χB
        for (k, v) in R
            k == "n_k_mesh" && continue
            f["$k/delta_terms"] = v.delta
            attributes(f[k])["n_k"] = v.nk
            if haskey(v, :occ)
                attributes(f[k])["n_k_occupation_changed"] = v.occ; attributes(f[k])["n_k_order_changed"] = v.ord
                attributes(f[k])["n_k_region"] = v.nregion
            else
                f["$k/base_terms_on_subset"] = v.base_S
            end
        end
    end
    say("  per-mask |Δχ_yyy|/|χ_production| at the exp. ω (fine | production):")
    mfile = joinpath(TOOLS, mcfg["output"]["masks_dir"], "masks.h5")
    for mn in sort([k for k in keys(R) if k != "n_k_mesh" && !startswith(k, "gap")])
        dc = h5open(mfile, "r") do f; read(f["$mn/subset_terms_mask"]) .- read(f["$mn/subset_terms_base"]) end
        a = abs.(dropdims(sum(R[mn].delta; dims=2); dims=2)[3:10, iy] ./ χB[3:10, iy])
        b = abs.(dropdims(sum(dc; dims=2); dims=2)[3:10, iy] ./ χB[3:10, iy])
        say(@sprintf("    %-32s %s", mn, join([@sprintf("%.3f|%.3f", x, y) for (x, y) in zip(a, b)], "  ")))
    end
    write(joinpath(outdir, "summary_fine.txt"), String(take!(copy(report))))
end

# ---------------------------------------------------------------- dense
function dense()
    dc = cfg["dense"]
    HC = 1239.84193
    ωs = vcat([collect(range(r[1], r[2]; step=r[3])) for r in dc["omega_ranges"]]..., HC ./ Float64.(dc["experiment_wavelengths_nm"]))
    ωd = sort(unique(round.(ωs; digits=6)))
    mc = ncfg["mesh"]
    kpts = pc.kmesh_frac(mc["nk"], mc["nk"], mc["nkz"]; shift=Tuple(Float64.(mc["shift"])))
    NK = length(kpts)
    maximum(abs.(reduce(hcat, Vector.(kpts)) .- D3.k)) < 1e-12 || error("mesh differs from distances.h5")
    say("\n== dense: $(length(ωd)) photon energies on $(mc["nk"])×$(mc["nk"])×$(mc["nkz"]) ==")
    out = joinpath(outdir, "dense_omega.h5"); backup(out)
    h5open(out, "w") do f
        common_attrs!(f)
        attributes(f)["mesh"] = [mc["nk"], mc["nk"], mc["nkz"]]; attributes(f)["n_k_mesh"] = NK
        f["omega_eV"] = ωd; f["experiment_wavelengths_nm"] = Float64.(dc["experiment_wavelengths_nm"])
    end
    p = prm()
    t = @elapsed TB = integ(kpts, ωd, 1 / NK, p)
    say(@sprintf("  baseline: %.0f s", t))
    h5open(out, "r+") do f; f["baseline/terms"] = TB; end
    # check against the production totals at the shared ω (the 0.5 and 2.0 eV points are on both grids)
    TP = h5open(joinpath(perkdir, "perk_100x100x18.h5"), "r") do f; read(f["total/terms"]) end
    for w in (0.5, 2.0)
        i, j = findfirst(≈(w), ωd), findfirst(≈(w), ω12)
        i === nothing || say(@sprintf("  check ω = %.1f eV vs perk_100x100x18: rel. err %.1e", w, relerr(TB[i, :, :], TP[j, :, :])))
    end
    for mn in dc["masks"]
        M = MASKS[mn]; kw = maskkw(Int.(M["bands"]), M["kind"])
        if M["region"] == "BZ"
            t = @elapsed T = integ(kpts, ωd, 1 / NK, p; kw...)
            S = Int[]
        else
            S = findall(<(M["r_b1"] * b1), D3.dist[M["region"]])
            t = @elapsed T = TB .- integ(kpts[S], ωd, 1 / NK, p) .+ integ(kpts[S], ωd, 1 / NK, p; kw...)
        end
        h5open(out, "r+") do f
            f["$mn/terms"] = T; f["$mn/subset_ik"] = S
            a = attributes(f[mn]); a["bands"] = Int.(M["bands"]); a["kind"] = M["kind"]; a["region"] = M["region"]
            a["n_k"] = M["region"] == "BZ" ? NK : length(S); a["runtime_s"] = t
        end
        say(@sprintf("  %-32s %.0f s", mn, t))
    end
    write(joinpath(outdir, "summary_dense.txt"), String(take!(copy(report))))
end

mode in ("sens", "all") && sens()
mode in ("fine", "all") && fine()
mode in ("dense", "all") && dense()
