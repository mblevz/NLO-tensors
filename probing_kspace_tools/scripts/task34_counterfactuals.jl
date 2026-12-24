# probing_kspace_tools: Task 3 (band masks) and Task 4a (gap opened by hand at the nodal lines).
#
#   (from the Photocurrents folder; needs step 3's distances.h5 and step 4's perk_100x100x18.h5)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task34_counterfactuals.jl [mode] [config.toml]
#   mode: test | masks | gap | all  (default all = test, masks, gap; masks and gap refuse to run unless
#         test_counterfactuals.txt says PASS)
#
# Kernel: probing_kspace_tools/src/shg_formulas_terms.jl with the hooks band_mask, intermediate_mask, gap_mod.
# The baseline χ is total/terms of step 4's production file (same mesh, same code, same parameters).
#
# Region-restricted changes (masks near a line, every gap change) use the subset trick:
#   χ_changed = χ_base + Σ_{k∈S} w [χ_k(changed) − χ_k(base)],   w = 1/N_k of the full mesh,
# with both per-k sums recomputed in Float64 on S, so the difference is not limited by the stored ComplexF32.
#
# Task 3 masks (true = drop):
#   kind "all"          band_mask(k,n,m,l) = n∈B || m∈B || l∈B (two-band pairs: l = 0), mask_intermediate = true:
#                       the bands B are removed completely (as n, m, l and as intermediate p in Eq. S5)
#   kind "intermediate" intermediate_mask(k,n,m,p) = p∈B: B removed only as intermediate p in r_{nm;b} (Eq. S5)
# Task 4a gap_mod: for each listed adjacent pair (n, n+1) with E_{n+1} − E_n < Δ, set E_n, E_{n+1} to
#   midpoint ∓ Δ/2 (eigenvectors unchanged). Occupations follow the changed energies (DECISION 2026-12-13).
#   "window" pairs: scan n upward over bands with both n, n+1 inside E_F ± window; a pair that is opened is
#   not reused (n+1 is skipped), so the pairs changed at one k never overlap.
# Outputs in probing_kspace_tools/<output.*_dir>/: test_counterfactuals.txt, masks.h5, gapmod.h5, summary_*.txt

using LinearAlgebra
BLAS.set_num_threads(1)
using Printf
using Dates
using TOML
using HDF5
import Photocurrents as pc

const TOOLS = normpath(joinpath(@__DIR__, ".."))
const PCROOT = normpath(joinpath(TOOLS, ".."))

mode = length(ARGS) >= 1 ? ARGS[1] : "all"
mode in ("test", "masks", "gap", "all") || error("unknown mode $mode")
cfgfile = length(ARGS) >= 2 ? ARGS[2] : joinpath(TOOLS, "configs", "task34_counterfactuals.toml")
cfg = TOML.parsefile(cfgfile)
pcfgfile = normpath(joinpath(dirname(cfgfile), cfg["perk_config"]))
pcfg = TOML.parsefile(pcfgfile)
ncfgfile = normpath(joinpath(dirname(pcfgfile), pcfg["nodal_config"]))
ncfg = TOML.parsefile(ncfgfile)
seed = normpath(joinpath(PCROOT, ncfg["model"]["seedname"]))
trs = ncfg["model"]["trs"]
EF = ncfg["model"]["Efermi"]
c2 = pcfg["chi2"]
mdir = joinpath(TOOLS, cfg["output"]["masks_dir"]); mkpath(mdir)
gdir = joinpath(TOOLS, cfg["output"]["gap_dir"]); mkpath(gdir)
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end

report = IOBuffer()
say(args...) = (println(args...); println(report, args...); flush(stdout))
say("# Tasks 3/4a ($mode): counterfactual χ(2) — $(now()), git $gitcommit, threads $(Threads.nthreads())")
say("# config: $cfgfile (+ $pcfgfile, $ncfgfile)")

Hd2, nw, Vcell = pc.get_dft_hamiltonian_function_d2(seed; trs)
const QE = 1.602176634e-19; const EPS0 = 8.8541878128e-12
Cpm = 1e12 * QE / EPS0 / Vcell
comps = [Tuple(Int.(c)) for c in c2["comps"]]
tagof(c) = join(("x", "y", "z")[collect(c)])
P = (; Efermi=EF, eps=c2["eps"], η=c2["eta"], eps_ω=c2["eps_omega"], eps_res=c2["eps_res"],
       scissor=c2["scissor"], scissor_bands=c2["scissor_bands"])
ωvec = Float64.(c2["omega"])
TN = String.(collect(pc.CHI2_TERM_NAMES))

# ---------------------------------------------------------------- production mesh, baseline, distances
mc = ncfg["mesh"]
mesh = (mc["nk"], mc["nk"], mc["nkz"]); shift = Tuple(Float64.(mc["shift"]))
kpts = pc.kmesh_frac(mesh...; shift)
NK = length(kpts)
Km = reduce(hcat, Vector.(kpts))
d3file = joinpath(TOOLS, ncfg["output"]["dir"], "step3_distance", "distances.h5")
D3 = h5open(d3file, "r") do f
    (k=read(f["mesh/k_frac"]), b1=read(attributes(f)["b1_invA"]),
     dist=merge(Dict(k => read(f["distance/$k"]) for k in keys(f["distance"])),
                Dict(k => read(f["control/$k"]) for k in keys(f["control"]))))
end
b1 = D3.b1
maximum(abs.(D3.k .- Km)) < 1e-12 || error("k-mesh of distances.h5 differs from the production mesh")
pfile = joinpath(TOOLS, pcfg["output"]["dir"], "perk_$(join(mesh, "x")).h5")
TB = h5open(pfile, "r") do f
    maximum(abs.(read(f["omega_eV"]) .- ωvec)) < 1e-12 || error("ω of $pfile differ from the config")
    read(f["total/terms"])                                       # [iω, term, ic], ComplexF64
end
χB = dropdims(sum(TB; dims=2); dims=2)                           # [iω, ic]
say(@sprintf("# baseline: %s; %d k (%s, shift %s); distances: %s", pfile, NK, join(mesh, "×"), shift, d3file))

# ---------------------------------------------------------------- helpers
"k-integrated terms [iω, term, ic] over kp with weight w per k-point."
integ(kp, w; kw...) = pc.integrate_chi2_terms(Hd2, ωvec, kp; comps, kweight=w, accumulators=(pc.TermSum(),),
                                             progress=false, P..., kw...)[1].sum
maskkw(B, kind) = kind == "all" ?
    (; band_mask=(k, n, m, l) -> (n in B || m in B || l in B), mask_intermediate=true) :
    kind == "intermediate" ? (; intermediate_mask=(k, n, m, p) -> p in B) : error("mask kind $kind")
relerr(a, b) = maximum(abs.(a .- b)) / maximum(abs.(b))

"gap_mod for gap Δ (eV) on pairs (vector of (n, n+1)) or :window. Counts opened pairs per thread."
function make_gapmod(Δ, pairs, window)
    function gm(k, E, V)
        if pairs === :window
            n = 1
            while n < length(E)
                if abs(E[n] - EF) < window && abs(E[n+1] - EF) < window && E[n+1] - E[n] < Δ
                    mid = (E[n] + E[n+1]) / 2; E[n] = mid - Δ / 2; E[n+1] = mid + Δ / 2
                    n += 2
                else
                    n += 1
                end
            end
        else
            for (a, b) in pairs
                if E[b] - E[a] < Δ
                    mid = (E[a] + E[b]) / 2; E[a] = mid - Δ / 2; E[b] = mid + Δ / 2
                end
            end
        end
        return nothing
    end
    return gm
end

"Per-k bookkeeping of a gap change: (altered, occupation changed, order changed) flags."
function gap_stats(kp, gm)
    n = length(kp)
    alt = falses(n); occ = falses(n); ord = falses(n)
    Threads.@threads for i in 1:n
        E = eigvals(Hermitian(Hd2(kp[i])[1]))
        E2 = copy(E); gm(kp[i], E2, nothing)
        alt[i] = E2 != E
        occ[i] = any((E .<= EF) .!= (E2 .<= EF))
        ord[i] = !issorted(E2)
    end
    return alt, occ, ord
end

# ---------------------------------------------------------------- test
testfile = joinpath(mdir, "test_counterfactuals.txt")
function test()
    v = pcfg["validation"]
    say("\n== test: hooks with trivial arguments reproduce the baseline; subset trick = direct run ==")
    file = normpath(joinpath(PCROOT, v["stored"]))
    rows = [parse.(ComplexF64, split(l, '\t')) for l in readlines(file) if !startswith(l, "#") && !isempty(strip(l))]
    D = permutedims(reduce(hcat, rows))
    g = v["omega_grid"]
    ωf = collect(range(g[1], g[2]; length=Int(g[3])))
    sub = 1:v["omega_stride"]:length(ωf)
    kp = pc.kmesh_frac(v["mesh"]...; shift=Tuple(Float64.(v["shift"])))
    w = 1 / length(kp)
    rn(; kweight=w, kw...) = dropdims(sum(pc.integrate_chi2_terms(Hd2, ωf[sub], kp; comps, kweight,
                     accumulators=(pc.TermSum(),), progress=false, P..., kw...)[1].sum; dims=2); dims=2)
    ok = true
    chk(name, e, tol) = (ok &= e < tol; say(@sprintf("    %-58s rel. err %.2e  %s", name, e, e < tol ? "PASS" : "FAIL")))
    base = rn()
    j = Dict("yyy" => 2, "yxx" => 3)
    for (ic, c) in enumerate(comps)
        jj = j[tagof(c)]
        chk("no hooks, χ_$(tagof(c)) vs stored $(join(v["mesh"], "×")) baseline", relerr(base[:, ic], D[sub, 2jj] + D[sub, 2jj+1]), v["tol"])
    end
    chk("band_mask ≡ false (mask_intermediate = true) vs no hooks", relerr(rn(; band_mask=(k, n, m, l) -> false, mask_intermediate=true), base), 1e-12)
    chk("intermediate_mask ≡ false vs no hooks", relerr(rn(; intermediate_mask=(k, n, m, p) -> false), base), 1e-12)
    chk("gap_mod with Δ = 0 (no-op) vs no hooks", relerr(rn(; gap_mod=make_gapmod(0.0, [(16, 17)], 0.0)), base), 1e-12)
    # a non-trivial mask must change χ
    e = relerr(rn(; maskkw([16, 17], "intermediate")...), base)
    ok &= e > 1e-6
    say(@sprintf("    intermediate_mask {16,17} changes χ: rel. change %.2e  %s", e, e > 1e-6 ? "PASS" : "FAIL"))
    # subset trick on half of the k-points, for a mask and for a gap change
    S = 1:2:length(kp)
    for (name, kw) in (("mask all {16,17}", maskkw([16, 17], "all")),
                       ("gap_mod Δ = 30 meV on (16,17)", (; gap_mod=make_gapmod(0.03, [(16, 17)], 0.0))),
                       ("gap_mod Δ = 30 meV, window ±0.6 eV", (; gap_mod=make_gapmod(0.03, :window, 0.6))))
        wv = zeros(length(kp)); wv[S] .= w
        direct_on_S = rn(; kweight=wv, kw...)
        trick = base .- rn(; kweight=wv) .+ direct_on_S
        wv2 = fill(w, length(kp)); wv2[S] .= 0
        direct = rn(; kweight=wv2) .+ direct_on_S          # unchanged off S + changed on S, computed directly
        chk("subset trick vs direct ($name)", relerr(trick, direct), 1e-12)
    end
    say("TEST: ", ok ? "PASS" : "FAIL")
    write(testfile, String(take!(copy(report))))
    return ok
end
passed() = isfile(testfile) && occursin("TEST: PASS", read(testfile, String))

function attrs!(f, extra)
    a = attributes(f)
    a["config_toml"] = read(cfgfile, String)
    a["perk_config_toml"] = read(pcfgfile, String)
    a["git_commit"] = gitcommit
    a["date"] = string(now())
    a["model"] = seed
    a["baseline_file"] = pfile
    a["distances_file"] = d3file
    a["mesh"] = collect(mesh); a["mesh_shift"] = collect(shift); a["n_k"] = NK
    a["Efermi_eV"] = P.Efermi; a["eps_eV"] = P.eps; a["eta_eV"] = P.η
    a["eps_omega_eV"] = P.eps_ω; a["eps_res_eV"] = P.eps_res
    a["prefactor_pm_per_V"] = Cpm; a["b1_invA"] = b1
    a["term_names"] = TN
    a["conventions"] = "χ in kernel units (× prefactor_pm_per_V → pm/V). Arrays [iω, term, ic] in Julia order " *
                       "(h5py shows axes reversed). Terms: e_* three-band Eq. S2 (1st..3rd bracketed terms), " *
                       "i_A..i_D two-band Eq. S3 (1st..4th). Bands 1-based, sorted by energy at each k."
    for (k, v) in extra; a[k] = v; end
end

# ---------------------------------------------------------------- Task 3: masks
function masks()
    say("\n== Task 3: band masks ==")
    out = joinpath(mdir, "masks.h5")
    isfile(out) && (mv(out, out * ".old_$(Dates.format(now(), "yyyymmdd_HHMMSS"))"); say("    (previous masks.h5 kept with a date suffix)"))
    h5open(out, "w") do f
        attrs!(f, Dict("description" => "Task 3: χ(2) with bands removed (all roles, or intermediate states only)"))
        f["omega_eV"] = ωvec; f["comp_tags"] = tagof.(comps)
        f["baseline/terms"] = TB
    end
    for M in cfg["masks"]
        B = Int.(M["bands"]); kw = maskkw(B, M["kind"])
        if M["region"] == "BZ"
            S = collect(1:NK)
            t = @elapsed T = integ(kpts, 1 / NK; kw...)
            Tb_S = TB; Tm_S = T
        else
            r = M["r_b1"] * b1
            S = findall(<(r), D3.dist[M["region"]])
            t = @elapsed begin
                Tb_S = integ(kpts[S], 1 / NK)
                Tm_S = integ(kpts[S], 1 / NK; kw...)
            end
            T = TB .- Tb_S .+ Tm_S
        end
        χ = dropdims(sum(T; dims=2); dims=2)
        say(@sprintf("  %-32s bands %s, %-12s region %-8s (%6d k) %6.0f s", M["name"], B, M["kind"], M["region"], length(S), t))
        for (ic, c) in enumerate(comps)
            say("      χ_$(tagof(c)):  ω (eV)  |χ_base| (pm/V)  |χ_mask|  Δχ/|χ_base| (complex)")
            for iω in eachindex(ωvec)
                d = (χ[iω, ic] - χB[iω, ic]) / abs(χB[iω, ic])
                say(@sprintf("              %6.3f  %10.1f  %10.1f  %+.3f%+.3fi", ωvec[iω], Cpm * abs(χB[iω, ic]), Cpm * abs(χ[iω, ic]), real(d), imag(d)))
            end
        end
        h5open(out, "r+") do f
            g = create_group(f, M["name"])
            g["terms"] = T
            g["chi"] = χ
            g["subset_ik"] = M["region"] == "BZ" ? Int[] : S
            M["region"] == "BZ" || (g["subset_terms_base"] = Tb_S; g["subset_terms_mask"] = Tm_S)
            a = attributes(g)
            a["bands"] = B; a["kind"] = M["kind"]; a["region"] = M["region"]
            a["r_b1"] = get(M, "r_b1", -1.0); a["n_k_changed"] = length(S); a["runtime_s"] = t
        end
    end
    write(joinpath(mdir, "summary_masks.txt"), String(take!(copy(report))))
end

# ---------------------------------------------------------------- Task 4a: gap opening
function gap()
    gc = cfg["gap"]
    say("\n== Task 4a: gap opened at the lines (occupations follow the changed energies) ==")
    out = joinpath(gdir, "gapmod.h5")
    isfile(out) && (mv(out, out * ".old_$(Dates.format(now(), "yyyymmdd_HHMMSS"))"); say("    (previous gapmod.h5 kept with a date suffix)"))
    h5open(out, "w") do f
        attrs!(f, Dict("description" => "Task 4a: χ(2) with the band gap at nodal lines opened by hand to Δ " *
                                        "(symmetric about the pair midpoint; occupations follow the changed energies)",
                       "window_eV" => gc["window_eV"]))
        f["omega_eV"] = ωvec; f["comp_tags"] = tagof.(comps)
        f["baseline/terms"] = TB
    end
    for L in gc["lines"]
        r = L["r_b1"] * b1
        S = findall(<(r), D3.dist[L["set"]])
        pairs = L["pairs"] == "window" ? :window : [Tuple(Int.(p)) for p in L["pairs"]]
        t0 = @elapsed Tb_S = integ(kpts[S], 1 / NK)
        say(@sprintf("  %s: %d k within %.2f |b1| of %s, pairs %s (base on subset: %.0f s)", L["name"], length(S), L["r_b1"], L["set"],
                     pairs === :window ? "adjacent in E_F ± $(gc["window_eV"]) eV" : string(pairs), t0))
        for Δm in gc["gaps_meV"]
            gm = make_gapmod(Δm / 1000, pairs, gc["window_eV"])
            alt, occ, ord = gap_stats(kpts[S], gm)
            Sa = S[alt]                                    # only k where the energies change
            t = @elapsed begin
                Tb_a = integ(kpts[Sa], 1 / NK)
                Tm_a = integ(kpts[Sa], 1 / NK; gap_mod=gm)
            end
            T = TB .- Tb_a .+ Tm_a
            χ = dropdims(sum(T; dims=2); dims=2)
            say(@sprintf("    Δ = %5.1f meV: %6d k altered, %5d with occupations changed, %4d with band order changed (%.0f s)",
                         Δm, count(alt), count(occ), count(ord), t))
            ic = 1
            say("      χ_$(tagof(comps[ic])):  ω   Δχ/|χ_base|   " * join(TN, "  "), " (term changes / |χ_base|, real parts)")
            for iω in eachindex(ωvec)
                d = (χ[iω, ic] - χB[iω, ic]) / abs(χB[iω, ic])
                dt = real.((T[iω, :, ic] .- TB[iω, :, ic]) ./ abs(χB[iω, ic]))
                say(@sprintf("              %5.3f  %+.3f%+.3fi  ", ωvec[iω], real(d), imag(d)) * join([@sprintf("%+.3f", x) for x in dt], " "))
            end
            h5open(out, "r+") do f
                g = create_group(f, "$(L["set"])/gap_$(Δm)meV")
                g["terms"] = T; g["chi"] = χ
                g["altered_ik"] = Sa; g["occupation_changed_ik"] = S[occ]; g["order_changed_ik"] = S[ord]
                g["subset_terms_base"] = Tb_a; g["subset_terms_mod"] = Tm_a
                a = attributes(g)
                a["gap_meV"] = Δm; a["set"] = L["set"]; a["name"] = L["name"]; a["r_b1"] = L["r_b1"]
                a["pairs"] = pairs === :window ? "window" : string(pairs)
                a["n_k_region"] = length(S); a["n_k_altered"] = count(alt)
                a["n_k_occupation_changed"] = count(occ); a["n_k_order_changed"] = count(ord); a["runtime_s"] = t
            end
        end
    end
    write(joinpath(gdir, "summary_gap.txt"), String(take!(copy(report))))
end

if mode in ("test", "all")
    test() || mode == "test" || error("test failed: see $testfile")
end
if mode in ("masks", "all")
    passed() || error("run mode test first (needs TEST: PASS in $testfile)")
    masks()
end
if mode in ("gap", "all")
    passed() || error("run mode test first (needs TEST: PASS in $testfile)")
    gap()
end
