# probing_kspace_tools: Task 2 (nodal line), step 4: per-k χ(2) production run.
#
#   (from the Photocurrents folder; needs step 3's distances.h5)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step4_perk.jl [mode] [config.toml]
#   mode: validate | production | sensitivity | all (default: all = the three in order; production and
#         sensitivity refuse to run unless validation.txt says PASS)
#
# Kernel: probing_kspace_tools/src/shg_formulas_terms.jl (pc.integrate_chi2_terms), with the baseline's
# parameters (configs/task2_perk.toml [chi2]). Accumulators per run:
#   TermSum           k-integrated χ per term                                    (ComplexF64)
#   PerKTerms         χ per k-point and term, weight 1/N_k included              (stored ComplexF32)
#   BinnedPairTerms   χ per band pair × term, summed in shells of distance d to each set of nodal lines
#   PerKPairs         χ per k-point and band pair, only for k close to the lines (D6, amended)
# Modes
#   validate     (D8) 30×30×12 vs the stored baseline: (i) TermSum on all 200 ω; (ii) the full
#                instrumented path on every 10th ω, plus internal consistency of the accumulators
#   production   100×100×18 (config of step 3), the 12 photon energies of [chi2].omega
#   sensitivity  (D5) 50×50×18 at the baseline, at η = 0.05 eV and at E_F + 0.05 eV
# Outputs in probing_kspace_tools/<output.dir>/: validation.txt, perk_<mesh>[_<run>].h5, summary_<mode>.txt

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
include(joinpath(TOOLS, "src", "hk_eigen.jl"))
include(joinpath(TOOLS, "src", "nodal_distance.jl"))

mode = length(ARGS) >= 1 ? ARGS[1] : "all"
mode in ("validate", "production", "sensitivity", "all") || error("unknown mode $mode")
cfgfile = length(ARGS) >= 2 ? ARGS[2] : joinpath(TOOLS, "configs", "task2_perk.toml")
cfg = TOML.parsefile(cfgfile)
ncfgfile = normpath(joinpath(dirname(cfgfile), cfg["nodal_config"]))
ncfg = TOML.parsefile(ncfgfile)
seed = normpath(joinpath(PCROOT, ncfg["model"]["seedname"]))
trs = ncfg["model"]["trs"]
EF = ncfg["model"]["Efermi"]
c2 = cfg["chi2"]
outdir = joinpath(TOOLS, cfg["output"]["dir"])
mkpath(outdir)
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end

report = IOBuffer()
say(args...) = (println(args...); println(report, args...); flush(stdout))
say("# Task 2 step 4 ($mode): per-k χ(2) — $(now()), git $gitcommit, threads $(Threads.nthreads())")
say("# config: $cfgfile (+ $ncfgfile)")

Hd2, nw, Vcell = pc.get_dft_hamiltonian_function_d2(seed; trs)
m = load_wannier_model(seed; trs)
B = m.blatt
b1 = norm(B[:, 1])
# χ prefactor to pm/V, as in shg_3d.ipynb: g_s e³/(ε0 ħ²)·(k_u³/V_cell)·r_u³/ω_u² = e/(ε0 V_cell) for k_u = 1/Å, ω_u = eV/ħ
const QE = 1.602176634e-19; const EPS0 = 8.8541878128e-12
Cpm = 1e12 * QE / EPS0 / Vcell     # (V_cell as a number in Å³; the Å factors cancel) m/V → pm/V
abs(Cpm - 181.60343648833154) < 1e-6 * 181.6 || @warn "prefactor differs from shg_terms_regression_test.ipynb (181.6034 pm/V)"
say(@sprintf("# model %s (trs = %s), %d bands, V_cell = %.4f Å³, χ prefactor C = %.6f pm/V", seed, trs, nw, Vcell, Cpm))

comps = [Tuple(Int.(c)) for c in c2["comps"]]
tagof(c) = join(("x", "y", "z")[collect(c)])
prm(; η=c2["eta"], Efermi=EF) = (; Efermi, eps=c2["eps"], η, eps_ω=c2["eps_omega"], eps_res=c2["eps_res"],
                                  scissor=c2["scissor"], scissor_bands=c2["scissor_bands"])

# ---------------------------------------------------------------- nodal sets (from step 3)
d3file = joinpath(TOOLS, ncfg["output"]["dir"], "step3_distance", "distances.h5")
S3 = h5open(d3file, "r") do f
    a = attributes(f)
    pts = Dict(k => read(f["line_points/$k"]) for k in keys(f["line_points"]))
    shifts = read(attributes(f["control"])["shiftedH_shifts_frac"])
    for i in axes(shifts, 2)
        pts["shiftedH_$i"] = mod.(pts["H_rings"] .+ shifts[:, i], 1.0)
    end
    (pts=pts, r_over_b1=read(f["volume/r_over_b1"]), git=read(a["git_commit"]), date=read(a["date"]),
     mesh=read(a["mesh"]), shift=read(a["mesh_shift"]), k=read(f["mesh/k_frac"]),
     dist=merge(Dict(k => read(f["distance/$k"]) for k in keys(f["distance"])),
                Dict(k => read(f["control/$k"]) for k in keys(f["control"]))))
end
setnames = sort(collect(keys(S3.pts)))
trees = Dict(k => NodalSet(B, S3.pts[k]) for k in setnames)
edges = vcat(0.0, S3.r_over_b1 .* b1, Inf)            # distance shells (1/Å)
nbins = length(edges) - 1
binof(d) = clamp(searchsortedlast(edges, d), 1, nbins)
say(@sprintf("# nodal sets from %s (git %s, %s): %s", d3file, S3.git, S3.date, join(setnames, ", ")))
say("# distance shells (r/|b1|): 0, ", join(S3.r_over_b1, ", "), ", ∞ ($nbins bins)")

# ---------------------------------------------------------------- one run
"""
Run the instrumented k-loop on kpts. Returns a NamedTuple with the accumulators and the distances.
binned: set names for BinnedPairTerms; perk_pairs: (set, r) or nothing.
"""
function run_mesh(kpts, ωvec, p; binned=String[], perk=true, perk_pairs=nothing, progress=true)
    Km = reduce(hcat, Vector.(kpts))
    dist = Dict(k => nodal_distance(trees[k], B, Km) for k in setnames)
    accs = Any[pc.TermSum()]
    perk && push!(accs, pc.PerKTerms())
    bacc = Dict(s => pc.BinnedPairTerms(binof.(dist[s]), nbins) for s in binned)
    append!(accs, values(bacc))
    slot = zeros(Int, length(kpts))
    ppacc = nothing
    if perk_pairs !== nothing
        sel = findall(<(perk_pairs.r), dist[perk_pairs.set])
        slot[sel] = 1:length(sel)
        ppacc = pc.PerKPairs(slot, [findfirst(==(Tuple(Int.(c))), comps) for c in perk_pairs.comps])
        push!(accs, ppacc)
    end
    t = @elapsed pc.integrate_chi2_terms(Hd2, ωvec, kpts; comps, accumulators=Tuple(accs), progress, p...)
    return (; T=accs[1].sum, perk=perk ? accs[2] : nothing, bacc, ppacc, slot, dist, Km, t)
end

relerr(new, ref) = maximum(abs.(new .- ref)) / maximum(abs.(ref))

"Internal consistency of the accumulators of one run (returns the worst relative error)."
function consistency(R; quiet=false)
    worst = 0.0
    T = R.T
    tot = dropdims(sum(T; dims=2); dims=2)
    if R.perk !== nothing
        e = relerr(dropdims(sum(R.perk.contrib; dims=4); dims=4), T)
        quiet || say(@sprintf("    Σ_k per-k terms = TermSum                       rel. err %.1e", e)); worst = max(worst, e)
    end
    for (s, a) in R.bacc
        e = relerr(dropdims(sum(a.sum; dims=(1, 2, 6)); dims=(1, 2, 6)), T)
        quiet || say(@sprintf("    Σ_bins,pairs binned pair×term (%-10s) = TermSum   rel. err %.1e", s, e)); worst = max(worst, e)
    end
    if R.ppacc !== nothing && R.perk !== nothing && size(R.ppacc.data, 5) > 0
        sel = findall(>(0), R.slot)
        e = 0.0
        for (q, ic) in enumerate(R.ppacc.ics)
            a = dropdims(sum(R.ppacc.data[:, :, :, q, :]; dims=(1, 2)); dims=(1, 2))           # [iω, slot]
            b = dropdims(sum(R.perk.contrib[:, :, ic, sel]; dims=2); dims=2)                  # [iω, slot]
            e = max(e, relerr(ComplexF64.(a), b))
        end
        quiet || say(@sprintf("    per-k pairs (ComplexF32) = per-k terms at %d k     rel. err %.1e", length(sel), e))
        worst = max(worst, e > 1e-5 ? e : 0.0)          # ComplexF32 storage: 1e-5 is the bar
    end
    return worst
end

# ---------------------------------------------------------------- write one run
function write_run(file, R, ωvec, p, meshinfo; extra_attrs=Dict())
    h5open(file, "w") do f
        a = attributes(f)
        a["description"] = "per-k, term-resolved χ(2) of PbTaSe2 (Wannier model) with distances to the σ_h-protected nodal lines"
        a["config_toml"] = read(cfgfile, String)
        a["nodal_config_toml"] = read(ncfgfile, String)
        a["git_commit"] = gitcommit
        a["date"] = string(now())
        a["model"] = seed
        a["trs"] = Int(trs)
        a["Efermi_eV"] = p.Efermi
        a["eps_eV"] = p.eps
        a["eta_eV"] = p.η
        a["eps_omega_eV"] = p.eps_ω
        a["eps_res_eV"] = p.eps_res
        a["scissor_eV"] = p.scissor
        a["scissor_bands"] = p.scissor_bands
        a["mesh"] = collect(meshinfo.mesh)
        a["mesh_shift"] = collect(meshinfo.shift)
        a["n_k"] = size(R.Km, 2)
        a["prefactor_pm_per_V"] = Cpm
        a["Vcell_A3"] = Vcell
        a["b1_invA"] = b1
        a["blatt_invA"] = B
        a["distances_h5"] = d3file
        a["distances_h5_git_commit"] = S3.git
        a["runtime_s"] = R.t
        a["term_names"] = String.(collect(pc.CHI2_TERM_NAMES))
        a["conventions"] = "χ in kernel units: multiply by prefactor_pm_per_V for pm/V. Every stored contribution " *
                           "includes the k-weight 1/n_k, so sums over k give χ. Terms in the order of term_names " *
                           "(e_*: three-band Eq. S2, i_*: two-band Eq. S3; see probing_kspace_tools/src/shg_formulas_terms.jl). " *
                           "Band pair (i, j): the part resonant at ω_ij = E_i − E_j (bands sorted, 1-based). " *
                           "Arrays are written in Julia (column-major) order: h5py shows the axes reversed."
        for (k, v) in extra_attrs
            a[k] = v
        end
        f["omega_eV"] = collect(ωvec)
        f["comps"] = reduce(hcat, [collect(c) for c in comps])
        f["comp_tags"] = tagof.(comps)
        f["total/terms"] = R.T                                         # [iω, term, ic]
        f["total/chi"] = dropdims(sum(R.T; dims=2); dims=2)            # [iω, ic]
        f["k_frac"] = R.Km
        for (k, v) in R.dist
            f["distance/$k"] = v
        end
        f["bins/edges_invA"] = edges
        f["bins/edges_over_b1"] = edges ./ b1
        if R.perk !== nothing
            X = ComplexF32.(R.perk.contrib)                             # [iω, term, ic, ik]
            d = create_dataset(f, "perk/terms", datatype(ComplexF32), dataspace(size(X));
                               chunk=(size(X)[1:3]..., min(4096, size(X, 4))))
            write(d, X)
            attributes(d)["axes"] = "[iω, term, ic, ik] (Julia order)"
        end
        for (s, acc) in R.bacc
            d = create_dataset(f, "binned/$s", datatype(ComplexF32), dataspace(size(acc.sum)))
            write(d, ComplexF32.(acc.sum))
            attributes(d)["axes"] = "[i, j, iω, term, ic, bin] (Julia order); bin edges: bins/edges_invA, distance to set $s"
        end
        if R.ppacc !== nothing
            sel = findall(>(0), R.slot)
            f["perk_pairs/ik"] = sel
            d = create_dataset(f, "perk_pairs/data", datatype(ComplexF32), dataspace(size(R.ppacc.data)))
            write(d, R.ppacc.data)
            attributes(d)["axes"] = "[i, j, iω, ic_sel, slot] (Julia order); k-point of slot s: k_frac[:, perk_pairs/ik[s]]"
            f["perk_pairs/comps"] = reduce(hcat, [collect(comps[ic]) for ic in R.ppacc.ics])
        end
    end
end

summ(name) = write(joinpath(outdir, "summary_$name.txt"), String(take!(copy(report))))

# ---------------------------------------------------------------- validate (D8)
function validate()
    v = cfg["validation"]
    say("\n== validation (D8): $(join(v["mesh"], "×")) mesh vs the stored baseline ==")
    file = normpath(joinpath(PCROOT, v["stored"]))
    say("    stored: $file")
    hdr = filter(startswith("#"), readlines(file))
    rows = [parse.(ComplexF64, split(l, '\t')) for l in readlines(file) if !startswith(l, "#") && !isempty(strip(l))]
    D = permutedims(reduce(hcat, rows))          # ω, χe_xyz, χi_xyz, χe_yyy, χi_yyy, χe_yxx, χi_yxx
    stored_tags = ["xyz", "yyy", "yxx"]
    g = v["omega_grid"]
    ωfull = collect(range(g[1], g[2]; length=Int(g[3])))
    maximum(abs.(real.(D[:, 1]) .- ωfull)) < 1e-12 || error("ω grid of the stored file differs from [validation].omega_grid")
    kpts = pc.kmesh_frac(v["mesh"]...; shift=Tuple(Float64.(v["shift"])))
    p = prm()
    ok = true
    # (i) all 200 ω, TermSum only
    t = @elapsed acc = pc.integrate_chi2_terms(Hd2, ωfull, kpts; comps, accumulators=(pc.TermSum(),), progress=false, p...)
    χ = dropdims(sum(acc[1].sum; dims=2); dims=2)
    say(@sprintf("    (i) TermSum, %d ω, %d k: %.1f s", length(ωfull), length(kpts), t))
    for (ic, c) in enumerate(comps)
        j = findfirst(==(tagof(c)), stored_tags)
        e = relerr(χ[:, ic], D[:, 2j] + D[:, 2j+1])
        ok &= e < v["tol"]
        say(@sprintf("        χ_%s vs stored: rel. err %.2e  %s", tagof(c), e, e < v["tol"] ? "PASS" : "FAIL"))
    end
    # (ii) full instrumented path on a subset of ω
    sub = 1:v["omega_stride"]:length(ωfull)
    pc_ = cfg["production"]
    R = run_mesh(kpts, ωfull[sub], p; binned=pc_["binned_sets"],
                 # radius widened to 0.05|b1| here: the 30×30×12 mesh has no k within 0.01|b1| of a line,
                 # and the per-k pair path must be exercised
                 perk_pairs=(set=pc_["perk_pairs_set"], r=max(pc_["perk_pairs_r_b1"], 0.05) * b1, comps=pc_["perk_pairs_comps"]),
                 progress=false)
    say(@sprintf("    (ii) instrumented (per-k terms, %d binned pair×term sets, per-k pairs at %d k), %d ω: %.1f s",
                 length(R.bacc), count(>(0), R.slot), length(sub), R.t))
    χs = dropdims(sum(R.T; dims=2); dims=2)
    for (ic, c) in enumerate(comps)
        j = findfirst(==(tagof(c)), stored_tags)
        e = relerr(χs[:, ic], D[sub, 2j] + D[sub, 2j+1])
        ok &= e < v["tol"]
        say(@sprintf("        χ_%s vs stored: rel. err %.2e  %s", tagof(c), e, e < v["tol"] ? "PASS" : "FAIL"))
    end
    e = consistency(R)
    ok &= e < v["tol"]
    say("    accumulators consistent: ", e < v["tol"] ? "PASS" : "FAIL")
    tpk = R.t / length(kpts) * Threads.nthreads() / length(sub)
    say(@sprintf("    cost: %.2f ms per k-point per ω per thread (instrumented)", 1e3 * tpk))
    verdict = ok ? "PASS" : "FAIL"
    say("    VALIDATION: $verdict")
    write(joinpath(outdir, "validation.txt"), String(take!(copy(report))))
    summ("validate")
    return ok, tpk
end

validated() = isfile(joinpath(outdir, "validation.txt")) && occursin("VALIDATION: PASS", read(joinpath(outdir, "validation.txt"), String))

# ---------------------------------------------------------------- production
function production()
    validated() || error("run the validation first (mode validate); production needs validation.txt with PASS")
    mc = ncfg["mesh"]
    mesh = (mc["nk"], mc["nk"], mc["nkz"]); shift = Tuple(Float64.(mc["shift"]))
    kpts = pc.kmesh_frac(mesh...; shift)
    ωvec = Float64.(c2["omega"])
    say("\n== production: $(join(mesh, "×")) (shift $shift), $(length(kpts)) k, ω = $(ωvec) eV ==")
    Km = reduce(hcat, Vector.(kpts))
    maximum(abs.(Km .- S3.k)) < 1e-14 || error("production mesh differs from the mesh of distances.h5")
    pc_ = cfg["production"]
    R = run_mesh(kpts, ωvec, prm(); binned=pc_["binned_sets"],
                 perk_pairs=(set=pc_["perk_pairs_set"], r=pc_["perk_pairs_r_b1"] * b1, comps=pc_["perk_pairs_comps"]))
    say(@sprintf("    run: %.1f s", R.t))
    e = maximum(maximum(abs.(R.dist[k] .- S3.dist[k])) for k in setnames)
    say(@sprintf("    distances = distances.h5 (step 3): max diff %.1e 1/Å  %s", e, e < 1e-12 ? "PASS" : "FAIL"))
    consistency(R)
    χ = dropdims(sum(R.T; dims=2); dims=2)
    iy, ix = findfirst(==((2, 2, 2)), comps), findfirst(==((2, 1, 1)), comps)
    say("    ω (eV)   χ_yyy (pm/V)                 χ_yxx (pm/V)                 |χ_yyy + χ_yxx| / |χ_yyy|")
    for (iω, ω) in enumerate(ωvec)
        say(@sprintf("    %.3f   %+9.3f %+9.3fi   %+9.3f %+9.3fi   %.2e", ω, Cpm * real(χ[iω, iy]), Cpm * imag(χ[iω, iy]),
                     Cpm * real(χ[iω, ix]), Cpm * imag(χ[iω, ix]), abs(χ[iω, iy] + χ[iω, ix]) / abs(χ[iω, iy])))
    end
    file = joinpath(outdir, "perk_$(join(mesh, "x")).h5")
    t = @elapsed write_run(file, R, ωvec, prm(), (; mesh, shift); extra_attrs=Dict("run" => "production"))
    say(@sprintf("    wrote %s (%.0f MB, %.1f s)", file, filesize(file) / 2^20, t))
    summ("production")
end

# ---------------------------------------------------------------- sensitivity (D5)
function sensitivity()
    validated() || error("run the validation first (mode validate)")
    sc = cfg["sensitivity"]
    mc = ncfg["mesh"]
    mesh = Tuple(sc["mesh"]); shift = Tuple(Float64.(mc["shift"]))
    kpts = pc.kmesh_frac(mesh...; shift)
    ωvec = Float64.(c2["omega"])
    say("\n== sensitivity (D5): $(join(mesh, "×")) (shift $shift), $(length(kpts)) k ==")
    for r in sc["runs"]
        p = prm(; η=get(r, "eta", c2["eta"]), Efermi=EF + get(r, "dEfermi", 0.0))
        say(@sprintf("  run %-8s η = %.3f eV, E_F = %.4f eV (E_F%+.3f)", r["name"], p.η, p.Efermi, p.Efermi - EF))
        R = run_mesh(kpts, ωvec, p; binned=sc["binned_sets"], progress=false)
        say(@sprintf("    run: %.1f s", R.t))
        consistency(R; quiet=true) < 1e-10 || say("    WARNING: accumulators inconsistent")
        file = joinpath(outdir, "perk_$(join(mesh, "x"))_$(r["name"]).h5")
        write_run(file, R, ωvec, p, (; mesh, shift); extra_attrs=Dict("run" => "sensitivity: " * r["name"]))
        χ = dropdims(sum(R.T; dims=2); dims=2)
        iy = findfirst(==((2, 2, 2)), comps)
        say("    |χ_yyy| (pm/V) at ω = " * join([@sprintf("%.3f: %.2f", ω, Cpm * abs(χ[i, iy])) for (i, ω) in enumerate(ωvec)], ", "))
        say(@sprintf("    wrote %s (%.0f MB)", file, filesize(file) / 2^20))
    end
    summ("sensitivity")
end

if mode == "validate" || mode == "all"
    ok, _ = validate()
    ok || error("validation FAILED: not running production")
end
mode in ("production", "all") && production()
mode in ("sensitivity", "all") && sensitivity()
println("\ndone: $(outdir)")
