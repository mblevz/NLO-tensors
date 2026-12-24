# probing_kspace_tools: Task 2 (nodal line), step 3: distance d(k) to the nodal lines.
#
#   (from the Photocurrents folder; needs step 2's nodal_line.h5)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step3_distance.jl [config.toml]
#
# Method: src/nodal_distance.jl. The step-2 line points are densified along each ordered line, the
# A_rings segments are bridged across the removed symmetry-enforced A–L lines, and a KD-tree over
# periodic images gives the 3D Cartesian distance (1/Å) from any k-point to the nearest line point.
# Sets (config [distance]):
#   all (D1: every σ_h-protected line), NL1, NL2, NL3, H_rings (= NL1 ∪ NL2), A_rings, M_arcs, other
#   controls (D3): enforced (the removed symmetry-enforced crossings), shiftedH_i (H_rings shifted
#   rigidly by random fractional vectors)
# Also (D2) the local band-pair gap E_{n+1} − E_n of each family's crossing pair on the mesh.
# Checks
#   A. KD-tree distance == brute-force distance (random k)
#   B. densified lines: max spacing, unjoined gaps in the ordering, bridge lengths
#   C. volume fraction vs r: production mesh vs continuum (uniform random k); mesh-limited r (D4)
# Outputs in probing_kspace_tools/<output.dir>/step3_distance/: distances.h5, summary.txt

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
using Random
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

cfgfile = length(ARGS) >= 1 ? ARGS[1] : joinpath(TOOLS, "configs", "task2_nodal_line.toml")
cfg = TOML.parsefile(cfgfile)
seed = normpath(joinpath(PCROOT, cfg["model"]["seedname"]))
EF = cfg["model"]["Efermi"]
dc, mc = cfg["distance"], cfg["mesh"]
resdir = joinpath(TOOLS, cfg["output"]["dir"])
h5in = joinpath(resdir, "step2_nodal_line", "nodal_line.h5")
outdir = joinpath(resdir, "step3_distance")
mkpath(outdir)
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end

report = IOBuffer()
say(args...) = (println(args...); println(report, args...))
say("# Task 2 step 3: distance to the nodal lines — $(now()), git $gitcommit, threads $(Threads.nthreads())")
say("# config: $cfgfile")
say("# nodal lines: $h5in")

m = load_wannier_model(seed; trs=cfg["model"]["trs"])
B = m.blatt
b1 = norm(B[:, 1])

# ---------------------------------------------------------------- read step 2
P = h5open(h5in, "r") do f
    a = attributes(f)
    @assert maximum(abs.(read(a["blatt_invA"]) - B)) < 1e-12 "nodal_line.h5 was made with another model"
    (h=read(a["grid_spacing_invA"]), git=read(a["git_commit"]), date=read(a["date"]),
     k=read(f["points/k_frac"]), lid=read(f["points/line_id"]), ord=read(f["points/order_in_line"]),
     id=read(f["lines/id"]), closed=read(f["lines/closed"]) .== 1, ends=read(f["lines/ends"]),
     family=read(f["lines/family"]), band_lo=read(f["lines/band_lo"]), band_lo_max=read(f["lines/band_lo_max"]),
     kenf=read(f["enforced_removed/k_frac"]))
end
h = P.h
say(@sprintf("# step-2 file: git %s, %s; grid spacing h = %.5f 1/Å = %.4f |b1|", P.git, P.date, h, h / b1))

# ---------------------------------------------------------------- B. densify, bridge
say("\n[B] Densified lines (max spacing $(dc["densify"]) h; ordered points farther apart than $(dc["max_join"]) h are not joined)")
families = unique(P.family)
dense = Dict(f => zeros(3, 0) for f in families)
bridged = Dict(f => zeros(3, 0) for f in families)
endpts = Dict(f => Vector{Vector{Float64}}() for f in families)
for (j, id) in enumerate(P.id)
    sub = findall(==(id), P.lid)
    sub = sub[sortperm(P.ord[sub])]
    K = P.k[:, sub]
    Kd, nj = densify_line(B, K, P.closed[j]; maxstep=dc["densify"] * h, maxjump=dc["max_join"] * h)
    nj > 0 && say("    line $id ($(P.family[j])): $nj unjoined gap(s) in the ordering")
    dense[P.family[j]] = hcat(dense[P.family[j]], Kd)
    if !P.closed[j] && length(sub) > 1
        r = split(P.ends[j], "/")
        r[1] == "enforced" && push!(endpts[P.family[j]], K[:, 1])
        r[end] == "enforced" && push!(endpts[P.family[j]], K[:, end])
    end
end
for f in dc["bridge_families"]
    haskey(endpts, f) || continue
    Kb, lens, unpaired = bridge_segments(B, endpts[f]; maxlen=dc["bridge_max"] * h, maxstep=dc["densify"] * h)
    bridged[f] = Kb
    say(@sprintf("    %s: %d ends at removed symmetry-enforced lines → %d bridges, length %s h (%d points added)",
                 f, length(endpts[f]), length(lens), isempty(lens) ? "-" : @sprintf("%.1f…%.1f", extrema(lens ./ h)...), size(Kb, 2)))
    isempty(unpaired) || say(@sprintf("    %d %s ends left unbridged (no mutual-nearest partner within %.0f h; nearest other end %.1f…%.1f h): the set has gaps of up to half that size there", length(unpaired), f, dc["bridge_max"], extrema(unpaired ./ h)...))
end
function spacing_max(K)
    size(K, 2) < 2 && return 0.0
    X = reduce(hcat, [B * (K .+ [n1, n2, 0]) for n1 in -1:1 for n2 in -1:1])
    return maximum(maximum.(knn(KDTree(X), B * K, 2)[2]))   # nearest other point (the other is itself)
end

# sets: name => fractional points
fam_order = ["NL1", "NL2", "NL3", "A_rings", "M_arcs", "other"]
fam_order = vcat([f for f in fam_order if f in families], sort([f for f in families if !(f in fam_order)]))
sets = Pair{String,Matrix{Float64}}[]
push!(sets, "all" => reduce(hcat, [hcat(dense[f], bridged[f]) for f in families]))
for f in fam_order
    push!(sets, f => hcat(dense[f], bridged[f]))
    f == "NL2" && push!(sets, "H_rings" => hcat(dense["NL1"], dense["NL2"]))
end
controls = Pair{String,Matrix{Float64}}["enforced" => mod.(P.kenf, 1.0)]
rng = MersenneTwister(dc["shift_seed"])
Hset = last(sets[findfirst(p -> first(p) == "H_rings", sets)])
# in-plane shift uniform; k3 shift a whole number of mesh-layer spacings (1/nkz), so the shifted rings sit
# between mesh layers like the real ones (a ring lying on a layer would be resolved far better by the mesh)
# Each shifted copy must stay at least control_min_sep_b1·|b1| from the real H rings everywhere (rejection
# sampling), so the distance shells of the control and of the real rings do not overlap.
Htree = NodalSet(B, Hset)
minsep = dc["control_min_sep_b1"] * b1
shifts = Vector{Vector{Float64}}(); sepmin = Float64[]; tries = Int[]
for _ in 1:dc["n_shifted"]
    for t in 1:10_000
        s = [rand(rng), rand(rng), rand(rng, 1:mc["nkz"]-1) / mc["nkz"]]
        dmin = minimum(nodal_distance(Htree, B, mod.(Hset .+ s, 1.0)))
        if dmin >= minsep
            push!(shifts, s); push!(sepmin, dmin); push!(tries, t)
            break
        end
        t == 10_000 && error("no shift with separation ≥ $(dc["control_min_sep_b1"]) |b1| found")
    end
end
for (i, s) in enumerate(shifts)
    push!(controls, "shiftedH_$i" => mod.(Hset .+ s, 1.0))
end
say("    set          points   nearest-neighbour spacing max (h)")
for (name, K) in vcat(sets, controls[1:1])
    say(@sprintf("    %-10s %8d   %.2f", name, size(K, 2), spacing_max(K) / h))
end
say("    (enforced: the removed symmetry-enforced crossings as found by the step-2 refinement, not densified)")
say("    shifted H_rings controls, fractional shifts: ", join([@sprintf("(%.3f, %.3f, %.3f)", s...) for s in shifts], ", "))
say("    minimum distance of each control to the real H rings (|b1|): ", join([@sprintf("%.3f", x / b1) for x in sepmin], ", "),
    "  (required ≥ $(dc["control_min_sep_b1"]); draws needed: ", join(tries, ", "), ")")

t = @elapsed trees = [name => NodalSet(B, K) for (name, K) in vcat(sets, controls)]
say(@sprintf("    KD-trees built in %.1f s", t))
tree(name) = last(trees[findfirst(p -> first(p) == name, trees)])

# ---------------------------------------------------------------- A. brute-force test
say("\n[A] KD-tree distance vs brute force ($(dc["n_brute"]) random k in [0,1)³)")
rngq = MersenneTwister(5)
kq = rand(rngq, 3, dc["n_brute"])
for name in ("all", "NL3", "enforced", "shiftedH_1")
    K = name in first.(sets) ? last(sets[findfirst(p -> first(p) == name, sets)]) : last(controls[findfirst(p -> first(p) == name, controls)])
    dk = nodal_distance(tree(name), B, kq)
    db = zeros(size(kq, 2))
    local tb = @elapsed Threads.@threads for i in axes(kq, 2)
        db[i] = brute_dist(B, K, kq[:, i])
    end
    err = maximum(abs.(dk - db))
    say(@sprintf("    %-10s max |d_tree − d_brute| = %.1e 1/Å  (d from %.3f to %.3f 1/Å; brute force %.1f s)  %s",
                 name, err, extrema(db)..., tb, err < 1e-10 ? "PASS" : "FAIL"))
end

# ---------------------------------------------------------------- mesh distances and local gaps
nk, nkz = mc["nk"], mc["nkz"]
shift = Tuple(Float64.(mc["shift"]))
kpts = pc.kmesh_frac(nk, nk, nkz; shift=shift)
Km = reduce(hcat, Vector.(kpts))
Nk = size(Km, 2)
say("\n== production mesh $(nk)×$(nk)×$(nkz), shift $(shift) ($Nk k-points, order of pc.kmesh_frac) ==")
t = @elapsed dist = Dict(name => nodal_distance(S, B, Km) for (name, S) in trees)
say(@sprintf("    distances for %d sets: %.1f s", length(trees), t))
zlayers = unique(round.(Km[3, :], digits=12))
dz = minimum(min(abs(z - 0.0), abs(z - 0.5), abs(z - 1.0)) for z in zlayers) * norm(B[:, 3])
say(@sprintf("    nearest mesh layer to a mirror plane: %.4f 1/Å = %.4f |b1|; in-plane spacing |b1|/%d = %.4f 1/Å", dz, dz / b1, nk, b1 / nk))

say("\n[D2] local band-pair gaps on the mesh")
pairs = [Tuple(p) for p in dc["gap_pairs"]]
gap = Dict(p => zeros(Nk) for p in pairs)
Emid = Dict(p => zeros(Nk) for p in pairs)
t = @elapsed Threads.@threads for i in 1:Nk
    E = eigvals_k(m, Km[:, i])
    for p in pairs
        gap[p][i] = E[p[2]] - E[p[1]]
        Emid[p][i] = (E[p[1]] + E[p[2]]) / 2 - EF
    end
end
say(@sprintf("    eigenvalues at %d k: %.1f s", Nk, t))
fam_pairs = Dict{String,Vector{Tuple{Int,Int}}}()
for f in families
    js = findall(==(f), P.family)
    fam_pairs[f] = unique(vcat([[(b, b + 1) for b in P.band_lo[j]:P.band_lo_max[j]] for j in js]...))
end
fam_pairs["H_rings"] = unique(vcat(fam_pairs["NL1"], fam_pairs["NL2"]))
for (i, _) in enumerate(shifts)
    fam_pairs["shiftedH_$i"] = fam_pairs["H_rings"]
end
fam_pairs["all"] = pairs; fam_pairs["enforced"] = pairs
for k in keys(fam_pairs)
    missingp = setdiff(fam_pairs[k], pairs)
    isempty(missingp) || error("family $k crosses pairs $missingp not in [distance].gap_pairs")
end
local_gap = Dict(name => [minimum(gap[p][i] for p in fam_pairs[name]) for i in 1:Nk] for (name, _) in trees)
say("    family → band pair(s) (local gap = minimum over them):")
for (name, _) in trees
    say("      $(rpad(name, 11)) ", join(["$(p[1]),$(p[2])" for p in fam_pairs[name]], "; "))
end

# ---------------------------------------------------------------- C. volume fraction vs r
r = Float64.(dc["r_over_b1"]) .* b1
say("\n[C] Fraction of k-points with d < r: production mesh (count) vs continuum ($(dc["n_continuum"]) uniform random k)")
kc = rand(MersenneTwister(17), 3, dc["n_continuum"])
t = @elapsed dcont = Dict(name => nodal_distance(S, B, kc) for (name, S) in trees)
say(@sprintf("    continuum distances: %.1f s", t))
mesh_count = Dict(name => [count(<(ri), dist[name]) for ri in r] for (name, _) in trees)
mesh_frac = Dict(name => mesh_count[name] ./ Nk for (name, _) in trees)
cont_frac = Dict(name => [count(<(ri), dcont[name]) / length(dcont[name]) for ri in r] for (name, _) in trees)
rmin = dc["r_min_b1"]
say("    r/|b1| " * join([@sprintf("%9.4f", x) for x in dc["r_over_b1"]]))
for (name, _) in trees
    say("    $(rpad(name, 11)) mesh count " * join([@sprintf("%9d", c) for c in mesh_count[name]]))
    say("    $(rpad("", 11)) mesh %    " * join([@sprintf("%9.4f", 100x) for x in mesh_frac[name]]))
    say("    $(rpad("", 11)) contin. % " * join([@sprintf("%9.4f", 100x) for x in cont_frac[name]]))
end
say(@sprintf("    D4: below r = %.3f |b1| = %.4f 1/Å the mesh is too coarse to resolve d; report F(r) only for r ≥ this.", rmin, rmin * b1))
say(@sprintf("    smallest d on the mesh: all %.4f 1/Å (%.4f |b1|), H_rings %.4f, NL3 %.4f",
             minimum(dist["all"]), minimum(dist["all"]) / b1, minimum(dist["H_rings"]), minimum(dist["NL3"])))

# ---------------------------------------------------------------- write
names_sets = first.(sets); names_ctrl = first.(controls)
h5open(joinpath(outdir, "distances.h5"), "w") do f
    a = attributes(f)
    a["description"] = "distance from the production k-mesh to the σ_h-protected nodal lines of PbTaSe2 (step 2), per family, " *
                       "with controls, local band-pair gaps and volume fractions vs r"
    a["config_toml"] = read(cfgfile, String)
    a["git_commit"] = gitcommit
    a["date"] = string(now())
    a["model"] = seed
    a["Efermi_eV"] = EF
    a["nodal_line_h5"] = h5in
    a["nodal_line_h5_git_commit"] = P.git
    a["nodal_line_h5_date"] = P.date
    a["blatt_invA"] = B
    a["b1_invA"] = b1
    a["grid_spacing_invA"] = h
    a["mesh"] = [nk, nk, nkz]
    a["mesh_shift"] = collect(shift)
    a["r_min_invA"] = rmin * b1
    a["conventions"] = "distances: 3D Cartesian, 1/Å, to the nearest point of the densified (and bridged) line set, periodic " *
                       "images included. mesh/k_frac is in the order of pc.kmesh_frac(nk, nk, nkz; shift) (k1 fastest). " *
                       "local_gap: E_{n+1} − E_n (eV) of the set's crossing band pair(s), minimum if several; band indices " *
                       "count from 1 in the sorted 28-band spectrum. pair_mid: (E_n + E_{n+1})/2 − E_F."
    f["mesh/k_frac"] = Km
    for (name, _) in trees
        grp = name in names_sets ? "distance" : "control"
        f["$grp/$name"] = dist[name]
        attributes(f["$grp/$name"])["band_pairs"] = join(["$(p[1]),$(p[2])" for p in fam_pairs[name]], ";")
        f["local_gap/$name"] = local_gap[name]
    end
    attributes(f["control"])["shiftedH_shifts_frac"] = reduce(hcat, shifts)
    attributes(f["control"])["shiftedH_min_sep_invA"] = sepmin
    attributes(f["control"])["shiftedH_required_min_sep_b1"] = dc["control_min_sep_b1"]
    attributes(f["control"])["description"] = "enforced: removed symmetry-enforced crossings (Γ–M, A–L, Γ, M, A, L); " *
                                              "shiftedH_i: H_rings (NL1 ∪ NL2) rigidly shifted by fractional vector i"
    for p in pairs
        f["gap/pair_$(p[1])_$(p[2])"] = gap[p]
        f["gap/pair_mid_$(p[1])_$(p[2])"] = Emid[p]
    end
    f["volume/r_invA"] = r
    f["volume/r_over_b1"] = Float64.(dc["r_over_b1"])
    for (name, _) in trees
        f["volume/mesh_count/$name"] = mesh_count[name]
        f["volume/mesh_fraction/$name"] = mesh_frac[name]
        f["volume/continuum_fraction/$name"] = cont_frac[name]
    end
    attributes(f["volume"])["n_continuum"] = dc["n_continuum"]
    for (name, K) in vcat(sets, controls[1:1])
        f["line_points/$name"] = K
    end
    for fam in keys(bridged)
        size(bridged[fam], 2) > 0 && (f["line_points_bridged/$fam"] = bridged[fam])
    end
    attributes(f["line_points"])["description"] = "fractional coordinates (3×N) of the densified line points of each set (bridges included)"
end
write(joinpath(outdir, "summary.txt"), String(take!(report)))
println("\nwrote $(outdir)")
