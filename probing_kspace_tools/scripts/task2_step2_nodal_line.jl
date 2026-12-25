# probing_kspace_tools: Task 2 (nodal line), step 2: find the σ_h-protected nodal lines.
#
#   (from the Photocurrents folder)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step2_nodal_line.jl [config.toml]
#
# Method: src/nodal_line.jl (sector-resolved zero contours of E⁺_a − E⁻_b on each mirror plane).
# Checks
#   A. hk_plane == hk
#   B. symmetry of the nodal set: C3, time reversal, σ_x, σ_y (in-plane mirrors) map it onto itself
#   C. the step-1 path crossings (not symmetry-enforced) lie on the lines
#   D. the plan's independent criterion (grid points with E_{n+1} − E_n < gap_flag) agrees
#   E. families (NL1, NL2, NL3, A_rings, M_arcs, other; src/nodal_families.jl), orbital character
#      of the two crossing bands, and comparison with Bian et al., Nat. Commun. 7, 10556 (2016)
#      (reference values in the [bian2016] section of the config)
# Outputs in probing_kspace_tools/<output.dir>/step2_nodal_line/:
#   nodal_line.h5 (points, lines, removed enforced points; parameters as attributes), summary.txt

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
include(joinpath(TOOLS, "src", "mirror.jl"))
include(joinpath(TOOLS, "src", "nodal_line.jl"))
include(joinpath(TOOLS, "src", "nodal_families.jl"))

cfgfile = length(ARGS) >= 1 ? ARGS[1] : joinpath(TOOLS, "configs", "task2_nodal_line.toml")
cfg = TOML.parsefile(cfgfile)
seed = normpath(joinpath(PCROOT, cfg["model"]["seedname"]))
EF = cfg["model"]["Efermi"]
nc = cfg["nodal"]
n, win = nc["grid"], nc["window"]
outdir = joinpath(TOOLS, cfg["output"]["dir"], "step2_nodal_line")
mkpath(outdir)
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end

report = IOBuffer()
say(args...) = (println(args...); println(report, args...))
say("# Task 2 step 2: nodal-line finder — $(now()), git $gitcommit")
say("# config: $cfgfile")
say("# model: $seed (trs = $(cfg["model"]["trs"])), E_F = $EF eV; grid $n×$n; window ±$win eV; threads $(Threads.nthreads())")

m = load_wannier_model(seed; trs=cfg["model"]["trs"])
tab = orbital_table(cfg["mirror"]["projections"]; spin_interleaved=cfg["mirror"]["spin_interleaved"])
U, _, _ = mirror_matrix(m, tab; center_tol=cfg["mirror"]["center_tol"])
B2 = m.blatt[1:2, 1:2]
h_cart = maximum(norm.(eachcol(B2))) / n          # grid spacing (1/Å)
b1 = norm(m.blatt[:, 1])
r_link = nc["link_radius"] * h_cart
say(@sprintf("# |b1| = %.4f 1/Å, grid spacing h = %.5f 1/Å = %.5f |b1|", b1, h_cart, h_cart / b1))

hs_points = Dict(0.0 => [("Γ", (0, 0)), ("M", (0.5, 0)), ("M", (0, 0.5)), ("M", (0.5, 0.5)), ("K", (1 / 3, 1 / 3)), ("K'", (2 / 3, 2 / 3))],
                 0.5 => [("A", (0, 0)), ("L", (0.5, 0)), ("L", (0, 0.5)), ("L", (0.5, 0.5)), ("H", (1 / 3, 1 / 3)), ("H'", (2 / 3, 2 / 3))])
trims(k3) = [p for (l, p) in hs_points[k3] if l in ("Γ", "M", "A", "L")]

# ---------------------------------------------------------------- find
pts = []          # kept nodal points, all planes
enf = []          # removed symmetry-enforced points
grids = Dict{Float64,Any}()
psd = Dict{Float64,Any}()      # mirror-sector Hamiltonians per plane (for the orbital character)
for k3 in nc["planes"]
    ps = plane_sectors(m, U, k3)
    psd[k3] = ps
    rng = MersenneTwister(7)
    errA = maximum(opnorm(Matrix(hk_plane(ps.p, k[1], k[2])) - Matrix(hk(m, (k[1], k[2], k3)))) for k in [rand(rng, 2) for _ in 1:20])
    say("\n== plane k3 = $k3 ==")
    say(@sprintf("[A] max ‖hk_plane − hk‖₂ = %.1e eV  %s", errA, errA < 1e-10 ? "PASS" : "FAIL"))
    t = @elapsed E1, E2 = scan_plane(ps, n)
    say(@sprintf("    grid scan: %.1f s", t))
    t = @elapsed cr = find_crossings(ps, E1, E2, EF, win; refine_tol=nc["refine_tol"])
    good = filter(c -> c.residual < nc["keep_tol"] && abs(c.E - EF) <= win, cr)
    nodal = filter(c -> c.pairmax >= nc["enforced_tol"], good)
    forced = filter(c -> c.pairmax < nc["enforced_tol"], good)
    say(@sprintf("    %d sign-change edges → %d refined points with |f| < %.0e eV in E_F ± %.1f eV (%.1f s)",
                 length(cr), length(good), nc["keep_tol"], win, t))
    say("    removed as symmetry-enforced (all sector pairs within $(nc["enforced_tol"]) eV): $(length(forced))")
    say("    kept as σ_h-protected crossings: $(length(nodal))")
    append!(pts, nodal)
    append!(enf, forced)
    grids[k3] = (E1=E1, E2=E2)
end

# ---------------------------------------------------------------- lines
lines = []
line_of = zeros(Int, length(pts))
order_in_line = zeros(Int, length(pts))
s_in_line = zeros(length(pts))
for k3 in nc["planes"], (a, b) in sort(unique([(p.a, p.b) for p in pts if p.k[3] == k3]))
    idx = [i for (i, p) in enumerate(pts) if p.k[3] == k3 && (p.a, p.b) == (a, b)]
    K = reduce(hcat, [Vector(pts[i].k) for i in idx])
    comp = link_components(m.blatt, K, r_link)
    for c in 1:maximum(comp)
        sub = idx[comp .== c]
        Ks = reduce(hcat, [Vector(pts[i].k) for i in sub])
        ord, s, closed = order_line(m.blatt, Ks, r_link)
        id = length(lines) + 1
        for (pos, o) in enumerate(ord)
            line_of[sub[o]] = id; order_in_line[sub[o]] = pos; s_in_line[sub[o]] = s[pos]
        end
        Es = [pts[i].E - EF for i in sub]
        dmean = [(l, sum(mindist(m.blatt, pts[i].k, (q[1], q[2])) for i in sub) / length(sub)) for (l, q) in hs_points[k3]]
        near = argmin(last, dmean)
        bl = [pts[i].band_lo for i in sub]
        # why an open line ends: at the energy window edge, or where it meets a removed symmetry-enforced line
        ends = ""
        if !closed
            reasons = String[]
            for e in (sub[ord[1]], sub[ord[end]])
                if abs(pts[e].E - EF) > win - 0.01
                    push!(reasons, "window")
                elseif any(q -> q.k[3] == k3 && mindist(m.blatt, q.k, pts[e].k) < 3h_cart, enf)
                    push!(reasons, "enforced")
                else
                    push!(reasons, "?")
                end
            end
            ends = join(reasons, "/")
        end
        push!(lines, (id=id, k3=k3, a=a, b=b, npts=length(sub), Emin=minimum(Es), Emax=maximum(Es), length=s[end],
                      closed=closed, ends=ends, near=near[1], dnear=near[2],
                      band_lo=minimum(bl), band_lo_max=maximum(bl)))
    end
end
# default for dist_to_nodal_line: the closed rings on k_z = π/c around H and H′ (= −H, time-reversal partner)
is_default = [l.k3 == 0.5 && l.closed && l.near in ("H", "H'") for l in lines]
say("\n== lines (sector bands a, b; full-spectrum crossing bands n, n+1; near = closest high-symmetry point) ==")
say("  id  plane   a  b   n,n+1     npts  E−E_F min…max (eV)   length (1/Å)  closed / ends at     near (mean dist 1/Å)  default")
for l in lines
    say(@sprintf("  %2d  %-6s %2d %2d   %s  %6d   %+.3f … %+.3f      %7.4f      %-19s %-3s (%.3f)          %s",
                 l.id, l.k3 == 0 ? "kz=0" : "kz=π/c", l.a, l.b,
                 rpad(l.band_lo == l.band_lo_max ? "$(l.band_lo),$(l.band_lo+1)" : "$(l.band_lo)…$(l.band_lo_max)", 7),
                 l.npts, l.Emin, l.Emax, l.length, l.closed ? "closed" : "open: " * l.ends, l.near, l.dnear,
                 is_default[l.id] ? "yes" : ""))
end
say("  (open lines end at the E_F ± window edge, or where they meet a symmetry-enforced line, whose points are removed)")

# ---------------------------------------------------------------- B. symmetry
say("\n[B] Symmetry of the nodal set (distance from each transformed point to the set, in units of h;")
say("    points within 5 meV of the window edge are left out: their partners can fall just outside the window):")
c3 = [cos(2π / 3) -sin(2π / 3); sin(2π / 3) cos(2π / 3)]
ops = [("C3", c3), ("time reversal", -Matrix(1.0I, 2, 2)), ("σ_x (x→−x)", [-1.0 0; 0 1]), ("σ_y (y→−y)", [1.0 0; 0 -1])]
for k3 in nc["planes"]
    K = reduce(hcat, [Vector(p.k) for p in pts if p.k[3] == k3])
    isempty(K) && continue
    inner = [abs(p.E - EF) < win - 0.005 for p in pts if p.k[3] == k3]
    X, Ximg = periodic_images(m.blatt, K)
    tree = KDTree(Ximg)
    for (name, R) in ops
        Y = B2 * mod.(B2 \ (R * X[:, inner]), 1.0)
        d = nn(tree, Y)[2] ./ h_cart
        say(@sprintf("    k3 = %.1f  %-15s max %.2f   99%% %.2f   median %.3f", k3, name, maximum(d), sort(d)[ceil(Int, 0.99 * end)], sort(d)[end÷2]))
    end
end

# ---------------------------------------------------------------- C. path crossings from step 1
say("\n[C] Step-1 path crossings (not on Γ–M / A–L, not at Γ, M, A, L): distance to the nearest nodal point")
pcfile = joinpath(TOOLS, cfg["output"]["dir"], "step1_mirror_check", "path_crossings.dat")
if isfile(pcfile)
    for l in readlines(pcfile)
        startswith(l, "#") && continue
        f = split(l, '\t')
        k3 = parse(Float64, f[1]); seg = f[3]; q = (parse(Float64, f[4]), parse(Float64, f[5])); E = parse(Float64, f[6])
        (seg in ("Γ–M", "A–L") || minimum(mindist(m.blatt, q, t) for t in trims(k3)) < 0.05) && continue
        d = minimum((mindist(m.blatt, p.k, q) for p in pts if p.k[3] == k3); init=Inf)
        say(@sprintf("    k3 = %.1f  %-5s E−E_F = %+.3f eV   d = %.2f h  %s", k3, seg, E, d / h_cart, d < 2h_cart ? "PASS" : "CHECK"))
    end
else
    say("    (step-1 file not found: $pcfile)")
end

# ---------------------------------------------------------------- D. independent gap criterion
say("\n[D] Plan's criterion: grid points where consecutive bands (both in E_F ± $win eV) are closer than $(nc["gap_flag"]) eV")
for k3 in nc["planes"]
    E1, E2 = grids[k3].E1, grids[k3].E2
    flagged = Vector{Float64}[]
    for j in 1:n, i in 1:n
        pairmax = maximum(abs.(E1[:, i, j] .- E2[:, i, j]))
        pairmax < nc["enforced_tol"] && continue                 # symmetry-enforced, as above
        Eall = sort(vcat(E1[:, i, j], E2[:, i, j])) .- EF
        any(abs(Eall[q]) <= win && abs(Eall[q+1]) <= win && Eall[q+1] - Eall[q] < nc["gap_flag"] for q in 1:length(Eall)-1) &&
            push!(flagged, [(i - 1) / n, (j - 1) / n])
    end
    Kl = [Vector(p.k) for p in pts if p.k[3] == k3]
    El = [Vector(p.k) for p in enf if p.k[3] == k3]
    if isempty(flagged) || isempty(Kl)
        say("    k3 = $k3: $(length(flagged)) flagged grid points, $(length(Kl)) nodal points (no comparison)")
        continue
    end
    K = reduce(hcat, Kl); F = reduce(hcat, flagged)
    _, Kimg = periodic_images(m.blatt, K); _, Fimg = periodic_images(m.blatt, F)
    dF = nn(KDTree(Kimg), B2 * F)[2] ./ h_cart              # flagged grid point → nearest nodal point
    dK = nn(KDTree(Fimg), B2 * K[1:2, :])[2] ./ h_cart      # nodal point → nearest flagged grid point
    far = dF .>= 3
    nearenf = 0; nearenf10 = 0
    if any(far) && !isempty(El)
        _, Eimg = periodic_images(m.blatt, reduce(hcat, El))
        dE = nn(KDTree(Eimg), B2 * F[:, far])[2] ./ h_cart
        nearenf = count(<(3), dE); nearenf10 = count(<(10), dE)
    end
    say(@sprintf("    k3 = %.1f: %d flagged grid points; %.1f%% within 3h of a nodal point; of the other %d, %d (%d) are within 3h (10h) of a removed symmetry-enforced point",
                 k3, size(F, 2), 100 * count(.!far) / length(dF), count(far), nearenf, nearenf10))
    say(@sprintf("              %.1f%% of nodal points have a flagged grid point within 2h (the rest: steep crossings, gap > %.3f eV at the nearest grid points)",
                 100 * count(<(2), dK) / length(dK), nc["gap_flag"]))
end

# ---------------------------------------------------------------- E. families, orbital character, Bian et al.
say("\n[E] Families, orbital character of the crossing bands, and comparison with Bian et al. (2016)")
Emean = [sum(pts[i].E - EF for i in findall(==(l.id), line_of)) / l.npts for l in lines]
family = assign_families(lines, Emean)
ng = length(ORBITAL_GROUPS)
char_a = zeros(length(lines), ng); char_b = zeros(length(lines), ng)
for l in lines
    sub = findall(==(l.id), line_of)
    sub = sub[sortperm(order_in_line[sub])]
    Ks = reduce(hcat, [Vector(pts[i].k) for i in sub])
    char_a[l.id, :], char_b[l.id, :] = line_character(psd[l.k3], tab, Ks, l.a, l.b)
end
top2(w) = join([@sprintf("%s %.2f", ORBITAL_GROUPS[g], w[g]) for g in sortperm(w, rev=true)[1:2]], ", ")
say("  id  plane   family   n,n+1   ⟨E−E_F⟩ (eV)   sector λ1 band (top 2 groups)          sector λ2 band (top 2 groups)")
for l in lines
    say(@sprintf("  %2d  %-6s  %-8s %2d,%-2d   %+.3f        %-38s %s", l.id, l.k3 == 0 ? "kz=0" : "kz=π/c", family[l.id],
                 l.band_lo, l.band_lo + 1, Emean[l.id], top2(char_a[l.id, :]), top2(char_b[l.id, :])))
end

# where each ring cuts the high-symmetry segments from its centre (the bulk images of Bian's surface cuts
# from K̄: K̄–Γ̄ → H–A / K–Γ, K̄–M̄ → H–L / K–M). Segment end = nearest periodic image.
function nearest_image(P, Q)
    best = (Inf, Q)
    for s1 in -1:1, s2 in -1:1
        q = (Q[1] + s1, Q[2] + s2)
        d = norm(B2 * [q[1] - P[1], q[2] - P[2]])
        d < best[1] && (best = (d, q))
    end
    return best[2]
end
hsfrac(k3, lab) = first(q for (l, q) in hs_points[k3] if l == lab)
segs = Dict("H" => [("H–A", "A"), ("H–L", "L")], "H'" => [("H′–A", "A"), ("H′–L", "L")],
            "K" => [("K–Γ", "Γ"), ("K–M", "M")], "K'" => [("K′–Γ", "Γ"), ("K′–M", "M")])
bian = cfg["bian2016"]
cut_tol = bian["cut_tol"] * h_cart
cut_rows = []        # (line id, family, segment, t, E − E_F)
for l in lines
    haskey(segs, l.near) && l.closed || continue
    sub = findall(==(l.id), line_of)
    Ks = reduce(hcat, [Vector(pts[i].k) for i in sub]); Es = [pts[i].E - EF for i in sub]
    P = hsfrac(l.k3, l.near)
    for (sname, lab) in segs[l.near]
        Q = nearest_image(P, hsfrac(l.k3, lab))
        for c in segment_crossings(m.blatt, Ks, Es, P, Q; tol=cut_tol)
            push!(cut_rows, (id=l.id, family=family[l.id], seg=sname, t=c[1], E=c[2],
                             dk=c[1] * norm(B2 * [Q[1] - P[1], Q[2] - P[2]])))
        end
    end
end
say("\n  Cuts of the closed rings with the segments from their centre (t: fraction of the segment, dk: distance from the centre):")
for r in cut_rows
    say(@sprintf("    line %2d  %-4s  %-5s  t = %.3f  dk = %.3f 1/Å   E − E_F = %+.3f eV", r.id, r.family, r.seg, r.t, r.dk, r.E))
end

ipb = findfirst(==("Pb px/py"), ORBITAL_GROUPS); ita = findfirst(==("Ta dxy/dx2-y2"), ORBITAL_GROUPS)
pbta(wa, wb) = (argmax(wa) == ipb && argmax(wb) == ita) || (argmax(wa) == ita && argmax(wb) == ipb)
say("\n  Comparison with $(bian["reference"]) (reference values: config [bian2016], verified against the paper):")
say("    Bian line  plane   centre  E_Bian   ours: lines        ⟨E−E_F⟩   range             cuts (eV)                     ΔE = cut − E_Bian   Pb px/py × Ta dxy/dx²−y² ?")
bian_rows = []
for bl in bian["lines"]
    ids = [l.id for l in lines if family[l.id] == bl["name"]]
    if isempty(ids)
        say(@sprintf("    %-9s  %-6s  %-6s  %+.3f   NOT FOUND", bl["name"], bl["plane"] == 0 ? "kz=0" : "kz=π/c", bl["centre"], bl["E_eV"]))
        push!(bian_rows, (name=bl["name"], E_bian=bl["E_eV"], found=false, ids=Int[], Emean=NaN, Emin=NaN, Emax=NaN,
                          cutmin=NaN, cutmax=NaN, pbta=false))
        continue
    end
    cuts = [r.E for r in cut_rows if r.id in ids]
    cmin, cmax = isempty(cuts) ? (NaN, NaN) : extrema(cuts)
    Em = sum(Emean[i] * lines[i].npts for i in ids) / sum(lines[i].npts for i in ids)
    orb = all(pbta(char_a[i, :], char_b[i, :]) for i in ids)
    say(@sprintf("    %-9s  %-6s  %-6s  %+.3f   %-17s  %+.3f    %+.3f … %+.3f    %+.3f … %+.3f            %+.3f … %+.3f        %s",
                 bl["name"], bl["plane"] == 0 ? "kz=0" : "kz=π/c", bl["centre"], bl["E_eV"], join(ids, ","), Em,
                 minimum(lines[i].Emin for i in ids), maximum(lines[i].Emax for i in ids),
                 cmin, cmax, cmin - bl["E_eV"], cmax - bl["E_eV"], orb ? "yes" : "no"))
    push!(bian_rows, (name=bl["name"], E_bian=bl["E_eV"], found=true, ids=ids, Emean=Em,
                      Emin=minimum(lines[i].Emin for i in ids), Emax=maximum(lines[i].Emax for i in ids),
                      cutmin=cmin, cutmax=cmax, pbta=orb))
end
extra = sort(unique(f for f in family if !(f in [bl["name"] for bl in bian["lines"]])))
say("    Families of this model without a counterpart in Bian et al.: ", join(extra, ", "))
say("    (Bian list three nodal lines; lines farther from E_F, or between two Pb-p bands, are not discussed there.)")

# ---------------------------------------------------------------- write
Kf = reduce(hcat, [Vector(p.k) for p in pts])
h5open(joinpath(outdir, "nodal_line.h5"), "w") do f
    a = attributes(f)
    a["description"] = "σ_h-protected band crossings of the PbTaSe2 Wannier model on the mirror planes k3 = 0, ½"
    a["config_toml"] = read(cfgfile, String)
    a["git_commit"] = gitcommit
    a["date"] = string(now())
    a["model"] = seed
    a["trs"] = Int(cfg["model"]["trs"])
    a["Efermi_eV"] = EF
    a["grid"] = n
    a["blatt_invA"] = m.blatt                      # reciprocal vectors as columns (h5py: rows)
    a["grid_spacing_invA"] = h_cart
    a["b1_invA"] = b1
    a["window_eV"] = win
    a["keep_tol_eV"] = nc["keep_tol"]
    a["enforced_tol_eV"] = nc["enforced_tol"]
    a["link_radius_invA"] = r_link
    a["conventions"] = "k_frac: fractional coordinates of blatt (columns = reciprocal vectors, 1/Å); k_cart = blatt*k_frac " *
                       "(not folded into the hexagonal BZ). sector_band_a/b: index of the crossing band in mirror sector " *
                       "λ1/λ2 (sorted); band_lo: lower crossing band in the full sorted spectrum (crossing is band_lo, band_lo+1)."
    g = create_group(f, "points")
    g["k_frac"] = Kf
    g["k_cart"] = m.blatt * Kf
    g["E_minus_EF"] = [p.E - EF for p in pts]
    g["line_id"] = line_of
    g["order_in_line"] = order_in_line
    g["s_along_line_invA"] = s_in_line
    g["sector_band_a"] = [p.a for p in pts]
    g["sector_band_b"] = [p.b for p in pts]
    g["band_lo"] = [p.band_lo for p in pts]
    g["residual_eV"] = [p.residual for p in pts]
    g["plane_k3"] = [p.k[3] for p in pts]
    L = create_group(f, "lines")
    for key in (:id, :k3, :a, :b, :npts, :Emin, :Emax, :length, :band_lo, :band_lo_max, :dnear)
        L[String(key)] = [getfield(l, key) for l in lines]
    end
    L["closed"] = Int[l.closed for l in lines]
    L["ends"] = String[l.ends for l in lines]
    L["near"] = String[l.near for l in lines]
    L["is_default"] = Int.(is_default)
    L["family"] = family
    L["E_mean"] = Emean
    L["orbital_char_a"] = char_a          # [line, group] (h5py: [group, line] → transpose); sector λ1 band
    L["orbital_char_b"] = char_b          # sector λ2 band
    attributes(L)["orbital_groups"] = ORBITAL_GROUPS
    attributes(L)["family"] = "NL1/NL2: closed rings on k_z=π/c around H/H′ ranked by mean energy; NL3: closed ring on " *
                              "k_z=0 around K/K′; A_rings: k_z=π/c lines ending on enforced A–L lines; M_arcs: open " *
                              "window-clipped k_z=0 lines near M; other: the rest (src/nodal_families.jl)"
    C = create_group(f, "cuts")
    C["line_id"] = Int[r.id for r in cut_rows]
    C["family"] = String[r.family for r in cut_rows]
    C["segment"] = String[r.seg for r in cut_rows]
    C["t"] = Float64[r.t for r in cut_rows]
    C["dk_invA"] = Float64[r.dk for r in cut_rows]
    C["E_minus_EF"] = Float64[r.E for r in cut_rows]
    attributes(C)["description"] = "where the closed rings cut the straight segments from their centre (H–A, H–L, K–Γ, K–M); " *
                                   "t: fraction of the segment; tolerance $(bian["cut_tol"]) h"
    Bg = create_group(f, "bian2016")
    attributes(Bg)["reference"] = bian["reference"]
    attributes(Bg)["orbitals"] = bian["orbitals"]
    attributes(Bg)["note"] = "reference values from the paper (Fig. 5 and text), verified by the user 2026-12-13"
    Bg["name"] = String[r.name for r in bian_rows]
    Bg["E_bian_eV"] = Float64[r.E_bian for r in bian_rows]
    Bg["plane_k3"] = Float64[bl["plane"] for bl in bian["lines"]]
    Bg["centre"] = String[bl["centre"] for bl in bian["lines"]]
    Bg["found"] = Int[r.found for r in bian_rows]
    Bg["our_line_ids"] = String[join(r.ids, ",") for r in bian_rows]
    Bg["our_E_mean"] = Float64[r.Emean for r in bian_rows]
    Bg["our_E_min"] = Float64[r.Emin for r in bian_rows]
    Bg["our_E_max"] = Float64[r.Emax for r in bian_rows]
    Bg["our_cut_E_min"] = Float64[r.cutmin for r in bian_rows]
    Bg["our_cut_E_max"] = Float64[r.cutmax for r in bian_rows]
    Bg["orbital_match_PbTa"] = Int[r.pbta for r in bian_rows]
    attributes(L)["is_default"] = "default selection for dist_to_nodal_line: closed lines on k_z = π/c around H or H′"
    if !isempty(enf)
        Ke = reduce(hcat, [Vector(p.k) for p in enf])
        e = create_group(f, "enforced_removed")
        e["k_frac"] = Ke
        e["k_cart"] = m.blatt * Ke
        e["E_minus_EF"] = [p.E - EF for p in enf]
    end
end
write(joinpath(outdir, "summary.txt"), String(take!(report)))
println("\nwrote $(outdir)")
