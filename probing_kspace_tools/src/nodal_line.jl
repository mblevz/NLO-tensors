"""
probing_kspace_tools/src/nodal_line.jl: find the σ_h-protected nodal lines on the mirror planes.

Needs hk_eigen.jl and mirror.jl (include those first) and NearestNeighbors.

Method
------
On a mirror plane (k3 = 0 or ½), H(k) splits into two mirror sectors (λ = ±i, 14 bands each)
with a k-independent basis Q±. Bands of the SAME sector repel, so a protected crossing is a
zero of the smooth function f_ab(k) = E⁺_a(k) − E⁻_b(k) (sorted sector bands a, b). Its zero
set is a curve, the nodal line. Steps:
  1. evaluate both sector spectra on an n × n grid of the plane (fractional k1, k2 ∈ [0,1));
  2. on every grid edge where f_ab changes sign and the crossing energy is within E_F ± window,
     find the zero along the edge (Illinois / regula falsi) → points with |f_ab| < keep_tol;
  3. drop symmetry-enforced points: where ALL pairs (E⁺_c, E⁻_c) agree to < enforced_tol
     (Γ–M and A–L lines, Γ, M, A, L), every band has an opposite-sector partner by symmetry;
  4. group points into lines: same plane and (a, b), linked if closer than link_radius
     grid spacings (Cartesian, minimum image); order the points along each line.
"""

using NearestNeighbors

# ---------------------------------------------------------------------------
# H(k) on a plane of fixed k3: the R3 sum is done once
# ---------------------------------------------------------------------------
struct PlaneH
    k3::Float64
    NW::Int
    R12::Matrix{Float64}          # n12 × 2, integer (R1, R2)
    HR12::Matrix{ComplexF64}      # NW² × n12, Σ_{R3} H_R e^{2πi k3 R3}
    H0::Matrix{ComplexF64}        # R = 0 term
    wcdiff::Matrix{Float64}       # NW² × 3
    blatt::Matrix{Float64}        # reciprocal vectors as columns
end

function plane_hamiltonian(m, k3)
    h = m.h
    NW = m.nw
    Rf = round.(Int, inv(m.alatt) * transpose(h.aRmat))            # 3 × nR (half set)
    @assert maximum(abs.(m.alatt * Rf - transpose(h.aRmat))) < 1e-6
    keys = unique([(Rf[1, r], Rf[2, r]) for r in axes(Rf, 2)])
    pos = Dict(kk => i for (i, kk) in enumerate(keys))
    HR12 = zeros(ComplexF64, NW * NW, length(keys))
    for r in axes(Rf, 2)
        HR12[:, pos[(Rf[1, r], Rf[2, r])]] .+= view(h.HR, :, r) .* cispi(2 * k3 * Rf[3, r])
    end
    R12 = Float64[kk[i] for kk in keys, i in 1:2]
    return PlaneH(Float64(k3), NW, R12, HR12, Matrix(h.HR_zeroidx), Matrix(h.wcdiff), Matrix(h.blatt))
end

"H(k) at fractional (k1, k2, p.k3); equal to hk(m, k). Thread safe."
function hk_plane(p::PlaneH, k1, k2)
    ph = cispi.(2 .* (k1 .* view(p.R12, :, 1) .+ k2 .* view(p.R12, :, 2)))
    M = reshape(p.HR12 * ph, p.NW, p.NW)
    H0 = M + M' + p.H0
    bk = p.blatt * SVector(k1, k2, p.k3)
    pw = cis.(reshape(p.wcdiff * bk, p.NW, p.NW))
    return Hermitian(pw .* H0)
end

struct PlaneSectors
    p::PlaneH
    Q1::Matrix{ComplexF64}
    Q2::Matrix{ComplexF64}
    λ1::ComplexF64
    λ2::ComplexF64
end

function plane_sectors(m, U, k3)
    Q1, Q2, λ1, λ2, _ = mirror_sectors(mirror_operator(m, U, k3))
    return PlaneSectors(plane_hamiltonian(m, k3), Q1, Q2, λ1, λ2)
end

"Sorted eigenvalues of each mirror sector at fractional (k1, k2) on the plane."
function sector_spectra(ps::PlaneSectors, k1, k2)
    H = Matrix(hk_plane(ps.p, k1, k2))
    return eigvals(Hermitian(ps.Q1' * H * ps.Q1)), eigvals(Hermitian(ps.Q2' * H * ps.Q2))
end

# ---------------------------------------------------------------------------
# 1. grid
# ---------------------------------------------------------------------------
"E1[a, i, j], E2[b, i, j] at k = ((i−1)/n, (j−1)/n). Threaded."
function scan_plane(ps::PlaneSectors, n)
    E1 = zeros(size(ps.Q1, 2), n, n)
    E2 = zeros(size(ps.Q2, 2), n, n)
    Threads.@threads for idx in 1:n*n
        i = (idx - 1) % n + 1
        j = (idx - 1) ÷ n + 1
        e1, e2 = sector_spectra(ps, (i - 1) / n, (j - 1) / n)
        E1[:, i, j] = e1
        E2[:, i, j] = e2
    end
    return E1, E2
end

# ---------------------------------------------------------------------------
# 2. sign changes on grid edges, refined
# ---------------------------------------------------------------------------
"Grid edges (a, b, i, j, dir) where f_ab changes sign with crossing energy in EF ± (window + margin)."
function contour_candidates(E1, E2, EF, window; margin=0.05)
    nb1, n, _ = size(E1)
    nb2 = size(E2, 1)
    cands = NTuple{5,Int}[]
    lo, hi = EF - window - margin, EF + window + margin
    for j in 1:n, i in 1:n, dir in 1:2
        i2 = dir == 1 ? mod1(i + 1, n) : i
        j2 = dir == 2 ? mod1(j + 1, n) : j
        for a in 1:nb1
            ea0 = E1[a, i, j]; ea1 = E1[a, i2, j2]
            (min(ea0, ea1) > hi || max(ea0, ea1) < lo) && continue
            for b in 1:nb2
                f0 = ea0 - E2[b, i, j]
                f1 = ea1 - E2[b, i2, j2]
                (f0 == 0 || signbit(f0) != signbit(f1)) || continue
                t = f0 / (f0 - f1)
                E = ea0 + t * (ea1 - ea0)
                lo <= E <= hi || continue
                push!(cands, (a, b, i, j, dir))
            end
        end
    end
    return cands
end

"Zero of f_ab along k0 + t·dk, t ∈ [0,1] (Illinois). Returns (t, f, E1, E2)."
function refine_crossing(ps, a, b, k0, dk; tol=1e-6, maxit=60)
    f(t) = (e = sector_spectra(ps, k0[1] + t * dk[1], k0[2] + t * dk[2]); (e[1][a] - e[2][b], e))
    lo, hi = 0.0, 1.0
    flo, elo = f(lo)
    fhi, ehi = f(hi)
    iszero(flo) && return lo, flo, elo...
    iszero(fhi) && return hi, fhi, ehi...
    t, ft, et = lo, flo, elo
    side = 0
    for _ in 1:maxit
        t = (lo * fhi - hi * flo) / (fhi - flo)
        ft, et = f(t)
        abs(ft) < tol && break
        if signbit(ft) == signbit(flo)
            lo, flo = t, ft
            side == -1 && (fhi /= 2)
            side = -1
        else
            hi, fhi = t, ft
            side == 1 && (flo /= 2)
            side = 1
        end
        hi - lo < 1e-13 && break
    end
    return t, ft, et...
end

"""
    find_crossings(ps, E1, E2, EF, window; refine_tol) -> Vector of NamedTuples

One refined point per candidate edge: k (fractional), E (eV, absolute), a, b, residual |f|,
pairmax = max_c |E⁺_c − E⁻_c| (small ⇒ symmetry-enforced), band_lo (index of the lower of the
two crossing bands in the full 28-band spectrum).
"""
function find_crossings(ps, E1, E2, EF, window; refine_tol=1e-6)
    n = size(E1, 2)
    cands = contour_candidates(E1, E2, EF, window)
    T = NamedTuple{(:k, :E, :a, :b, :residual, :pairmax, :band_lo),
                   Tuple{SVector{3,Float64},Float64,Int,Int,Float64,Float64,Int}}
    out = Vector{T}(undef, length(cands))
    Threads.@threads for c in eachindex(cands)
        a, b, i, j, dir = cands[c]
        k0 = ((i - 1) / n, (j - 1) / n)
        dk = dir == 1 ? (1 / n, 0.0) : (0.0, 1 / n)
        t, ft, e1, e2 = refine_crossing(ps, a, b, k0, dk; tol=refine_tol)
        E = (e1[a] + e2[b]) / 2
        Eall = sort!(vcat(e1, e2))
        band_lo = count(<(E - 10 * abs(ft) - 1e-7), Eall) + 1
        out[c] = (k=SVector(mod(k0[1] + t * dk[1], 1.0), mod(k0[2] + t * dk[2], 1.0), ps.p.k3),
                  E=E, a=a, b=b, residual=abs(ft), pairmax=maximum(abs.(e1 .- e2)), band_lo=band_lo)
    end
    return out
end

# ---------------------------------------------------------------------------
# 3–4. lines
# ---------------------------------------------------------------------------
"In-plane Cartesian coordinates (2 × N) of fractional points, plus 8 periodic images (2 × 9N)."
function periodic_images(blatt, kfrac)
    B = blatt[1:2, 1:2]
    X = B * kfrac[1:2, :]
    imgs = [X .+ B * [s1, s2] for s1 in -1:1, s2 in -1:1]
    return X, reduce(hcat, vec(imgs))
end

"Minimum-image in-plane Cartesian distance between fractional points (same plane)."
function mindist(blatt, k, q)
    B = blatt[1:2, 1:2]
    d = [k[1] - q[1], k[2] - q[2]]
    d .-= round.(d)
    return minimum(norm(B * (d .+ [s1, s2])) for s1 in -1:1, s2 in -1:1)
end

"Group points (indices `idx` into kfrac) into connected components; link radius r (1/Å)."
function link_components(blatt, kfrac, r)
    N = size(kfrac, 2)
    X, Ximg = periodic_images(blatt, kfrac)
    tree = KDTree(Ximg)
    parent = collect(1:N)
    find(x) = (while parent[x] != x; parent[x] = parent[parent[x]]; x = parent[x]; end; x)
    for i in 1:N
        for jimg in inrange(tree, X[:, i], r)
            j = (jimg - 1) % N + 1
            ri, rj = find(i), find(j)
            ri != rj && (parent[ri] = rj)
        end
    end
    roots = [find(i) for i in 1:N]
    labels = Dict(rt => c for (c, rt) in enumerate(unique(roots)))
    return [labels[rt] for rt in roots]
end

"Greedy nearest-neighbour ordering of the points of one line; returns (order, s, closed)."
function order_line(blatt, kfrac, r)
    N = size(kfrac, 2)
    N == 1 && return [1], [0.0], false
    D = [mindist(blatt, kfrac[:, i], kfrac[:, j]) for i in 1:N, j in 1:N]
    # start at an end of an open line: the point farthest from point 1, then farthest from that
    s0 = argmax(D[1, :]); s0 = argmax(D[s0, :])
    order = [s0]; seen = falses(N); seen[s0] = true
    for _ in 2:N
        cur = order[end]
        nxt = 0; best = Inf
        for j in 1:N
            (!seen[j] && D[cur, j] < best) && (best = D[cur, j]; nxt = j)
        end
        push!(order, nxt); seen[nxt] = true
    end
    s = [0.0; cumsum([D[order[i], order[i+1]] for i in 1:N-1])]
    closed = N > 3 && D[order[end], order[1]] < r
    return order, s, closed
end
