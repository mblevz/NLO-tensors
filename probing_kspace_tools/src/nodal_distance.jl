"""
probing_kspace_tools/src/nodal_distance.jl: distance d(k) from any k-point to a set of nodal lines
(the plan's dist_to_nodal_line), with a KD-tree over periodic images.

Needs NearestNeighbors and LinearAlgebra. Not part of the Photocurrents module.

Conventions
  * k in fractional coordinates of blatt (columns = reciprocal vectors b1, b2, b3, 1/Å);
    Cartesian k = blatt * k_frac. Distances are true 3D Cartesian distances in 1/Å.
  * Nodal points lie on the planes k3 = 0 and k3 = ½, wrapped into [0, 1)².
  * The KD-tree holds images shifted by n1, n2 ∈ -nimg:nimg and n3 ∈ -1:1, so a query in
    [0, 1)³ finds its nearest periodic image. The brute-force test (`brute_dist`, which searches
    -2:2 around the rounded difference in every direction) checks that this is enough.
"""

"Minimum-image fractional difference q − p (each component in [−½, ½))."
minimage(q, p) = (d = q .- p; d .- round.(d))

"""
    densify_line(blatt, K, closed; maxstep, maxjump) -> (Kd, njump)

Insert points along the ordered line K (3×N, fractional) so consecutive points are at most
`maxstep` apart (1/Å), using straight minimum-image segments. Consecutive points farther apart
than `maxjump` are not joined (counted in `njump`): they are gaps in the greedy ordering.
A closed line is also joined from its last point back to its first.
"""
function densify_line(blatt, K, closed; maxstep, maxjump)
    N = size(K, 2)
    out = Vector{Vector{Float64}}()
    njump = 0
    last = closed ? N : N - 1
    for i in 1:N
        p = K[:, i]
        push!(out, mod.(p, 1.0))
        i > last && continue
        q = K[:, i == N ? 1 : i + 1]
        d = minimage(q, p)
        L = norm(blatt * d)
        if L > maxjump
            njump += 1
            continue
        end
        ns = ceil(Int, L / maxstep)
        for s in 1:ns-1
            push!(out, mod.(p .+ (s / ns) .* d, 1.0))
        end
    end
    return reduce(hcat, out), njump
end

"""
    bridge_segments(blatt, ends; maxlen, maxstep) -> (Kb, lengths)

`ends`: fractional end points (3-vectors) of open lines that stop at a removed symmetry-enforced
line. Joins mutual-nearest pairs of ends that are closer than `maxlen` (1/Å) with straight
densified segments. Returns the inserted points (3×M, endpoints excluded), the bridge lengths, and
for each end left unpaired the distance to its nearest other end.
"""
function bridge_segments(blatt, ends; maxlen, maxstep)
    n = length(ends)
    D = [i == j ? Inf : norm(blatt * minimage(ends[j], ends[i])) for i in 1:n, j in 1:n]
    pts = Vector{Vector{Float64}}(); lens = Float64[]
    paired = falses(n)
    for i in 1:n
        j = argmin(D[i, :])
        (j > i && argmin(D[j, :]) == i && D[i, j] < maxlen) || continue
        d = minimage(ends[j], ends[i])
        ns = ceil(Int, D[i, j] / maxstep)
        for s in 1:ns-1
            push!(pts, mod.(ends[i] .+ (s / ns) .* d, 1.0))
        end
        push!(lens, D[i, j])
        paired[i] = paired[j] = true
    end
    unpaired = [minimum(D[i, :]) for i in 1:n if !paired[i]]
    return isempty(pts) ? zeros(3, 0) : reduce(hcat, pts), lens, unpaired
end

struct NodalSet
    kfrac::Matrix{Float64}         # 3×N nodal points (fractional, wrapped)
    tree::KDTree
    nimg::Int
end

"""
    NodalSet(blatt, kfrac; nimg=1)

KD-tree over the Cartesian images blatt*(k + n), n1, n2 ∈ -nimg:nimg, n3 ∈ -1:1.
"""
function NodalSet(blatt, kfrac; nimg=1)
    K = mod.(kfrac, 1.0)
    shifts = [[n1, n2, n3] for n1 in -nimg:nimg, n2 in -nimg:nimg, n3 in -1:1]
    X = reduce(hcat, [blatt * (K .+ s) for s in vec(shifts)])
    return NodalSet(K, KDTree(X), nimg)
end

"""
    nodal_distance(S, blatt, kq; chunk=20_000) -> Vector{Float64}

Distance (1/Å) from each fractional query point (columns of kq, wrapped into [0, 1)³ first)
to the nearest point of the set. Threaded over chunks.
"""
function nodal_distance(S::NodalSet, blatt, kq; chunk=20_000)
    M = size(kq, 2)
    d = zeros(M)
    ranges = [i:min(i + chunk - 1, M) for i in 1:chunk:M]
    Threads.@threads for r in ranges
        X = blatt * mod.(kq[:, r], 1.0)
        d[r] = nn(S.tree, X)[2]
    end
    return d
end

"""
Brute-force distance from fractional k to the points P (3×N): every point, and every image
n ∈ -2:2 (in all three directions) around the rounded fractional difference.
"""
function brute_dist(blatt, P, k)
    B = SMatrix{3,3}(blatt)
    imgs = [B * SVector{3,Float64}(n1, n2, n3) for n1 in -2:2 for n2 in -2:2 for n3 in -2:2]
    kk = SVector{3,Float64}(k[1], k[2], k[3])
    best = Inf
    for i in axes(P, 2)
        d0 = kk - SVector{3,Float64}(P[1, i], P[2, i], P[3, i])
        x = B * (d0 - round.(d0))
        for g in imgs
            best = min(best, sum(abs2, x + g))
        end
    end
    return sqrt(best)
end
