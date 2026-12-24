"""
probing_kspace_tools/src/nodal_families.jl: label the nodal lines found by src/nodal_line.jl into
families, give the orbital character of the two crossing bands, and find where a line cuts a
high-symmetry segment (for comparison with Bian et al., Nat. Commun. 7, 10556 (2016)).

Needs src/hk_eigen.jl, src/mirror.jl and src/nodal_line.jl. Not part of the Photocurrents module.

Families (rules in `assign_families`; names follow Bian et al. where a line has a counterpart there)
  NL1, NL2   closed rings on k_z = π/c around H / H′. Per centre the rings are ranked by mean
             energy: lowest → NL1, next → NL2 (Bian: NL1 ≈ 0.05 eV, NL2 ≈ 0.15 eV above E_F).
  NL3        closed ring on k_z = 0 around K / K′ (Bian: ≈ 0.03 eV).
  A_rings    k_z = π/c lines whose two ends both meet a symmetry-enforced A–L line: segments of the
             rings around A (not in Bian; both crossing bands are Pb-p).
  M_arcs     open k_z = 0 lines near M clipped by the energy window (not in Bian).
  other      everything else (e.g. the k_z = π/c arcs near −0.55 eV, clipped by the window).
Extra closed rings around the same centre (none at present) are called H_ring_extra / K_ring_extra.
"""

# orbital groups for the character analysis; an orbital that is not listed goes to its species' last group
const ORBITAL_GROUPS = ["Pb px/py", "Pb pz", "Ta dxy/dx2-y2", "Ta dz2", "Ta dxz/dyz", "Se px/py", "Se pz"]

function orbital_group(t)
    if t.species == "Pb"
        return t.orbital == "pz" ? "Pb pz" : "Pb px/py"
    elseif t.species == "Ta"
        t.orbital == "dz2" && return "Ta dz2"
        t.orbital in ("dxz", "dyz") && return "Ta dxz/dyz"
        return "Ta dxy/dx2-y2"
    else
        return t.orbital == "pz" ? "Se pz" : "Se px/py"
    end
end

"""
    state_character(ps, tab, k1, k2, a, b) -> (wa, wb)

Weights of sector-λ1 band `a` and sector-λ2 band `b` at fractional (k1, k2) on the plane of `ps`
in the groups of ORBITAL_GROUPS (spin summed; each vector sums to 1).
"""
function state_character(ps, tab, k1, k2, a, b)
    H = Matrix(hk_plane(ps.p, k1, k2))
    gidx = [findfirst(==(orbital_group(t)), ORBITAL_GROUPS) for t in tab]
    out = map(((ps.Q1, a), (ps.Q2, b))) do (Q, n)
        v = Q * eigen(Hermitian(Q' * H * Q)).vectors[:, n]
        w = zeros(length(ORBITAL_GROUPS))
        for j in eachindex(v)
            w[gidx[j]] += abs2(v[j])
        end
        w
    end
    return out[1], out[2]
end

"""
    line_character(ps, tab, kfrac, a, b; nsample=24) -> (wa, wb)

`state_character` averaged over up to `nsample` evenly spaced points of one line (kfrac: 3×N).
"""
function line_character(ps, tab, kfrac, a, b; nsample=24)
    N = size(kfrac, 2)
    sel = unique(round.(Int, range(1, N, length=min(N, nsample))))
    wa = zeros(length(ORBITAL_GROUPS)); wb = zeros(length(ORBITAL_GROUPS))
    for i in sel
        x, y = state_character(ps, tab, kfrac[1, i], kfrac[2, i], a, b)
        wa .+= x; wb .+= y
    end
    return wa ./ length(sel), wb ./ length(sel)
end

"""
    assign_families(lines, Emean) -> Vector{String}

`lines`: the line table of task2_step2_nodal_line.jl (fields k3, closed, ends, near).
`Emean`: mean E − E_F of each line. Rules in the file header.
"""
function assign_families(lines, Emean)
    fam = fill("other", length(lines))
    for (centres, k3, names, extra) in (((("H", "H'")), 0.5, ["NL1", "NL2"], "H_ring_extra"),
                                        ((("K", "K'")), 0.0, ["NL3"], "K_ring_extra"))
        for c in centres
            idx = [i for (i, l) in enumerate(lines) if l.k3 == k3 && l.closed && l.near == c]
            for (rank, i) in enumerate(idx[sortperm(Emean[idx])])
                fam[i] = rank <= length(names) ? names[rank] : extra
            end
        end
    end
    for (i, l) in enumerate(lines)
        fam[i] == "other" || continue
        if l.k3 == 0.5 && !l.closed && l.ends == "enforced/enforced"
            fam[i] = "A_rings"
        elseif l.k3 == 0.0 && !l.closed && l.near == "M" && occursin("window", l.ends)
            fam[i] = "M_arcs"
        end
    end
    return fam
end

"""
    segment_crossings(blatt, kfrac, E, P, Q; tol) -> Vector of (t, E, dperp)

Where a line (points kfrac 3×N, energies E) cuts the straight in-plane segment P → Q (fractional
(k1, k2)): line points within `tol` (1/Å) of the segment, periodic images included, grouped into
separate cuts (t = position along P → Q, 0…1); for each cut the point closest to the segment.
"""
function segment_crossings(blatt, kfrac, E, P, Q; tol)
    B = blatt[1:2, 1:2]
    p = B * collect(P); q = B * collect(Q); u = q - p; L2 = dot(u, u)
    hits = Tuple{Float64,Float64,Float64}[]
    for i in axes(kfrac, 2), s1 in -1:1, s2 in -1:1
        x = B * (kfrac[1:2, i] .+ [s1, s2])
        t = dot(x - p, u) / L2
        (-1e-9 <= t <= 1 + 1e-9) || continue
        d = norm(x - p - t * u)
        d < tol && push!(hits, (t, E[i], d))
    end
    isempty(hits) && return hits
    sort!(hits, by=first)
    cuts = Tuple{Float64,Float64,Float64}[]
    group = [hits[1]]
    flush() = push!(cuts, group[argmin(last.(group))])
    for h in hits[2:end]
        if (h[1] - group[end][1]) * sqrt(L2) > 3tol      # gap along the segment: a new cut
            flush(); group = [h]
        else
            push!(group, h)
        end
    end
    flush()
    return cuts
end
