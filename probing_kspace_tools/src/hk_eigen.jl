"""
probing_kspace_tools/src/hk_eigen.jl: thread-safe H(k) of the Wannier model, without derivatives.

Not part of the Photocurrents module (it refers to it as `pc`). Use it from a script with
    import Photocurrents as pc
    include(joinpath(TOOLS, "src", "hk_eigen.jl"))     # TOOLS = the probing_kspace_tools folder

`pc.get_dft_hamiltonian_function` shares buffers between calls, so it is not thread
safe. `pc.get_dft_hamiltonian_function_d2` is thread safe but also builds ∂H and ∂²H.
For eigenvalue scans (the nodal-line finder) only H(k) is needed.

Conventions are those of `pc.buildHk` (Wannier-centre phases included, i.e.
"convention II"), with k in fractional coordinates of the reciprocal lattice:
    H[a,b](k) = Σ_R e^{ik·R} H_R[a,b] · e^{ik·(τ_b − τ_a)}.
"""

using LinearAlgebra
using StaticArrays

"Wannier centres (Å, Cartesian), 3 × nw, from wannier90-wcenter.dat."
function read_wcenters(seedfolder, nw)
    L = readlines(joinpath(seedfolder, "wannier90-wcenter.dat"))
    wc = zeros(3, nw)
    for i in 1:nw
        wc[:, i] = parse.(Float64, split(L[i])[1:3])
    end
    return wc
end

"""
    load_wannier_model(seedfolder; trs=true)

Returns (; h, nw, Vcell, alatt, blatt, wc, seedfolder, trs).
`h` is the optimised data of `pc.get_dft_hamiltonian_data`. `alatt` and `blatt` hold the
lattice and reciprocal-lattice vectors as columns. `wc` holds the Wannier centres (3 × nw, Å).
"""
function load_wannier_model(seedfolder; trs=true)
    h, nw, Vcell = pc.get_dft_hamiltonian_data(seedfolder; trs)
    alatt, blatt = pc.get_dft_latticevecs(seedfolder)
    wc = read_wcenters(seedfolder, nw)
    return (; h, nw, Vcell, alatt=Matrix(alatt), blatt=Matrix(blatt), wc, seedfolder, trs)
end

"""
    hk(m, k) -> Hermitian H(k)

H(k) at fractional k. Same matrix as the first output of `pc.buildHk` and `pc.buildHk_d2`.
Allocates its own arrays, so it is thread safe.
"""
function hk(m, k)
    h = m.h
    NW = m.nw
    bk = h.blatt * SVector{3,Float64}(k[1], k[2], k[3])   # Cartesian k (1/Å)
    ph = exp.(im .* (h.aRmat * bk))                        # e^{ik·R}, unique half of the R set
    M = reshape(h.HR * ph, NW, NW)
    H0 = M + M' + h.HR_zeroidx                             # + the −R half and R = 0
    pw = exp.(im .* reshape(h.wcdiff * bk, NW, NW))        # e^{ik·(τ_b − τ_a)}
    return Hermitian(pw .* H0)
end

"Eigenvalues (eV, ascending) at fractional k."
eigvals_k(m, k) = eigvals(hk(m, k))

"Fractional k-points along straight segments between the given corners, plus the path length (1/Å)."
function kpath(m, corners; npts=200)
    ks = SVector{3,Float64}[]
    for s in 1:length(corners)-1
        a, b = SVector{3,Float64}(corners[s]), SVector{3,Float64}(corners[s+1])
        for t in range(0, 1; length=npts)
            (s > 1 && t == 0) && continue
            push!(ks, a + t * (b - a))
        end
    end
    kc = [m.blatt * k for k in ks]
    x = [0.0; cumsum(norm.(diff(kc)))]
    return ks, x
end
