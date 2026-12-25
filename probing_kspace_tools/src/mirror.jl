"""
probing_kspace_tools/src/mirror.jl: the horizontal mirror σ_h (z → −z) in the Wannier basis, and the
splitting of H(k) into mirror sectors on the mirror-invariant planes.

Needs probing_kspace_tools/src/hk_eigen.jl. Not part of the Photocurrents module.

Derivation (convention II, Bloch basis |χ_j(k)⟩ = Σ_R e^{ik·(R+τ_j)} |w_j,R⟩)
-------------------------------------------------------------------------
If σ maps the centre of w_j onto the centre of w_i (modulo a lattice vector) and
σ̂ w_j = U_ij w_i, then σ̂|χ_j(k)⟩ = Σ_i U_ij |χ_i(σk)⟩ with a k-INDEPENDENT U,
because k·(R+τ_j) = (σk)·σ(R+τ_j). Therefore
    H(σk) = U H(k) U†                                         (checked at generic k)
U = (orbital parity under z → −z) ⊗ (spin part of σ_h = C2z: −iσ_z) ⊗ (site permutation).

On a mirror plane σk = k − G with G = 2k3·b3 (G = 0 for k3 = 0, G = b3 for k3 = ½).
In this convention H(k+G) = V(G)† H(k) V(G) with V(G) = diag(e^{iG·τ_j}). Hence
    M(k) = V(G)† U   commutes with H(k)                       (checked on the planes)
and M(k)² ∝ 1. Its two eigenvalues label the two mirror sectors, 14 + 14 bands here.
"""

const ORBITAL_NAMES = Dict("s" => ["s"], "p" => ["pz", "px", "py"],
                           "d" => ["dz2", "dxz", "dyz", "dx2-y2", "dxy"])
# parity of the real orbitals under z → −z
const MIRROR_Z_PARITY = Dict("s" => 1, "pz" => -1, "px" => 1, "py" => 1,
                             "dz2" => 1, "dxz" => -1, "dyz" => -1, "dx2-y2" => 1, "dxy" => 1)

"""
    orbital_table(projections; spin_interleaved=true)

One entry per Wannier function: (species, atom, orbital, spin). `projections` is a list
of (species, l, number of atoms) in projection order, e.g.
[["Pb","p",1], ["Ta","d",1], ["Se","p",2]]. The order is atoms of a species, then
orbitals (Wannier90 order), then spin (↑ = +1, ↓ = −1) innermost.
"""
function orbital_table(projections; spin_interleaved=true)
    spin_interleaved || error("only interleaved spin ordering is implemented")
    tab = NamedTuple{(:species, :atom, :orbital, :spin),Tuple{String,Int,String,Int}}[]
    for p in projections
        sp, l, natom = String(p[1]), String(p[2]), Int(p[3])
        for a in 1:natom, o in ORBITAL_NAMES[l], s in (+1, -1)
            push!(tab, (species=sp, atom=a, orbital=o, spin=s))
        end
    end
    return tab
end

"""
    mirror_matrix(m, tab; center_tol=1e-3) -> (U, partner, Rimg)

U for σ_h : z → −z (through z = 0 of the Wannier frame). w_j is mapped to the Wannier
function i (`partner[j]`) with the same species, orbital and spin whose centre is
σ τ_j − R (`Rimg[:, j]` = R, integer lattice coordinates). Errors if no unique partner.
"""
function mirror_matrix(m, tab; center_tol=1e-3)
    nw = m.nw
    @assert length(tab) == nw "orbital table has $(length(tab)) entries, model has $nw Wannier functions"
    ainv = inv(m.alatt)
    U = zeros(ComplexF64, nw, nw)
    partner = zeros(Int, nw)
    Rimg = zeros(Int, 3, nw)
    for j in 1:nw
        τσ = [m.wc[1, j], m.wc[2, j], -m.wc[3, j]]
        hits = Int[]
        for i in 1:nw
            (tab[i].species, tab[i].orbital, tab[i].spin) == (tab[j].species, tab[j].orbital, tab[j].spin) || continue
            d = ainv * (τσ - m.wc[:, i])               # should be an integer vector
            if norm(m.alatt * (d - round.(d))) < center_tol
                push!(hits, i)
                Rimg[:, j] = round.(Int, d)
            end
        end
        length(hits) == 1 || error("WF $j ($(tab[j])): $(length(hits)) mirror partners found")
        i = hits[1]
        partner[j] = i
        U[i, j] = MIRROR_Z_PARITY[tab[j].orbital] * (tab[j].spin == 1 ? -im : im)
    end
    return U, partner, Rimg
end

"""
    mirror_residual(m, U, k) -> ‖U H(k) U† − H(σk)‖₂ in eV
"""
function mirror_residual(m, U, k)
    H = Matrix(hk(m, k))
    Hσ = Matrix(hk(m, (k[1], k[2], -k[3])))
    return opnorm(U * H * U' - Hσ)
end

"M(k) = V(G)† U for a k-point on the plane k3 ∈ {0, ½}; it commutes with H(k)."
function mirror_operator(m, U, k3)
    G = 2 * k3 * m.blatt[:, 3]
    V = Diagonal(exp.(im .* (transpose(m.wc) * G)))
    return V' * U
end

"""
    mirror_sectors(M; tol=1e-4) -> (Q1, Q2, λ1, λ2, errM2)

Orthonormal bases (columns) of the two eigenspaces of the plane operator M (M² = c·1),
with eigenvalues λ1 = √c (principal branch) and λ2 = −λ1. `errM2` = ‖M² − c·1‖₂. It is not
exactly 0 because the Wannier centres are mirror-symmetric only to ~1e-6 Å.
"""
function mirror_sectors(M; tol=1e-4)
    n = size(M, 1)
    M2 = M * M
    c = tr(M2) / n
    errM2 = opnorm(M2 - c * I)
    @assert errM2 < tol "M² is not proportional to the identity (‖M² − c‖ = $errM2)"
    λ1 = sqrt(c)
    λ2 = -λ1
    P1 = Hermitian((M - λ2 * I) / (λ1 - λ2))            # orthogonal projector (M is unitary)
    F = eigen(P1)
    Q1 = F.vectors[:, F.values .> 0.5]
    Q2 = F.vectors[:, F.values .< 0.5]
    return Q1, Q2, λ1, λ2, errM2
end

"""
    sector_eigvals(m, Q1, Q2, k) -> (E1, E2, leak)

Eigenvalues of H(k) in each mirror sector, and the inter-sector block ‖Q1† H Q2‖₂ (eV),
which is zero for an exactly mirror-symmetric model.
"""
function sector_eigvals(m, Q1, Q2, k)
    H = Matrix(hk(m, k))
    E1 = eigvals(Hermitian(Q1' * H * Q1))
    E2 = eigvals(Hermitian(Q2' * H * Q2))
    return E1, E2, opnorm(Q1' * H * Q2)
end
