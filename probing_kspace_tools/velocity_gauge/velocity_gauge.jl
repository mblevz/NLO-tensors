# Velocity-gauge second-order conductivity, transcribed from
#   D. E. Parker, T. Morimoto, J. Orenstein, J. E. Moore, PRB 99, 045121 (2019)  [arXiv:1807.09285]
# Equation numbers below are the paper's. Notation as in the paper:
#   a, b, c        band indices (all bands of the model; no Fermi-surface or interband split is assumed)
#   ε_ab = ε_a − ε_b,   f_ab = f_a − f_b   (T = 0 occupations)
#   h^α_ab, h^{αβ}_ab, h^{αβγ}_ab  band-basis matrix elements of ∂_α H, ∂_α∂_β H, ∂_α∂_β∂_γ H   (Eq. 11)
#   μ  output direction;  α, β  input directions;  ω1, ω2  input frequencies;  ω = ω1 + ω2  output
# Units: energies and frequencies in eV (ħ = 1 inside the resonance factors), k in 1/Å.
# Frequencies are passed as complex numbers: the broadening (Eq. 22) is chosen by the caller.

using LinearAlgebra
import Photocurrents as pc

# ---------------------------------------------------------------- H(k) and its k-derivatives (Eq. 11)
# For a tight-binding H(k), D^α…[H] has the band-basis matrix elements of the plain k-derivatives of the
# orbital-basis matrix H(k) (the Berry-connection part of Eq. 8 is the basis rotation). The Wannier model
# here (Photocurrents conventions) is
#     H_mn(k) = e^{ik·(τ_n − τ_m)} X_mn(k),   X(k) = Σ_R e^{ik·R} H(R)
# so ∂_α X = Σ_R (iR_α) e^{ik·R} H(R), and each derivative of the Wannier-centre phase gives i(τ_n − τ_m)_α.

"""Wannier model data (same files and conventions as `pc.get_dft_hamiltonian_function_d2`)."""
load_model(seed; trs=false) = pc.get_dft_hamiltonian_data(seed; trs)[1]

const ALL_KEYS = [(), [(α,) for α in 1:3]..., [(α, β) for α in 1:3 for β in α:3]...,
                  [(α, β, γ) for α in 1:3 for β in α:3 for γ in β:3]...]

"""
Derivatives of H at fractional k for the direction tuples `keys_` (sorted; () = H itself), as a Dict.
Default: all derivatives up to third order.
"""
function hamiltonian_derivatives(m, k; keys_=ALL_KEYS)
    nw = size(m.HR_zeroidx, 1)
    bk = m.blatt * k                                      # Cartesian k (1/Å)
    ph = exp.(im .* (m.aRmat * bk))                       # e^{ik·R} over half of the R vectors
    iR = (m.Kder.Kderx.diag, m.Kder.Kdery.diag, m.Kder.Kderz.diag)   # i R_α
    w = [reshape(m.wcdiff[:, α], nw, nw) for α in 1:3]    # (τ_n − τ_m)_α
    pw = exp.(im .* (w[1] .* bk[1] .+ w[2] .* bk[2] .+ w[3] .* bk[3]))
    subkeys = unique([key[[isodd(S >> (i - 1)) for i in eachindex(key)]] for key in keys_ for S in 0:(2^length(key) - 1)])
    # derivatives of X (all lower orders that the product rule below needs): the −R half of the sum is the Hermitian conjugate of the +R half
    X = Dict(key => (M = reshape(m.HR * (ph .* elprod((iR[α] for α in key), length(ph))), nw, nw); M + M')
             for key in subkeys)
    X[()] += m.HR_zeroidx                                # R = 0 contributes to H only
    # product rule with the phase: ∂_{α1…αn}(pw X) = pw Σ_{S ⊆ {α1…αn}} Π_{α∈S} (i w_α) · ∂_{rest} X
    D = Dict{Tuple,Matrix{ComplexF64}}()
    for key in keys_
        acc = zeros(ComplexF64, nw, nw)
        for S in 0:(2^length(key) - 1)
            inS = [isodd(S >> (i - 1)) for i in eachindex(key)]
            acc .+= elprod((im .* w[key[i]] for i in eachindex(key) if inS[i]), (nw, nw)) .* X[key[.!inS]]
        end
        D[key] = pw .* acc
    end
    return D
end

"""Band energies ε and band-basis matrix elements h[key] = ⟨a|∂_key H|b⟩ at fractional k."""
function bands_and_h(m, k; keys_=ALL_KEYS)
    D = hamiltonian_derivatives(m, k; keys_=union([()], keys_))
    ε, U = eigen(Hermitian(D[()]))
    return ε, Dict(key => U' * M * U for (key, M) in D if key != ())
end

elprod(xs, dims) = reduce((x, y) -> x .* y, xs; init=ones(dims))   # elementwise product (1 if empty)

hkey(dirs...) = Tuple(sort(collect(dirs)))               # h^{αβ} = h^{βα}: one stored matrix per direction set

"""The h matrices that Eq. (43) uses for the components comps = [(μ, α, β), …]."""
needed_keys(comps) = unique([hkey(d...) for (μ, α, β) in comps for d in ((μ,), (α,), (β,), (μ, α), (μ, β), (α, β), (μ, α, β))])

# ---------------------------------------------------------------- Eq. (42), (43)
"""Eq. (42): the triangle-diagram resonance factor I₃(ω1, ω2)."""
I3(ω1, ω2, ε, f, a, b, c) =
    ((ω2 - (ε[c] - ε[b])) * (f[a] - f[b]) + (ω1 - (ε[b] - ε[a])) * (f[c] - f[b])) /
    ((ω1 - (ε[b] - ε[a])) * (ω2 - (ε[c] - ε[b])) * ((ω1 + ω2) - (ε[c] - ε[a])))

"""
The four terms in the bracket of Eq. (43) at one k-point, for one ordering of the photons
((α, ω1), (β, ω2)); Eq. (43) adds the same with (α, ω1) ↔ (β, ω2).
"""
function eq43_terms(ε, f, h, μ, α, β, ω1, ω2)
    ω = ω1 + ω2
    hα, hβ, hμ = h[hkey(α)], h[hkey(β)], h[hkey(μ)]
    hμβ, hαβ, hμαβ = h[hkey(μ, β)], h[hkey(α, β)], h[hkey(μ, α, β)]
    n = length(ε)
    s = zero(ComplexF64)
    for a in 1:n
        s += 0.5 * f[a] * hμαβ[a, a]                                         # Drude-weight dipole
        for b in 1:n
            f_ab, ε_ab = f[a] - f[b], ε[a] - ε[b]
            s += f_ab * hα[a, b] * hμβ[b, a] / (ω1 - ε_ab)                    # one-photon
            s += f_ab * 0.5 * hαβ[a, b] * hμ[b, a] / (ω - ε_ab)               # two-photon
            for c in 1:n
                f[a] == f[b] == f[c] && continue                               # I₃ = 0
                s += hα[a, b] * hβ[b, c] * hμ[c, a] * I3(ω1, ω2, ε, f, a, b, c)   # triangle
            end
        end
    end
    return s
end

"""Bracket of Eq. (43), symmetrised over the two photons, at one k-point."""
eq43_bracket(ε, f, h, μ, α, β, ω1, ω2) = eq43_terms(ε, f, h, μ, α, β, ω1, ω2) + eq43_terms(ε, f, h, μ, β, α, ω2, ω1)

"""
SHG χ^{μαβ}(−2ω; ω, ω) for comps = [(μ, α, β), …] at the complex photon energies ωc (eV); returns [iω, ic].
Units: the same as the length-gauge kernel (`pc.integrate_chi2_terms`); multiply by e/(ε0 V_cell) for pm/V.

From σ to χ:
  Eq. (43) with ω1 = ω2 = ω:   σ = −e³/(ħ² ω²) · ∫[dk] B,   B = symmetrised bracket (`eq43_bracket`)
  J = ∂P/∂t = −2iω P  (fields ∝ e^{−iωt})   ⇒   χ = P/(ε0 E E) = iσ/(2ω ε0)
  e is the carrier charge in Parker's minimal coupling H₀(k − eA): e = −|e| for electrons, so e³ = −|e|³.
  ⇒ χ = i |e|³ ∫[dk] B / (2 ε0 ħ² ω³);  with ∫[dk] = (1/V_cell) × (mesh average) and energies in eV this is
     (e/(ε0 V_cell)) × i ⟨B⟩ / (2ω³), the length-gauge kernel's units.
Broadening: pass ωc = ω + iγ. Eq. (22) then gives 2ω + 2iγ in the two-photon poles automatically (ω = ω1 + ω2),
as in the length-gauge kernel.
"""
function shg_chi(m, kpts, ωc, comps, Efermi)
    keys_ = needed_keys(comps)
    nt = Threads.nthreads()
    out = zeros(ComplexF64, length(ωc), length(comps), nt)
    Threads.@threads :static for t in 1:nt                # thread t takes k-points t, t + nt, …
        for ik in t:nt:length(kpts)
            ε, h = bands_and_h(m, kpts[ik]; keys_)
            f = Float64.(ε .<= Efermi)
            for (ic, (μ, α, β)) in enumerate(comps), (iω, w) in enumerate(ωc)
                out[iω, ic, t] += eq43_bracket(ε, f, h, μ, α, β, w, w) / length(kpts)
            end
        end
    end
    B = dropdims(sum(out; dims=3); dims=3)               # mesh average of the bracket of Eq. (43)
    return im .* B ./ (2 .* ωc .^ 3)
end
