#=
Linear optics, ε₂(ω), from the same Wannier Hamiltonian and the same r_nm as the SHG code.

Purpose: ε₂ depends only on two-band |r_nm|², with no sum over intermediate bands and no
generalized derivatives. Comparing it with a reference ε₂ therefore tests the interband
position matrix elements on their own (including the tight-binding approximation for the
position operator made in buildHk), separately from the three-band terms in SHG.

Independent-particle, length gauge, SI:

    ε₂^{aa}(ω) = (π e² / ε₀ħ) g_s ∫_BZ d³k/(2π)³  Σ_{v,c} |r^a_cv|² δ(ω_cv − ω)

Code units (same conventions as shg_formulas mgb scissor.jl / shg_units_walkthrough.ipynb):
  - r from pc.rterm is in Å, energies in eV, δ(E) in 1/eV
  - the fractional-k sum with weight 1/nk³ equals V_cell ∫ d³k/(2π)³
  ⇒ ε₂ = C_ε · S_code,  C_ε = g_s π e² Å² / (ε₀ V_cell eV)   (dimensionless)

Scissor: r_nm is computed from the unshifted (DFT) energies; the shift enters only the
δ-function, exactly as in the corrected SHG code.
=#

using LinearAlgebra
using StaticArrays
import Unitful
import Photocurrents as pc

"""
    eps2_prefactor(Vcell; g_s=2)

Dimensionless constant C_ε that turns the raw k-sum (Å²/eV) into ε₂.
Vcell in Å³. g_s = 2 for a spinless Wannier model, 1 for spinors.
"""
function eps2_prefactor(Vcell; g_s=2)
    e_c = Unitful.q; ε0 = Unitful.ε0; Å = Unitful.Å; eV = Unitful.eV
    C = g_s * π * e_c^2 / ε0 / (Vcell * Å^3) * Å^2 / eV
    @assert Unitful.dimension(C) == Unitful.NoDims "ε₂ prefactor is not dimensionless"
    return Float64(Unitful.uconvert(Unitful.NoUnits, C))
end

"""
    get_eps2_integrand(get_hamiltonian, ωvec; Efermi, eps=0.05, scissor=0.0)

Returns `integrand(k)`, which gives a 4 × length(ωvec) matrix for fractional k-point `k`:
  rows 1–3: Σ_{v,c} |r^a_cv|² L(ω_cv − ω) for a = x, y, z
  row  4  : Σ_{v,c} L(ω_cv − ω)   (joint density of states, no matrix elements)
L is a Lorentzian of half-width `eps` (eV), the same broadening as ω + iε in the SHG code.
`scissor` (eV) rigidly shifts all bands above `Efermi`.
"""
function get_eps2_integrand(get_hamiltonian, ωvec; Efermi, eps=0.05, scissor=0.0)
    ω = collect(Float64, ωvec)
    out = zeros(Float64, 4, length(ω))
    function integrand(k)
        fill!(out, 0.0)
        Hk, dHx, dHy, dHz = get_hamiltonian(k)
        E, U = eigen(Hk)
        for v in eachindex(E), c in eachindex(E)
            (E[v] <= Efermi && E[c] > Efermi) || continue
            # r_cv from DFT energies (scissor does not change r)
            rx, ry, rz = pc.rterm(E[c], E[v], view(U, :, c), view(U, :, v), dHx, dHy, dHz)
            ax, ay, az = abs2(rx), abs2(ry), abs2(rz)
            ωcv = E[c] - E[v] + scissor
            @inbounds for i in eachindex(ω)
                L = (eps / π) / ((ωcv - ω[i])^2 + eps^2)
                out[1, i] += ax * L
                out[2, i] += ay * L
                out[3, i] += az * L
                out[4, i] += L
            end
        end
        return out
    end
    return integrand
end

"""
    integrate_eps2(integrand, nω, nk)

Half-shifted nk³ grid on [0,1)³ in fractional coordinates, weight 1/nk³ (same grid as
manual_integration in GaAs/shg_3d.ipynb). Returns a 4 × nω matrix (rows as in
get_eps2_integrand).
"""
function integrate_eps2(integrand, nω, nk)
    S = zeros(Float64, 4, nω)
    h = 1.0 / nk
    kv = range(h / 2, step=h, length=nk)
    for kx in kv, ky in kv, kz in kv
        S .+= integrand(SA[kx, ky, kz])
    end
    S .*= h^3
    return S
end
