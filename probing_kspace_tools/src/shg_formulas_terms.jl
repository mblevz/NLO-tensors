"""
probing_kspace_tools/src/shg_formulas_terms.jl  (included by src/Photocurrents.jl)

Term-resolved, hookable version of "shg_formulas mgb scissor gen deriv.jl".
The physics is the same (same thresholds, smearing, scissor, W^{ab} term,
same skip rules). This version:

  * returns the per-k contribution of each of the 7 bracketed terms separately,
  * works for any list of tensor components (a,b,c), not only xyz/yyy/yxx,
  * has hooks for a band mask, an eigenvalue modification (gap_mod) and a
    per-k weight,
  * has a threaded k-loop driver that feeds per-k results to accumulators
    (total per term, per-k storage, per-band-pair storage).

Notation (same as the original file)
------------------------------------
  ω[m,n]    = ω_nm = E_n − E_m           (scissored energies)
  ωdft[m,n] = ω_nm without scissor       (used in r_nm, Eq. S5 and η-regularisation)
  f[m,n]    = f_nm = f_n − f_m
  Δ[a,m,n]  = Δ^a_nm = v^a_nn − v^a_mm
  r[a,m,n]  = r^a_nm = v^a_nm / (i ω_nm) · ω²/(ω²+η²)   (ω = ωdft)
  rg[a,b,m,n] = r^a_{nm;b}               (generalized derivative, Eq. S5)

Term labels (third index of the term array, in this order)
----------------------------------------------------------
  1 e_2w : three-band (Eq. S2), terms ∝ 2 f_nm / (ω_mn − 2ω)
  2 e_w1 : three-band (Eq. S2), terms ∝   f_ln / (ω_ln − ω)
  3 e_w2 : three-band (Eq. S2), terms ∝   f_ml / (ω_ml − ω)
  4 i_A  : two-band (Eq. S3),  2 r^a_nm (r^b_{mn;c} + r^c_{mn;b}) / (ω_mn (ω_mn − 2ω))
  5 i_B  : two-band (Eq. S3),  (r^a_{nm;c} r^b_mn + r^a_{nm;b} r^c_mn) / (ω_mn (ω_mn − ω))
  6 i_C  : two-band (Eq. S3),  r^a_nm (r^b_mn Δ^c_mn + r^c_mn Δ^b_mn)/ω_mn² · (1/(ω_mn−ω) − 4/(ω_mn−2ω))
  7 i_D  : two-band (Eq. S3), −(r^b_{nm;a} r^c_mn + r^c_{nm;a} r^b_mn) / (2 ω_mn (ω_mn − ω))
  (each two-band term also carries the common factor i f_nm)
  The i_A..i_D order is the Sipe–Ghahramani / Aversa–Sipe order used in the
  original code (s1, s2, s3, −s4). Checked 2026-12-13 against the manuscript SI:
  i_A..i_D are the 1st..4th bracketed terms of Eq. S3 in printed order, and
  e_2w, e_w1, e_w2 the 1st..3rd bracketed terms of Eq. S2 (indices and signs agree).

  χe = e_2w + e_w1 + e_w2  (the original χₑ),   χi = i_A + i_B + i_C + i_D  (the original χᵢ)
  Sum over k with weight 1/N_k  → identical to the original manual_integration.
"""

const CHI2_TERM_NAMES = (:e_2w, :e_w1, :e_w2, :i_A, :i_B, :i_C, :i_D)
const N_CHI2_TERMS = 7

"Default band mask: masks nothing."
struct NoBandMask end
@inline (::NoBandMask)(k, n, m, l) = false

# ---------------------------------------------------------------------------
# Workspace (one per thread: buffers are reused between k-points)
# ---------------------------------------------------------------------------
struct Chi2Workspace{F}
    get_hamiltonian::F
    ωvec::Vector{Float64}           # real frequencies (eV)
    ωc::Vector{ComplexF64}          # ω + i eps
    comps::Vector{NTuple{3,Int}}    # tensor components (a,b,c), 1=x 2=y 3=z
    Ne::Int
    Efermi::Float64
    eps::Float64
    η::Float64
    eps_ω::Float64
    eps_res::Float64
    scissorvec::Vector{Float64}
    rgpairs::Vector{NTuple{2,Int}}  # (a,b) pairs of r^a_{;b} needed by comps
    # buffers
    E::Vector{Float64}
    vdiag::Matrix{ComplexF64}       # v^a_nn, [a,n]
    Δ::Array{Float64,3}
    ω::Matrix{Float64}
    ωdft::Matrix{Float64}
    f::Matrix{Float64}
    r::Array{ComplexF64,3}
    rg::Array{ComplexF64,4}
    A::Array{ComplexF64,3}          # [m,n,ic] coeff of 1/(ω_mn − 2ω)
    B::Array{ComplexF64,3}          # [l,n,ic] coeff of 1/(ω_ln − ω)
    C::Array{ComplexF64,3}          # [l,m,ic] coeff of 1/(ω_ml − ω)
    terms::Array{ComplexF64,3}      # [iω, term, ic]
    pair::Union{Nothing,Array{ComplexF64,4}}  # [i,j,iω,ic], see docstring of chi2_kpoint_terms!
    pairterm::Union{Nothing,Array{ComplexF64,5}}  # [i,j,iω,term,ic]: pair, split by term (added for Task 2 step 4)
end

"""
    Chi2Workspace(get_hamiltonian, ωvec; comps=[(2,2,2)], Efermi=0.0, eps=0.1, η=0.03,
                  eps_ω=1e-3, eps_res=eps_ω, scissor=0.0, scissor_bands=4, pair_resolved=false)

Buffers and parameters for `chi2_kpoint_terms!`. Defaults are the same as
`get_shg_integrand` in "shg_formulas mgb scissor gen deriv.jl"; `scissor` is
added to the last `scissor_bands` bands, as in the original.
`pair_resolved=true` also fills the band-pair array `ws.pair`;
`pairterm_resolved=true` fills `ws.pairterm`, the same attribution split by term.
"""
function Chi2Workspace(get_hamiltonian, ωvec; comps=[(2,2,2)], Efermi=0.0, eps=0.1, η=0.03,
                       eps_ω=1e-3, eps_res=eps_ω, scissor=0.0, scissor_bands=4,
                       pair_resolved=false, pairterm_resolved=false)
    Hk = get_hamiltonian(SVector{3,Float64}(0.0, 0.0, 0.0))[1]
    Ne = size(Hk, 1)
    scissorvec = zeros(Float64, Ne)
    scissorvec[end-scissor_bands+1:end] .= scissor
    comps = [NTuple{3,Int}(c) for c in comps]
    nc = length(comps)
    nω = length(ωvec)
    # (a,b) pairs of r^a_{nm;b} used by the two-band terms of each component
    rgset = Set{NTuple{2,Int}}()
    for (a, b, c) in comps
        push!(rgset, (b, c), (c, b), (a, c), (a, b), (b, a), (c, a))
    end
    rgpairs = sort!(collect(rgset))
    Chi2Workspace(get_hamiltonian, collect(Float64, ωvec), collect(ωvec) .+ im * eps, comps, Ne,
        Float64(Efermi), Float64(eps), Float64(η), Float64(eps_ω), Float64(eps_res), scissorvec, rgpairs,
        zeros(Ne), zeros(ComplexF64, 3, Ne), zeros(3, Ne, Ne), zeros(Ne, Ne), zeros(Ne, Ne), zeros(Ne, Ne),
        zeros(ComplexF64, 3, Ne, Ne), zeros(ComplexF64, 3, 3, Ne, Ne),
        zeros(ComplexF64, Ne, Ne, nc), zeros(ComplexF64, Ne, Ne, nc), zeros(ComplexF64, Ne, Ne, nc),
        zeros(ComplexF64, nω, N_CHI2_TERMS, nc),
        pair_resolved ? zeros(ComplexF64, Ne, Ne, nω, nc) : nothing,
        pairterm_resolved ? zeros(ComplexF64, Ne, Ne, nω, N_CHI2_TERMS, nc) : nothing)
end

# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
"""
    chi2_kpoint_terms!(ws, k; band_mask=nothing, mask_intermediate=false, gap_mod=nothing)

Unweighted χ(2) integrand at the fractional k-point `k`, split by term.
Fills and returns `ws.terms[iω, t, ic]` (t in the order of `CHI2_TERM_NAMES`,
ic indexes `ws.comps`). Summing over t and over k with weight 1/N_k gives
the original χₑ + χᵢ.

Hooks
-----
* `band_mask(k, n, m, l) -> Bool`: `true` means "drop". Applied to explicit indices:
    - three-band terms: the triple (n, m, l) is skipped when `band_mask(k,n,m,l)`;
    - two-band terms:   the pair (n, m) is skipped when `band_mask(k,n,m,0)` (l = 0).
  With `mask_intermediate=true`, the intermediate band p in the Eq. S5 sum for
  r_{nm;b} is also skipped when `band_mask(k,n,m,p)` (called with n < m; the
  (m,n) element is the complex conjugate). The W^{ab} term is not masked.
  The mask should be symmetric under n ↔ m.
* `intermediate_mask(k, n, m, p) -> Bool` (added for Task 3): masks ONLY the intermediate band p in the
  Eq. S5 sum (called with n < m), independently of `band_mask`. When given, it replaces the
  `mask_intermediate` behaviour.
* `gap_mod(k, E, V)`: called right after diagonalisation and before the
  scissor; it may change the eigenvalues `E` in place (V is the eigenvector
  matrix, columns = bands; do not change it). All energies (ω_nm, r_nm, Eq. S5,
  occupations f_nm) then use the modified E; velocities use the unchanged V.

Band-pair attribution (when `ws.pair !== nothing`)
--------------------------------------------------
`ws.pair[i, j, iω, ic]` holds the contributions whose resonant denominator
contains ω_ij = E_i − E_j:
  * two-band terms of pair (n, m)  → pair[m, n]   (denominators ω_mn − ω, ω_mn − 2ω);
  * e_2w from the triple (n, m, l) → pair[m, n]   (ω_mn − 2ω);
  * e_w1 from the triple (n, m, l) → pair[l, n]   (ω_ln − ω);
  * e_w2 from the triple (n, m, l) → pair[m, l]   (ω_ml − ω).
`sum(ws.pair, dims=(1,2))` equals the sum over the 7 terms.
`ws.pairterm[i, j, iω, t, ic]` (when not `nothing`) is the same attribution for term t alone:
`sum(ws.pairterm, dims=4)` = `ws.pair`, `sum(ws.pairterm, dims=(1,2))` = `ws.terms`.
"""
function chi2_kpoint_terms!(ws::Chi2Workspace, k; band_mask=nothing, mask_intermediate::Bool=false,
                            gap_mod=nothing, intermediate_mask=nothing)
    mask = band_mask === nothing ? NoBandMask() : band_mask
    Hout = ws.get_hamiltonian(k)
    Hk, dHx, dHy, dHz = Hout[1], Hout[2], Hout[3], Hout[4]
    d2H = length(Hout) >= 5 ? Hout[5] : nothing
    E, V = eigen(Hk)
    gap_mod === nothing || gap_mod(k, E, V)
    E .+= ws.scissorvec
    ws.E .= E
    _chi2_matrix_elements!(ws, V, dHx, dHy, dHz)
    if intermediate_mask === nothing
        _chi2_gen_deriv!(ws, k, V, d2H, mask, mask_intermediate)
    else
        _chi2_gen_deriv!(ws, k, V, d2H, intermediate_mask, true)
    end
    _chi2_sum_terms!(ws, k, mask)
    return ws.terms
end

# r_nm, Δ_nm, ω_nm, f_nm (first loop of the original shg_integrand)
function _chi2_matrix_elements!(ws, V, dHx, dHy, dHz)
    Ne, E, sc, η = ws.Ne, ws.E, ws.scissorvec, ws.η
    Δ, ω, ωdft, f, r, vd = ws.Δ, ws.ω, ws.ωdft, ws.f, ws.r, ws.vdiag
    @inbounds for n in 1:Ne
        evn = view(V, :, n)
        vd[1, n], vd[2, n], vd[3, n] = vterm(evn, evn, dHx, dHy, dHz)
    end
    @inbounds for n in 1:Ne
        en = E[n]
        evn = view(V, :, n)
        Δ[1, n, n] = 0.0; Δ[2, n, n] = 0.0; Δ[3, n, n] = 0.0
        ω[n, n] = 1.0     # as in the original (never used: diagonal is skipped)
        ωdft[n, n] = 0.0
        f[n, n] = 0.0
        r[1, n, n] = 0.0; r[2, n, n] = 0.0; r[3, n, n] = 0.0
        for m in (n+1):Ne
            em = E[m]
            evm = view(V, :, m)
            fnm = fterm(en, em, ws.Efermi)
            w = en - em
            Δx = real(vd[1, n] - vd[1, m])
            Δy = real(vd[2, n] - vd[2, m])
            Δz = real(vd[3, n] - vd[3, m])
            # scissor shifts energies, not velocity matrix elements
            rx, ry, rz = rterm(en - sc[n], em - sc[m], evn, evm, dHx, dHy, dHz)
            w_dft = w - (sc[n] - sc[m])
            ωdft[m, n] = w_dft
            ωdft[n, m] = -w_dft
            s = w_dft * w_dft / (w_dft * w_dft + η * η)
            rx *= s; ry *= s; rz *= s
            Δ[1, m, n] = Δx; Δ[2, m, n] = Δy; Δ[3, m, n] = Δz
            Δ[1, n, m] = -Δx; Δ[2, n, m] = -Δy; Δ[3, n, m] = -Δz
            ω[m, n] = w;   ω[n, m] = -w
            f[m, n] = fnm; f[n, m] = -fnm
            r[1, m, n] = rx; r[2, m, n] = ry; r[3, m, n] = rz
            r[1, n, m] = conj(rx); r[2, n, m] = conj(ry); r[3, n, m] = conj(rz)
        end
    end
    return nothing
end

@inline function _d2_component(d2H, a, b)
    a, b = minmax(a, b)
    a == 1 && b == 1 && return d2H.xx
    a == 2 && b == 2 && return d2H.yy
    a == 3 && b == 3 && return d2H.zz
    a == 1 && b == 2 && return d2H.xy
    a == 1 && b == 3 && return d2H.xz
    return d2H.yz
end

# generalized derivative r^a_{nm;b}, Eq. S5 (second loop of the original)
function _chi2_gen_deriv!(ws, k, V, d2H, mask::M, mask_intermediate::Bool) where {M}
    Ne, η, eps_ω = ws.Ne, ws.η, ws.eps_ω
    Δ, ωdft, r, rg = ws.Δ, ws.ωdft, ws.r, ws.rg
    @inbounds for n in 1:Ne
        for m in (n+1):Ne
            w = ωdft[m, n]
            if abs(w) < eps_ω
                for (a, b) in ws.rgpairs
                    rg[a, b, m, n] = zero(ComplexF64)
                    rg[a, b, n, m] = zero(ComplexF64)
                end
                continue
            end
            ωinv = w / (w * w + η * η)      # regularised 1/ω_nm
            if d2H !== nothing
                evn = view(V, :, n); evm = view(V, :, m)
            end
            for (a, b) in ws.rgpairs
                S = zero(ComplexF64)
                for l in 1:Ne
                    ((l == n) || (l == m)) && continue
                    mask_intermediate && mask(k, n, m, l) && continue
                    S += ωdft[m, l] * r[b, l, n] * r[a, m, l] - ωdft[l, n] * r[a, l, n] * r[b, m, l]
                end
                val = im * ωinv * S - (r[a, m, n] * Δ[b, m, n] + r[b, m, n] * Δ[a, m, n]) * ωinv
                # ⟨n|∂a∂bH|m⟩ term (Wang et al. PRB 96, 115147, Eq. 5)
                if d2H !== nothing
                    W = dot(evn, _d2_component(d2H, a, b), evm)
                    val -= im * W * ωinv
                end
                rg[a, b, m, n] = val
                rg[a, b, n, m] = conj(val)
            end
        end
    end
    return nothing
end

# three-band (Eq. S2) and two-band (Eq. S3) sums, split by term
function _chi2_sum_terms!(ws, k, mask::M) where {M}
    Ne, eps_ω, eps_res, ωc = ws.Ne, ws.eps_ω, ws.eps_res, ws.ωc
    ω, f, r, rg, Δ = ws.ω, ws.f, ws.r, ws.rg, ws.Δ
    A, B, C, T, P, PT = ws.A, ws.B, ws.C, ws.terms, ws.pair, ws.pairterm
    nω = length(ωc)
    fill!(A, 0); fill!(B, 0); fill!(C, 0); fill!(T, 0)
    P === nothing || fill!(P, 0)
    PT === nothing || fill!(PT, 0)

    @inbounds for (ic, (a, b, c)) in enumerate(ws.comps)
        for n in 1:Ne, m in 1:Ne
            w_mn = -ω[m, n]
            f_nm = f[m, n]
            abs(w_mn) < eps_ω && continue          # also skips the two-band term, as in the original

            # --- three-band: collect coefficients of each resonant denominator
            r_a_nm = r[a, m, n]
            for l in 1:Ne
                w_ln = -ω[l, n]
                w_ml = ω[l, m]
                abs(w_ln - w_ml) < eps_res && continue
                mask(k, n, m, l) && continue
                p = r_a_nm * (r[b, l, m] * r[c, n, l] + r[c, l, m] * r[b, n, l]) / (w_ln - w_ml)
                A[m, n, ic] += p * 2 * f_nm      # → 1/(ω_mn − 2ω)
                B[l, n, ic] += p * (-f[l, n])    # → 1/(ω_ln − ω)
                C[l, m, ic] += p * f[l, m]       # → 1/(ω_ml − ω)
            end

            # --- two-band
            iszero(f_nm) && continue
            mask(k, n, m, 0) && continue
            r_b_mn = r[b, n, m]; r_c_mn = r[c, n, m]
            s1 = f_nm * 1im * 2 * r_a_nm * (rg[b, c, n, m] + rg[c, b, n, m]) / w_mn
            s2 = f_nm * 1im * (rg[a, c, m, n] * r_b_mn + rg[a, b, m, n] * r_c_mn) / w_mn
            s3 = f_nm * 1im * r_a_nm * (r_b_mn * Δ[c, n, m] + r_c_mn * Δ[b, n, m]) / w_mn^2
            s4 = f_nm * 1im * (rg[b, a, m, n] * r_c_mn + rg[c, a, m, n] * r_b_mn) / (2 * w_mn)
            for iω in 1:nω
                d1 = 1 / (w_mn - ωc[iω])
                d2 = 1 / (w_mn - 2 * ωc[iω])
                tA = s1 * d2
                tB = s2 * d1
                tC = s3 * (d1 - 4 * d2)
                tD = -s4 * d1
                T[iω, 4, ic] += tA
                T[iω, 5, ic] += tB
                T[iω, 6, ic] += tC
                T[iω, 7, ic] += tD
                P === nothing || (P[m, n, iω, ic] += tA + tB + tC + tD)
                if PT !== nothing
                    PT[m, n, iω, 4, ic] += tA; PT[m, n, iω, 5, ic] += tB
                    PT[m, n, iω, 6, ic] += tC; PT[m, n, iω, 7, ic] += tD
                end
            end
        end

        # --- three-band: apply denominators
        for n in 1:Ne, m in 1:Ne
            w_nm = ω[m, n]
            abs(w_nm) < eps_ω && continue
            w_mn = -w_nm
            α = A[m, n, ic]; β = B[m, n, ic]; γ = C[m, n, ic]
            (iszero(α) && iszero(β) && iszero(γ)) && continue
            for iω in 1:nω
                t1 = α / (w_mn - 2 * ωc[iω])
                t2 = β / (w_mn - ωc[iω])
                t3 = γ / (w_nm - ωc[iω])
                T[iω, 1, ic] += t1
                T[iω, 2, ic] += t2
                T[iω, 3, ic] += t3
                if P !== nothing
                    P[m, n, iω, ic] += t1 + t2
                    P[n, m, iω, ic] += t3
                end
                if PT !== nothing
                    PT[m, n, iω, 1, ic] += t1
                    PT[m, n, iω, 2, ic] += t2
                    PT[n, m, iω, 3, ic] += t3
                end
            end
        end
    end
    return nothing
end

"""
    chi2_terms_namedtuple(T) -> NamedTuple (e_2w, e_w1, e_w2, i_A, i_B, i_C, i_D)

Views of a term array `T[iω, term, ic]`; each field is a `[n_ω, n_comp]` matrix.
"""
chi2_terms_namedtuple(T::AbstractArray{<:Any,3}) =
    NamedTuple{CHI2_TERM_NAMES}(ntuple(t -> view(T, :, t, :), N_CHI2_TERMS))

"""
    get_chi2_kpoint_terms(get_hamiltonian, ωvec; comps=[(2,2,2)], kwargs...)

Returns `f(k; band_mask=nothing, mask_intermediate=false, gap_mod=nothing)`, which gives a
NamedTuple `(e_2w, e_w1, e_w2, i_A, i_B, i_C, i_D)` of `[n_ω, n_comp]` arrays at k
(unweighted). The arrays are buffers that the next call overwrites (`copy` them to keep).
The returned function is not thread safe: make one per thread. Keyword arguments as
in `Chi2Workspace`.
"""
function get_chi2_kpoint_terms(get_hamiltonian, ωvec; kwargs...)
    ws = Chi2Workspace(get_hamiltonian, ωvec; kwargs...)
    f(k; band_mask=nothing, mask_intermediate=false, gap_mod=nothing) =
        chi2_terms_namedtuple(chi2_kpoint_terms!(ws, k; band_mask, mask_intermediate, gap_mod))
    return f
end

# ---------------------------------------------------------------------------
# Accumulators
# ---------------------------------------------------------------------------
"""
Accumulators receive every k-point's result in `integrate_chi2_terms`.
To write a new one, subtype `Chi2Accumulator` and define
    _acc_prepare!(acc, ws, nk)     # allocate, given the workspace and the number of k-points
    _acc_local(acc, ws)            # per-thread copy (return `acc` itself if writes never clash)
    _acc_add!(acc, ik, k, w, ws)   # add k-point ik (weight w); results are in ws.terms / ws.pair
    _acc_merge!(acc, local)        # reduce a per-thread copy into acc
and, if it reads ws.pair or ws.pairterm, `_acc_needs(acc)` returning :pair or :pairterm.
"""
abstract type Chi2Accumulator end
_acc_needs(::Chi2Accumulator) = :terms

"""
    TermSum()

Σ_k w(k) · terms(k). After integration, `acc.sum[iω, term, ic]`.
"""
mutable struct TermSum <: Chi2Accumulator
    sum::Array{ComplexF64,3}
    TermSum() = new(zeros(ComplexF64, 0, 0, 0))
end
_acc_prepare!(a::TermSum, ws, nk) = (a.sum = zero(ws.terms); a)
_acc_local(a::TermSum, ws) = (b = TermSum(); b.sum = zero(ws.terms); b)
_acc_add!(a::TermSum, ik, k, w, ws) = (a.sum .+= w .* ws.terms; nothing)
_acc_merge!(a::TermSum, b::TermSum) = (a.sum .+= b.sum; nothing)

"""
    PerKTerms()

Stores every k-point's weighted contribution: `acc.contrib[iω, term, ic, ik] = w(ik)·terms(ik)`,
plus `acc.k[ik]` (fractional) and `acc.w[ik]`. Memory: 16·n_ω·7·n_comp·n_k bytes.
`sum(acc.contrib, dims=4)` equals the TermSum result.
"""
mutable struct PerKTerms <: Chi2Accumulator
    contrib::Array{ComplexF64,4}
    k::Vector{SVector{3,Float64}}
    w::Vector{Float64}
    PerKTerms() = new(zeros(ComplexF64, 0, 0, 0, 0), SVector{3,Float64}[], Float64[])
end
function _acc_prepare!(a::PerKTerms, ws, nk)
    a.contrib = zeros(ComplexF64, size(ws.terms)..., nk)
    a.k = fill(SVector(NaN, NaN, NaN), nk)
    a.w = zeros(nk)
    return a
end
_acc_local(a::PerKTerms, ws) = a                    # each k-point index is written once
function _acc_add!(a::PerKTerms, ik, k, w, ws)
    a.contrib[:, :, :, ik] .= w .* ws.terms
    a.k[ik] = SVector{3,Float64}(k)
    a.w[ik] = w
    return nothing
end
_acc_merge!(a::PerKTerms, b::PerKTerms) = nothing

"""
    PairSum()

Σ_k w(k) · pair(k), with the band-pair attribution rule of `chi2_kpoint_terms!`:
`acc.sum[i, j, iω, ic]` is the part resonant at ω_ij = E_i − E_j.
"""
mutable struct PairSum <: Chi2Accumulator
    sum::Array{ComplexF64,4}
    PairSum() = new(zeros(ComplexF64, 0, 0, 0, 0))
end
_acc_prepare!(a::PairSum, ws, nk) = (a.sum = zero(ws.pair); a)
_acc_local(a::PairSum, ws) = (b = PairSum(); b.sum = zero(ws.pair); b)
_acc_add!(a::PairSum, ik, k, w, ws) = (a.sum .+= w .* ws.pair; nothing)
_acc_merge!(a::PairSum, b::PairSum) = (a.sum .+= b.sum; nothing)
_acc_needs(::PairSum) = :pair

# --- added for Task 2 step 4 (probing_kspace_tools): distance-binned and per-k band-pair data ---
"""
    BinnedPairTerms(bin::Vector{Int}, nbins)

Σ_k w(k) · pairterm(k), summed separately for each bin: k-point ik goes to bin `bin[ik]`
(1…nbins; 0 = skip). `acc.sum[i, j, iω, term, ic, b]`. Summed over bins it is the
k-integrated, pair- and term-resolved χ(2). Used with bins of the distance to the
nodal lines, so the pair/term content of every distance shell is exact.
Memory: 16·N_e²·n_ω·7·n_comp·nbins bytes, once per thread.
"""
mutable struct BinnedPairTerms <: Chi2Accumulator
    bin::Vector{Int}
    nbins::Int
    sum::Array{ComplexF64,6}
    BinnedPairTerms(bin, nbins) = new(collect(Int, bin), nbins, zeros(ComplexF64, 0, 0, 0, 0, 0, 0))
end
_acc_needs(::BinnedPairTerms) = :pairterm
function _acc_prepare!(a::BinnedPairTerms, ws, nk)
    length(a.bin) == nk || error("BinnedPairTerms: $(length(a.bin)) bin indices for $nk k-points")
    a.sum = zeros(ComplexF64, size(ws.pairterm)..., a.nbins)
    return a
end
function _acc_local(a::BinnedPairTerms, ws)
    b = BinnedPairTerms(a.bin, a.nbins)
    b.sum = zeros(ComplexF64, size(a.sum))
    return b
end
function _acc_add!(a::BinnedPairTerms, ik, k, w, ws)
    b = a.bin[ik]
    b == 0 && return nothing
    S = selectdim(a.sum, 6, b)
    S .+= w .* ws.pairterm
    return nothing
end
_acc_merge!(a::BinnedPairTerms, b::BinnedPairTerms) = (a.sum .+= b.sum; nothing)

"""
    PerKPairs(slot::Vector{Int}, ics; T=ComplexF32)

Per-k band-pair data (summed over terms) for selected k-points only: k-point ik with
`slot[ik] > 0` is stored at `acc.data[:, :, :, :, slot[ik]] = w · pair[i, j, iω, ics]`
(element type T). `ics`: indices of the components to keep.
"""
mutable struct PerKPairs{T} <: Chi2Accumulator
    slot::Vector{Int}
    ics::Vector{Int}
    data::Array{T,5}
    PerKPairs(slot, ics; T=ComplexF32) = new{T}(collect(Int, slot), collect(Int, ics), zeros(T, 0, 0, 0, 0, 0))
end
_acc_needs(::PerKPairs) = :pairterm
function _acc_prepare!(a::PerKPairs{T}, ws, nk) where {T}
    length(a.slot) == nk || error("PerKPairs: $(length(a.slot)) slots for $nk k-points")
    Ne, _, nω, _, _ = size(ws.pairterm)
    a.data = zeros(T, Ne, Ne, nω, length(a.ics), maximum(a.slot; init=0))
    return a
end
_acc_local(a::PerKPairs, ws) = a                     # each slot is written once
function _acc_add!(a::PerKPairs, ik, k, w, ws)
    s = a.slot[ik]
    s == 0 && return nothing
    PT = ws.pairterm
    @inbounds for (q, ic) in enumerate(a.ics), iω in axes(PT, 3), j in axes(PT, 2), i in axes(PT, 1)
        x = zero(ComplexF64)
        for t in axes(PT, 4)
            x += PT[i, j, iω, t, ic]
        end
        a.data[i, j, iω, q, s] = w * x
    end
    return nothing
end
_acc_merge!(a::PerKPairs, b::PerKPairs) = nothing

# ---------------------------------------------------------------------------
# k-loop driver
# ---------------------------------------------------------------------------
"""
    kmesh_frac(n1, n2, n3; shift=(0.0, 0.0, 0.0)) -> Vector{SVector{3,Float64}}

Fractional k-points ((i−1+shift₁)/n1, (j−1+shift₂)/n2, (l−1+shift₃)/n3).
`shift=(0,0,0.5)` is the PbTaSe2 mesh of shg_3d.ipynb (Γ-centred in-plane,
half-shifted in k_z); `shift=(0.5,0.5,0.5)` is the GaAs mesh.
"""
kmesh_frac(n1, n2, n3; shift=(0.0, 0.0, 0.0)) =
    vec([SVector((i - 1 + shift[1]) / n1, (j - 1 + shift[2]) / n2, (l - 1 + shift[3]) / n3)
         for i in 1:n1, j in 1:n2, l in 1:n3])

_kw(kweight::Nothing, ik, k, nk) = 1.0 / nk
_kw(kweight::Real, ik, k, nk) = Float64(kweight)
_kw(kweight::AbstractVector, ik, k, nk) = Float64(kweight[ik])
_kw(kweight, ik, k, nk) = Float64(kweight(k))

"""
    integrate_chi2_terms(get_hamiltonian, ωvec, kpts; comps=[(2,2,2)],
                         kweight=nothing, band_mask=nothing, mask_intermediate=false, intermediate_mask=nothing,
                         gap_mod=nothing, accumulators=(TermSum(),), progress=true,
                         Efermi, eps, η, eps_ω, eps_res, scissor, scissor_bands)

Threaded loop over the fractional k-points `kpts`. At each k it calls
`chi2_kpoint_terms!` and passes the result to every accumulator. Returns `accumulators`.

* `kweight`: `nothing` → 1/N_k (the original integration); a number; a vector
  (one weight per k-point); or a function `k -> w`. k-points with w == 0 are skipped.
* `band_mask`, `mask_intermediate`, `intermediate_mask`, `gap_mod`: see `chi2_kpoint_terms!`.
* `get_hamiltonian` must be thread safe (`get_dft_hamiltonian_function_d2` is;
  the plain `get_dft_hamiltonian_function` shares buffers and is not).
"""
function integrate_chi2_terms(get_hamiltonian, ωvec, kpts; comps=[(2,2,2)], kweight=nothing,
                              band_mask=nothing, mask_intermediate::Bool=false, gap_mod=nothing, intermediate_mask=nothing,
                              accumulators=(TermSum(),), progress::Bool=true,
                              Efermi=0.0, eps=0.1, η=0.03, eps_ω=1e-3, eps_res=eps_ω,
                              scissor=0.0, scissor_bands=4)
    pair_resolved = any(a -> _acc_needs(a) == :pair, accumulators)
    pairterm_resolved = any(a -> _acc_needs(a) == :pairterm, accumulators)
    mkws() = Chi2Workspace(get_hamiltonian, ωvec; comps, Efermi, eps, η, eps_ω, eps_res,
                           scissor, scissor_bands, pair_resolved, pairterm_resolved)
    nk = length(kpts)
    nt = Threads.nthreads()
    wss = [mkws() for _ in 1:nt]
    for a in accumulators
        _acc_prepare!(a, wss[1], nk)
    end
    locals = [Tuple(_acc_local(a, wss[t]) for a in accumulators) for t in 1:nt]
    done = Threads.Atomic{Int}(0)
    nnan = Threads.Atomic{Int}(0)
    step = max(1, nk ÷ 10)
    t0 = time()

    Threads.@threads :static for t in 1:nt
        ws, accs = wss[t], locals[t]
        for ik in t:nt:nk
            k = kpts[ik]
            w = _kw(kweight, ik, k, nk)
            if !iszero(w)
                chi2_kpoint_terms!(ws, k; band_mask, mask_intermediate, gap_mod, intermediate_mask)
                if any(isnan, ws.terms)
                    Threads.atomic_add!(nnan, 1)
                    replace!(ws.terms, NaN => 0.0)
                    ws.pair === nothing || replace!(ws.pair, NaN => 0.0)
                    ws.pairterm === nothing || replace!(ws.pairterm, NaN => 0.0)
                end
                for a in accs
                    _acc_add!(a, ik, k, w, ws)
                end
            end
            c = Threads.atomic_add!(done, 1) + 1
            if progress && c % step == 0
                println("  $(c)/$(nk) k-points ($(round(100c / nk; digits=0))%), $(round(time() - t0; digits=1)) s")
            end
        end
    end
    nnan[] > 0 && @warn "NaN encountered at $(nnan[]) k-points (set to 0)"

    for (j, a) in enumerate(accumulators), t in 1:nt
        locals[t][j] === a || _acc_merge!(a, locals[t][j])
    end
    return accumulators
end

"""
    chi2_e_i(T) -> (χe, χi)

From a term array `T[iω, term, ic]` (e.g. `TermSum().sum`), the original χₑ and χᵢ,
each `[n_ω, n_comp]`.
"""
chi2_e_i(T::AbstractArray{<:Any,3}) =
    (dropdims(sum(view(T, :, 1:3, :); dims=2); dims=2), dropdims(sum(view(T, :, 4:7, :); dims=2); dims=2))
