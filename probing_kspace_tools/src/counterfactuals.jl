"""
probing_kspace_tools/src/counterfactuals.jl: the band-mask and gap-opening rules of Tasks 3 and 4a, for scripts
that need them (task3_robustness.jl). Same definitions as in scripts/task34_counterfactuals.jl (which keeps its
own copy, so its validated results stay reproducible as they are).

Not part of the Photocurrents module; include it from a script after `import Photocurrents as pc`.
"""

using LinearAlgebra

"""
    maskkw(B, kind) -> NamedTuple of keyword arguments for pc.integrate_chi2_terms

kind "all": the bands B are removed completely (band_mask on n, m, l and mask_intermediate = true).
kind "intermediate": B removed only as the intermediate state p of Eq. S5 (intermediate_mask).
"""
maskkw(B, kind) = kind == "all" ?
    (; band_mask=(k, n, m, l) -> (n in B || m in B || l in B), mask_intermediate=true) :
    kind == "intermediate" ? (; intermediate_mask=(k, n, m, p) -> p in B) : error("mask kind $kind")

"""
    make_gapmod(Δ, pairs, window, EF) -> gap_mod(k, E, V)

For each pair (a, b) in `pairs` with E_b − E_a < Δ, set E_a, E_b to midpoint ∓ Δ/2. With pairs = :window,
scan adjacent pairs (n, n+1) with both energies within EF ± window; an opened pair is not reused.
"""
function make_gapmod(Δ, pairs, window, EF)
    function gm(k, E, V)
        if pairs === :window
            n = 1
            while n < length(E)
                if abs(E[n] - EF) < window && abs(E[n+1] - EF) < window && E[n+1] - E[n] < Δ
                    mid = (E[n] + E[n+1]) / 2; E[n] = mid - Δ / 2; E[n+1] = mid + Δ / 2
                    n += 2
                else
                    n += 1
                end
            end
        else
            for (a, b) in pairs
                if E[b] - E[a] < Δ
                    mid = (E[a] + E[b]) / 2; E[a] = mid - Δ / 2; E[b] = mid + Δ / 2
                end
            end
        end
        return nothing
    end
    return gm
end

"Per-k flags of a gap change on kp: (energies altered, an occupation changed, band order changed)."
function gap_stats(H, kp, gm, EF)
    n = length(kp)
    alt = falses(n); occ = falses(n); ord = falses(n)
    Threads.@threads for i in 1:n
        E = eigvals(Hermitian(Matrix(H(kp[i])[1])))
        E2 = copy(E); gm(kp[i], E2, nothing)
        alt[i] = E2 != E
        occ[i] = any((E .<= EF) .!= (E2 .<= EF))
        ord[i] = !issorted(E2)
    end
    return alt, occ, ord
end
