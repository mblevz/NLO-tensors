# sweep_params.jl
#
# Parameter sweep driver for the SHG calculation (eps, eps_ω, η).
#
# Assumes the updated shg_formulas_mgb.jl signature:
#
#   pc.get_shg_integrand(get_H, ωvec, Efermi, eps, η, eps_ω, eps_res, scissor)
#
# NOTE: if you move `scissor` back to slot 6 for backwards compatibility, i.e.
#
#   pc.get_shg_integrand(get_H, ωvec, Efermi, eps, η, scissor, eps_ω, eps_res)
#
# then swap the argument order in the two calls marked SIGNATURE below.
#
# Strategy encoded here:
#   * eps      -> batched into a single BZ pass via a stacked ωvec (free)
#   * eps_ω    -> decade scan, look for a plateau (one BZ pass per value)
#   * η        -> scan, look for a plateau above ~0.2 eV (one BZ pass per value)
#   * quality is scored by symmetry residuals, which are exact constraints:
#         χ^xyz  == 0
#         χ^yyy  == -χ^yxx

using LinearAlgebra
using StaticArrays
using Printf
using Dates
import Photocurrents as pc

BLAS.set_num_threads(1)   # we thread over k, not inside BLAS

# =====================================================================
# BZ summation
# =====================================================================

"""
    make_kgrid(nk, nkz)

Same mesh construction as the notebook: Γ-centred in-plane (preserves C3 and the
in-plane 2-folds), half-shifted along z (preserves σh, avoids the kz = 0, 1/2
mirror planes where the nodal lines live).

Keep this identical between coarse and production meshes — if the coarse mesh
breaks a symmetry the production mesh respects, the symmetry residuals below
measure the mesh, not the parameters.
"""
function make_kgrid(nk, nkz)
    kxvec = range(0.0, step = 1 / nk, length = nk)
    kyvec = range(0.0, step = 1 / nk, length = nk)
    kzvec = range(0.5 / nkz, step = 1 / nkz, length = nkz)
    return kxvec, kyvec, kzvec
end

scrub_nan!(x) = map!(z -> isnan(z) ? zero(z) : z, x, x)

"""
    bz_sum(make_integrand, nω, nk, nkz; threaded=true)

`make_integrand` is a zero-argument factory returning a *fresh* integrand closure.

IMPORTANT: the closure returned by get_shg_integrand captures preallocated
buffers and returns views into them, so it is NOT thread-safe. We build one
integrand per thread.

Returns the total χ = χₑ + χᵢ for each tensor component.
"""
function bz_sum(make_integrand, nω, nk, nkz; threaded = true)
    kxvec, kyvec, kzvec = make_kgrid(nk, nkz)
    kweight = 1 / (nk^2 * nkz)

    nthreads = threaded ? Threads.nthreads() : 1
    integrands = [make_integrand() for _ in 1:nthreads]

    partials = [(zeros(ComplexF64, 2, nω),
                 zeros(ComplexF64, 2, nω),
                 zeros(ComplexF64, 2, nω)) for _ in 1:nthreads]

    kzlist = collect(kzvec)

    Threads.@threads for ikx in 1:nk
        tid = Threads.threadid()
        integrand = integrands[tid]
        sxyz, syyy, syxx = partials[tid]
        kx = kxvec[ikx]
        for ky in kyvec, kz in kzlist
            ixyz, iyyy, iyxx = integrand(SA[kx, ky, kz])
            for x in (ixyz, iyyy, iyxx)
                any(isnan, x) && scrub_nan!(x)
            end
            @. sxyz += kweight * ixyz
            @. syyy += kweight * iyyy
            @. syxx += kweight * iyxx
        end
    end

    sxyz = sum(p[1] for p in partials)
    syyy = sum(p[2] for p in partials)
    syxx = sum(p[3] for p in partials)

    return (xyz = sxyz[1, :] .+ sxyz[2, :],
            yyy = syyy[1, :] .+ syyy[2, :],
            yxx = syxx[1, :] .+ syxx[2, :])
end

# =====================================================================
# eps batching
# =====================================================================

"""
    stack_omega(ωvec, epslist)

eps enters the calculation ONLY through `ωvec .+ im*eps` — `shg_integrand` never
uses it. So every eps value can ride along in a single BZ pass: stack the shifted
frequency vectors end to end and pass `eps = 0.0` to get_shg_integrand.

Only the ω-broadcast cost grows; the expensive per-k work (eigen, rterm, the
O(N³) rg and A/B/C loops) is done once.
"""
stack_omega(ωvec, epslist) = vcat((ωvec .+ im * e for e in epslist)...)

"""
    unstack(χ, j, nω)

Pull out the block belonging to `epslist[j]`.
"""
function unstack(χ, j, nω)
    rng = ((j - 1) * nω + 1):(j * nω)
    return (xyz = χ.xyz[rng], yyy = χ.yyy[rng], yxx = χ.yxx[rng])
end

# =====================================================================
# Scalar quality metrics from exact symmetry constraints
# =====================================================================

"""
    sym_metrics(χ, ωvec; ωmin, ωmax)

For this space group χ^xyz ≡ 0 and χ^yyy = −χ^yxx. Both are exact, so their
violation is a free, unbiased estimate of the residual numerical error — no
reference calculation needed.

Interpretation:
  * residuals rise when regularizers are too SMALL (noise, gauge junk surviving)
  * residuals can look fine when regularizers are too LARGE (smooth but biased)
So pair these with the plateau test — they fail in opposite directions.

Restrict to the ω window you actually care about; the region below ~0.2 eV is
dominated by whatever η is doing and will swamp everything else.
"""
function sym_metrics(χ, ωvec; ωmin = 0.3, ωmax = Inf)
    ω = real.(ωvec)
    m = (ω .>= ωmin) .& (ω .<= ωmax)
    scale = norm(χ.yyy[m])
    return (sym_yyy_yxx = norm(χ.yyy[m] .+ χ.yxx[m]) / scale,
            sym_xyz     = norm(χ.xyz[m]) / scale,
            scale       = scale)
end

"""
    rel_diff(χa, χb, ωvec; ωmin, ωmax)

Relative change between two calculations — use for mesh convergence at fixed
parameters, and for plateau detection between adjacent parameter values.
"""
function rel_diff(χa, χb, ωvec; ωmin = 0.3, ωmax = Inf)
    ω = real.(ωvec)
    m = (ω .>= ωmin) .& (ω .<= ωmax)
    d = 0.0; s = 0.0
    for f in (:xyz, :yyy, :yxx)
        a = getfield(χa, f)[m]; b = getfield(χb, f)[m]
        d += norm(a .- b)^2
        s += norm(b)^2
    end
    return sqrt(d / s)
end

# =====================================================================
# eps floor diagnostic
# =====================================================================

"""
    eps_floor(get_H, nk, nkz; Efermi, nsample, quantile_level, scissorvec)

Estimates how small `eps` is allowed to be on a given mesh.

The broadening must exceed the transition-energy spacing between neighbouring
k-points, eps ≳ |∇_k ω_mn|·Δk — otherwise the Lorentzian samples spikes rather
than a curve, and the BZ sum is noise. This measures that spacing directly by
finite-differencing ω_mn across the actual mesh step, over occupied→empty pairs.

Returns the requested quantile (default 90th) of |Δω_mn| in eV. Treat it as a
floor, not a recommendation: it is mesh-dependent by construction, which is
exactly why a coarse-mesh eps scan will steer you toward too-large a value.
"""
function eps_floor(get_H, nk, nkz; Efermi = 0.0, nsample = 200,
                   quantile_level = 0.9, scissorvec = nothing)
    kxvec, kyvec, kzvec = make_kgrid(nk, nkz)
    hx, hy, hz = 1 / nk, 1 / nk, 1 / nkz
    spreads = Float64[]

    for _ in 1:nsample
        k = SA[rand(kxvec), rand(kyvec), rand(kzvec)]
        E0 = eigvals(Hermitian(get_H(k)[1]))
        scissorvec === nothing || (E0 = E0 .+ scissorvec)
        for (δ, h) in ((SA[1.0, 0.0, 0.0], hx),
                       (SA[0.0, 1.0, 0.0], hy),
                       (SA[0.0, 0.0, 1.0], hz))
            E1 = eigvals(Hermitian(get_H(k .+ h .* δ)[1]))
            scissorvec === nothing || (E1 = E1 .+ scissorvec)
            for n in eachindex(E0), m in eachindex(E0)
                # occupied -> empty only: these are the transitions carrying weight
                (E0[n] <= Efermi && E0[m] > Efermi) || continue
                ω0 = E0[m] - E0[n]
                ω1 = E1[m] - E1[n]
                push!(spreads, abs(ω1 - ω0))
            end
        end
    end

    sort!(spreads)
    idx = clamp(round(Int, quantile_level * length(spreads)), 1, length(spreads))
    return spreads[idx]
end

# =====================================================================
# Sweep drivers
# =====================================================================

"""
    sweep_eps_omega(get_H, ωvec, epslist, eps_ω_list; ...)

One BZ pass per eps_ω value; all eps values ride along inside each pass.
Look for the PLATEAU — the range over which the answer doesn't move — not for a
minimum. eps_ω regularizes a removable singularity, so there is no optimum to
find, only a region of indifference to sit in the middle of.
"""
function sweep_eps_omega(get_H, ωvec, epslist, eps_ω_list;
                         Efermi = 0.0, η = 0.03, nk = 40, nkz = 10,
                         eps_res = nothing, ωmin = 0.3, threaded = true)
    nω = length(ωvec)
    ωstack = stack_omega(ωvec, epslist)
    results = Dict{Tuple{Float64,Float64},Any}()

    for eω in eps_ω_list
        er = eps_res === nothing ? eω : eps_res
        # SIGNATURE: (get_H, ωvec, Efermi, eps, η, eps_ω, eps_res, scissor)
        # eps = 0.0 here because the shift is already baked into ωstack.
        make_int = () -> pc.get_shg_integrand(get_H, ωstack, Efermi, 0.0, η, eω, er, 0.0)
        t = @elapsed χall = bz_sum(make_int, length(ωstack), nk, nkz; threaded = threaded)
        for (j, e) in enumerate(epslist)
            χ = unstack(χall, j, nω)
            results[(e, eω)] = χ
            m = sym_metrics(χ, ωvec; ωmin = ωmin)
            @printf("eps=%.4f  eps_ω=%.1e  |  sym(yyy+yxx)=%.3e  sym(xyz)=%.3e  ‖χyyy‖=%.3e\n",
                    e, eω, m.sym_yyy_yxx, m.sym_xyz, m.scale)
        end
        @printf("  [eps_ω=%.1e done in %.1f s]\n", eω, t)
    end
    return results
end

"""
    sweep_eta(get_H, ωvec, epslist, ηlist; ...)

One BZ pass per η value. η is NOT a free knob: ω²/(ω²+η²) suppresses genuine
interband transitions below ~η and modifies the generalized derivative. The test
to pass is that χ^yyy is flat in η over the ω range of interest. If η still moves
the spectrum at ħω = 2 eV, the problem is upstream and η is masking it.
"""
function sweep_eta(get_H, ωvec, epslist, ηlist;
                   Efermi = 0.0, eps_ω = 1e-3, eps_res = nothing,
                   nk = 40, nkz = 10, ωmin = 0.3, threaded = true)
    nω = length(ωvec)
    ωstack = stack_omega(ωvec, epslist)
    er = eps_res === nothing ? eps_ω : eps_res
    results = Dict{Tuple{Float64,Float64},Any}()

    for η in ηlist
        # SIGNATURE: (get_H, ωvec, Efermi, eps, η, eps_ω, eps_res, scissor)
        make_int = () -> pc.get_shg_integrand(get_H, ωstack, Efermi, 0.0, η, eps_ω, er, 0.0)
        t = @elapsed χall = bz_sum(make_int, length(ωstack), nk, nkz; threaded = threaded)
        for (j, e) in enumerate(epslist)
            χ = unstack(χall, j, nω)
            results[(e, η)] = χ
            m = sym_metrics(χ, ωvec; ωmin = ωmin)
            @printf("eps=%.4f  η=%.4f  |  sym(yyy+yxx)=%.3e  sym(xyz)=%.3e  ‖χyyy‖=%.3e\n",
                    e, η, m.sym_yyy_yxx, m.sym_xyz, m.scale)
        end
        @printf("  [η=%.4f done in %.1f s]\n", η, t)
    end
    return results
end

"""
    plateau_table(results, ωvec, keylist; fixed, ωmin)

Adjacent-value relative differences along one axis of a sweep. A plateau is where
these drop to the noise level and stay there. Print this rather than staring at
200-point spectra.
"""
function plateau_table(results, ωvec, keylist; fixed, ωmin = 0.3)
    println("\n  value        rel. change vs previous")
    prev = nothing
    for v in keylist
        χ = results[(fixed, v)]
        if prev !== nothing
            @printf("  %-12.5g %.3e\n", v, rel_diff(χ, prev, ωvec; ωmin = ωmin))
        else
            @printf("  %-12.5g   —\n", v)
        end
        prev = χ
    end
end

# =====================================================================
# Saving (with parameters actually recorded, and in the filename)
# =====================================================================

function save_run(dir, χ, ωvec; nk, nkz, eps, eps_ω, eps_res, η, Efermi, seedname, C = 1)
    mkpath(dir)
    fname = @sprintf("shg_%dx%dx%d_eps%.3f_epsw%.1e_epsr%.1e_eta%.3f.txt",
                     nk, nk, nkz, eps, eps_ω, eps_res, η)
    path = joinpath(dir, fname)
    open(path, "w") do io
        println(io, "# SHG calculation — PbTaSe2")
        println(io, "# Hamiltonian: $seedname")
        println(io, "# Date: $(Dates.now())")
        println(io, "# k-mesh: $(nk) x $(nk) x $(nkz), Γ-centred in-plane, half-shifted in z")
        println(io, "# eps     = $eps eV")
        println(io, "# eps_ω   = $eps_ω eV")
        println(io, "# eps_res = $eps_res eV")
        println(io, "# η       = $η eV")
        println(io, "# Efermi  = $Efermi eV")
        println(io, "# C       = $C")
        m = sym_metrics(χ, ωvec)
        println(io, "# sym residual (yyy+yxx) = $(m.sym_yyy_yxx)")
        println(io, "# sym residual (xyz)     = $(m.sym_xyz)")
        println(io, "# Columns: ω, χ_xyz, χ_yyy, χ_yxx   (χ = χₑ + χᵢ)")
        for i in eachindex(ωvec)
            println(io, join([real(ωvec[i]), χ.xyz[i], χ.yyy[i], χ.yxx[i]], "\t"))
        end
    end
    return path
end

# =====================================================================
# Example session
# =====================================================================

#=
seedname = "/path/to/w90data"
get_H, nw, Vcell = pc.get_dft_hamiltonian_function(seedname)

Efermi = 5.1615
ωvec   = collect(range(0.01, 3.0; length = 50))   # 50 points is plenty for screening

# --- Step 0: how small can eps be on each mesh? ---
@printf("eps floor @ 40x40x10  : %.4f eV\n", eps_floor(get_H, 40, 10; Efermi = Efermi))
@printf("eps floor @ 100x100x18: %.4f eV\n", eps_floor(get_H, 100, 18; Efermi = Efermi))

epslist = [0.02, 0.03, 0.05, 0.08]

# --- Step 1: eps_ω decade scan on the cheap mesh (~11x cheaper than production) ---
eps_ω_list = [1e-5, 1e-4, 1e-3, 1e-2, 3e-2]
r1 = sweep_eps_omega(get_H, ωvec, epslist, eps_ω_list;
                     Efermi = Efermi, η = 0.03, nk = 40, nkz = 10)
plateau_table(r1, ωvec, eps_ω_list; fixed = 0.05)

# --- Step 2: η scan on the cheap mesh ---
ηlist = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1]
r2 = sweep_eta(get_H, ωvec, epslist, ηlist;
               Efermi = Efermi, eps_ω = 1e-3, nk = 40, nkz = 10)
plateau_table(r2, ωvec, ηlist; fixed = 0.05)

# --- Step 3: confirm at production mesh, 3 values per axis (plateau centre + edges) ---
r3 = sweep_eps_omega(get_H, ωvec, epslist, [1e-4, 1e-3, 1e-2];
                     Efermi = Efermi, η = 0.03, nk = 100, nkz = 18)
r4 = sweep_eta(get_H, ωvec, epslist, [0.01, 0.03, 0.05];
               Efermi = Efermi, eps_ω = 1e-3, nk = 100, nkz = 18)

# --- Step 4: eps floor at production density — mesh convergence at fixed params ---
mk() = () -> pc.get_shg_integrand(get_H, stack_omega(ωvec, epslist), Efermi, 0.0, 0.03,
                                  1e-3, 1e-3, 0.0)
χ_lo = bz_sum(mk(), length(ωvec) * length(epslist), 70,  12)
χ_hi = bz_sum(mk(), length(ωvec) * length(epslist), 100, 18)
for (j, e) in enumerate(epslist)
    @printf("eps=%.3f  70x70x12 vs 100x100x18: %.3e\n", e,
            rel_diff(unstack(χ_lo, j, length(ωvec)), unstack(χ_hi, j, length(ωvec)), ωvec))
end
=#
