# =====================================================================
#  shg_formulas.jl
#
#  Changes relative to original Rodrigo version:
#
#  1. eps_Δ  (NEW, = 1e-4) is now separate from eps_ω. The old line
#         abs(w_ln - w_ml) < eps_ω && continue
#     discarded a FINITE contribution. Because f_nm + f_ln + f_ml == 0
#     identically, the 1/(w_ln - w_ml) prefactor is cancelled by a
#     bracket vanishing linearly in δ = w_ln - w_ml, and the limit is
#         2 * N * (f_ml - f_ln) / (w_mn - 2ω)^2
#     This is now accumulated in A2xyz / A2yyy / A2yxx and read with a
#     SQUARED denominator. Raising eps_ω to 1e-3 made the old `continue`
#     fire on a large fraction of triples, so this fix is required for
#     the eps_ω change to be safe.
#
#  2. @fastmath REMOVED from the χ loop. It licenses reassociation and
#     assumes no Inf/NaN — exactly the guarantees the χₑ + χᵢ
#     cancellation depends on.
#
#  3. Type instability fixed. `f_nm * 1im * 2 * ...` mixed Float64,
#     Complex{Int64} and Int64 in one n-ary product; under @fastmath
#     that became a variadic mul_fast going through promote/convert on
#     a heterogeneous tuple. Replaced with typed constants IM1 / IM2,
#     and w_mn^2 -> w_mn*w_mn.
#
#  4. Denominators hoisted. 1/(w_mn-2ω), 1/(w_mn-ω), 1/(w_nm-ω) depend
#     only on (m,n), not on the tensor component, and were previously
#     recomputed ~21 times per (m,n). Now computed 3 times into d1/d2/d3
#     and reused. The χᵢ terms are regrouped onto the same two
#     denominators:
#         s1/(X) + (s2-s4)/(Y) + s3*(1/Y - 4/X)
#           =  (s1 - 4*s3)/X  +  (s2 - s4 + s3)/Y   ==  P/X + Q/Y
#     and accumulated into P.. / Q.. so χₑ and χᵢ share one final loop.
#     Expect roughly a 5-7x speedup.
#
#  5. eigen(Hermitian(Hk)) instead of eigen(Hk). Guarantees real,
#     ascending eigenvalues and orthonormal eigenvectors. The ascending
#     order is silently assumed by scissorvec[end-3:end].
#
#  6. rgterm_*[n,n] diagonals are now written. Previously left `undef`,
#     i.e. holding garbage from the previous k-point. Harmless only
#     because iszero(f_nm) catches m == n; that stops being true the
#     moment occupations are smeared.
#
#  7. Scissor now applied the Wang et al. way: r_nm is built from the
#     UNSHIFTED eigenvalues (equivalent to renormalising v by
#     ω^S/ω^LDA), while ω and the denominators use the shifted ones.
#     Previously r was suppressed by ω^LDA/ω^S. No-op when scissor = 0;
#     matters for the GaAs benchmark.
#
#  8. make_shg_data() split out, and get_shg_integrand gained an
#     `nbuffers` keyword for thread safety. Default nbuffers = 1
#     reproduces the current single-threaded behaviour exactly.
#
#  NOTE: the returned arrays are reusable buffers, not copies. Your
#  driver must consume them before the next integrand(k) call (an
#  immediate `@. s += kweight * i` is fine). Do NOT use sum(), map(),
#  mapreduce() or hcubature() on this integrand without copying.
# =====================================================================

const IM1 = ComplexF64(0, 1)   # replaces the literal 1im
const IM2 = ComplexF64(0, 2)   # replaces the literal 1im * 2


function compute_generalized_pos_der_tensor!(rmat, ωterm, ωinvterm, ra, rb, Δa, Δb)
    # Compute the entire 3x3xNxN tensor in one macro call.
    # Tullio uses Einstein summation. Because 'p' only appears on the right side,
    # Tullio automatically knows to sum over it.
    @tullio threads=false rmat[m,n] = (
            ωterm[m,l] * ra[l,n] * rb[m,l] -
            ωterm[l,n] * rb[l,n] * ra[m,l]
        )
    @. rmat = im*ωinvterm*rmat - (ra * Δb + rb * Δa) * ωinvterm
    return rmat
end


function shg_integrand(k, get_hamiltonian, ωvec, data, ::Val{Ne}, Efermi=0.0, eps=0.1,
                       scissorvec=zeros(Float64,Ne)) where {Ne}

    # --- Degeneracy threshold -------------------------------------------------
    # r^a_nm is gauge-arbitrary inside a degenerate subspace, so it is zeroed
    # there. Choose eps_ω <~ min(ωvec)/2 and eps_ω << eps (broadening), so that
    # no transition you can resolve is removed. With ωvec starting at 0.01 eV
    # and eps = 0.05 eV, anything up to ~5e-3 is safe. Sweep it and confirm a
    # plateau.
    eps_ω = 1e-3

    # --- Removable-singularity tolerance --------------------------------------
    # Switches to the EXACT δ -> 0 limit of the χₑ bracket (see header note 1).
    # This is not a physical parameter: the result is continuous across it.
    # Truncation error on affected triples ~ δ/|ω_mn - 2ω| <= eps_Δ/(2*eps).
    # Sweep 1e-5 .. 1e-3; the answer should not move.
    eps_Δ = 1e-4

    Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)

    # Hermitian() guarantees real, ascending eigenvalues and an orthonormal
    # eigenbasis. A bare Matrix{ComplexF64} would dispatch to the general
    # (non-Hermitian) solver.
    eigD, eigV = eigen(Hermitian(Hk))

    eigD0 = data.eigD0                  # unshifted energies, used to build r
    @inbounds for n in 1:Ne
        eigD0[n] = eigD[n]
    end
    eigD .+= scissorvec                 # shifted energies, used for ω and f

    # precompute Δterm, ωterm, fterm_mat, rterm_mat
    Δterm     = data.Δterm       # Δ_{nm}   = Δterm[a,m,n]
    ωterm     = data.ωterm       # ω_{nm}   = ωterm[m,n]
    ωinvterm  = data.ωinvterm    # 1/ω_{nm} = ωinvterm[m,n]
    fterm_mat = data.fterm_mat   # f_{nm}   = fterm_mat[m,n]
    rterm_mat = data.rterm_mat   # r_{nm}   = rterm_mat[a,m,n]

    @inbounds for n in 1:Ne
        en  = eigD[n]
        en0 = eigD0[n]
        evn = @view eigV[:, n]
        vnnx, vnny, vnnz = vterm(evn, evn, dHdkx, dHdky, dHdkz)

        # diagonal terms (m == n)
        Δterm[1,n,n] = 0.0; Δterm[2,n,n] = 0.0; Δterm[3,n,n] = 0.0
        ωterm[n,n]    = 1.0   # set to 1 for safe division; zeroed out via r_nn = 0
        ωinvterm[n,n] = 0.0
        fterm_mat[n,n] = 0.0
        rterm_mat[1,n,n] = 0.0 + 0.0im
        rterm_mat[2,n,n] = 0.0 + 0.0im
        rterm_mat[3,n,n] = 0.0 + 0.0im

        # triangular loop over m > n
        for m in (n+1):Ne
            em  = eigD[m]
            em0 = eigD0[m]
            evm = @view eigV[:, m]
            vmmx, vmmy, vmmz = vterm(evm, evm, dHdkx, dHdky, dHdkz)

            f = fterm(en, em, Efermi)

            ω  = en - em
            Δx = (vnnx - vmmx) |> real   # these are real for Hermitian H
            Δy = (vnny - vmmy) |> real
            Δz = (vnnz - vmmz) |> real

            # Previously:
            # if abs(ω) < eps_ω
            #     # degenerate subspace: r^a_nm is gauge-arbitrary, not physical
            #     rx = zero(ComplexF64); ry = zero(ComplexF64); rz = zero(ComplexF64)
            #     ωinvterm[m,n] = 0.0
            #     ωinvterm[n,m] = 0.0
            # else
            #     # NOTE: unshifted energies (en0, em0) on purpose. Scissor is
            #     # applied by renormalising v, which leaves r unchanged.
            #     rx, ry, rz = rterm(en0, em0, evn, evm, dHdkx, dHdky, dHdkz)
            #     ωinvterm[m,n] =  1.0 / ω
            #     ωinvterm[n,m] = -1.0 / ω
            # end
            # New: (replacing the if abs(ω) < eps_ω ... else ... end block)
            ##
            η = 0.03   # eV
            rx, ry, rz = rterm(en0, em0, evn, evm, dHdkx, dHdky, dHdkz)
            sc = ω*ω / (ω*ω + η*η)
            rx *= sc; ry *= sc; rz *= sc
            ωinvterm[m,n] =  1.0 / ω
            ωinvterm[n,m] = -1.0 / ω
            ##
            
            # store
            Δterm[1,m,n] = Δx; Δterm[2,m,n] = Δy; Δterm[3,m,n] = Δz
            ωterm[m,n] = ω
            fterm_mat[m,n] = f
            rterm_mat[1,m,n] = rx; rterm_mat[2,m,n] = ry; rterm_mat[3,m,n] = rz
            # store mirror terms
            Δterm[1,n,m] = -Δx; Δterm[2,n,m] = -Δy; Δterm[3,n,m] = -Δz
            ωterm[n,m] = -ω
            fterm_mat[n,m] = -f
            rterm_mat[1,n,m] = conj(rx)
            rterm_mat[2,n,m] = conj(ry)
            rterm_mat[3,n,m] = conj(rz)
        end
    end

    # ---------------------------------------------------------------------
    # generalized derivative term rg_{nm}
    # ---------------------------------------------------------------------
    rgterm_xy = data.rgterm_xy  # rg_{nm;y}^x = rgterm_xy[m,n]
    rgterm_zx = data.rgterm_zx  # rg_{nm;x}^z
    rgterm_yx = data.rgterm_yx  # rg_{nm;x}^y
    rgterm_yz = data.rgterm_yz  # rg_{nm;z}^y
    rgterm_zy = data.rgterm_zy  # rg_{nm;y}^z
    rgterm_xz = data.rgterm_xz  # rg_{nm;z}^x
    rgterm_yy = data.rgterm_yy  # rg_{nm;y}^y
    rgterm_xx = data.rgterm_xx  # rg_{nm;x}^x

    @inbounds for n in 1:Ne
        # diagonal (was previously left undef, holding stale data)
        rgterm_xy[n,n] = zero(ComplexF64)
        rgterm_zx[n,n] = zero(ComplexF64)
        rgterm_yx[n,n] = zero(ComplexF64)
        rgterm_yz[n,n] = zero(ComplexF64)
        rgterm_zy[n,n] = zero(ComplexF64)
        rgterm_xz[n,n] = zero(ComplexF64)
        rgterm_yy[n,n] = zero(ComplexF64)
        rgterm_xx[n,n] = zero(ComplexF64)

        for m in (n+1):Ne  # triangular loop over m > n
            ω = ωterm[m,n]
            if abs(ω) < eps_ω
                rgterm_xy[m,n] = zero(ComplexF64); rgterm_xy[n,m] = zero(ComplexF64)
                rgterm_zx[m,n] = zero(ComplexF64); rgterm_zx[n,m] = zero(ComplexF64)
                rgterm_yx[m,n] = zero(ComplexF64); rgterm_yx[n,m] = zero(ComplexF64)
                rgterm_yz[m,n] = zero(ComplexF64); rgterm_yz[n,m] = zero(ComplexF64)
                rgterm_zy[m,n] = zero(ComplexF64); rgterm_zy[n,m] = zero(ComplexF64)
                rgterm_xz[m,n] = zero(ComplexF64); rgterm_xz[n,m] = zero(ComplexF64)
                rgterm_yy[m,n] = zero(ComplexF64); rgterm_yy[n,m] = zero(ComplexF64)
                rgterm_xx[m,n] = zero(ComplexF64); rgterm_xx[n,m] = zero(ComplexF64)
                continue
            end

            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]

            rxy = zero(ComplexF64)
            rzx = zero(ComplexF64)
            ryx = zero(ComplexF64)
            ryz = zero(ComplexF64)
            rzy = zero(ComplexF64)
            rxz = zero(ComplexF64)
            ryy = zero(ComplexF64)
            rxx = zero(ComplexF64)

            for l in 1:Ne
                ((l == n) || (l == m)) && continue

                ωlm = ωterm[m,l]
                ωnl = ωterm[l,n]
                rx_nl = rterm_mat[1,l,n]
                rx_lm = rterm_mat[1,m,l]
                ry_nl = rterm_mat[2,l,n]
                ry_lm = rterm_mat[2,m,l]
                rz_nl = rterm_mat[3,l,n]
                rz_lm = rterm_mat[3,m,l]

                rxy += ωlm*ry_nl*rx_lm - ωnl*rx_nl*ry_lm
                rzx += ωlm*rx_nl*rz_lm - ωnl*rz_nl*rx_lm
                ryx += ωlm*rx_nl*ry_lm - ωnl*ry_nl*rx_lm
                ryz += ωlm*rz_nl*ry_lm - ωnl*ry_nl*rz_lm
                rzy += ωlm*ry_nl*rz_lm - ωnl*rz_nl*ry_lm
                rxz += ωlm*rz_nl*rx_lm - ωnl*rx_nl*rz_lm
                ryy += ωlm*ry_nl*ry_lm - ωnl*ry_nl*ry_lm
                rxx += ωlm*rx_nl*rx_lm - ωnl*rx_nl*rx_lm
            end

            # Previously:
            # ωinv = 1.0 / ω
            # New:
            η    = 0.03
            ωinv = ω / (ω*ω + η*η)      # was 1.0/ω

            rxy = IM1*ωinv*rxy - (ry*Δx + rx*Δy)*ωinv
            rzx = IM1*ωinv*rzx - (rx*Δz + rz*Δx)*ωinv
            ryx = IM1*ωinv*ryx - (rx*Δy + ry*Δx)*ωinv
            ryz = IM1*ωinv*ryz - (rz*Δy + ry*Δz)*ωinv
            rzy = IM1*ωinv*rzy - (ry*Δz + rz*Δy)*ωinv
            rxz = IM1*ωinv*rxz - (rz*Δx + rx*Δz)*ωinv
            ryy = IM1*ωinv*ryy - (ry*Δy + ry*Δy)*ωinv
            rxx = IM1*ωinv*rxx - (rx*Δx + rx*Δx)*ωinv

            rgterm_xy[m,n] = rxy; rgterm_xy[n,m] = conj(rxy)
            rgterm_zx[m,n] = rzx; rgterm_zx[n,m] = conj(rzx)
            rgterm_yx[m,n] = ryx; rgterm_yx[n,m] = conj(ryx)
            rgterm_yz[m,n] = ryz; rgterm_yz[n,m] = conj(ryz)
            rgterm_zy[m,n] = rzy; rgterm_zy[n,m] = conj(rzy)
            rgterm_xz[m,n] = rxz; rgterm_xz[n,m] = conj(rxz)
            rgterm_yy[m,n] = ryy; rgterm_yy[n,m] = conj(ryy)
            rgterm_xx[m,n] = rxx; rgterm_xx[n,m] = conj(rxx)
        end
    end

    # ---------------------------------------------------------------------
    # coefficient matrices
    # ---------------------------------------------------------------------
    fill!(data.result_xyz, 0.0 + 0.0im)
    χₑxyz = @view data.result_xyz[1, :]
    χᵢxyz = @view data.result_xyz[2, :]
    fill!(data.result_yyy, 0.0 + 0.0im)
    χₑyyy = @view data.result_yyy[1, :]
    χᵢyyy = @view data.result_yyy[2, :]
    fill!(data.result_yxx, 0.0 + 0.0im)
    χₑyxx = @view data.result_yxx[1, :]
    χᵢyxx = @view data.result_yxx[2, :]

    # χₑ coefficients. Slot [i,j] is read in the final loop with:
    #   A, A2 -> ω_ij - 2ω   (A2 with a SQUARED denominator)
    #   B     -> ω_ij -  ω
    #   C     -> ω_ji -  ω
    Axyz = data.Axyz;  Bxyz = data.Bxyz;  Cxyz = data.Cxyz;  A2xyz = data.A2xyz
    Ayyy = data.Ayyy;  Byyy = data.Byyy;  Cyyy = data.Cyyy;  A2yyy = data.A2yyy
    Ayxx = data.Ayxx;  Byxx = data.Byxx;  Cyxx = data.Cyxx;  A2yxx = data.A2yxx
    for M in (Axyz, Bxyz, Cxyz, A2xyz, Ayyy, Byyy, Cyyy, A2yyy, Ayxx, Byxx, Cyxx, A2yxx)
        fill!(M, 0.0 + 0.0im)
    end

    # χᵢ coefficients, regrouped onto the same two denominators:
    #   P -> ω_mn - 2ω     Q -> ω_mn - ω
    Pxyz = data.Pxyz;  Qxyz = data.Qxyz
    Pyyy = data.Pyyy;  Qyyy = data.Qyyy
    Pyxx = data.Pyxx;  Qyxx = data.Qyxx
    for M in (Pxyz, Qxyz, Pyyy, Qyyy, Pyxx, Qyxx)
        fill!(M, 0.0 + 0.0im)
    end

    @inbounds for n in 1:Ne
        for m in 1:Ne
            rx_nm = rterm_mat[1,m,n]
            w_mn  = -ωterm[m,n]
            f_nm  = fterm_mat[m,n]

            abs(w_mn) < eps_ω && continue  # skip if bands are too close

            for l in 1:Ne
                w_ln = -ωterm[l,n]
                w_ml =  ωterm[l,m]

                ry_ml = rterm_mat[2,l,m]
                rz_ln = rterm_mat[3,l,n] |> conj
                rz_ml = rterm_mat[3,l,m]
                ry_ln = rterm_mat[2,l,n] |> conj
                f_ln  = -fterm_mat[l,n]
                f_ml  =  fterm_mat[l,m]

                ry_nm = rterm_mat[2,m,n]
                rx_ml = rterm_mat[1,l,m]
                rx_ln = rterm_mat[1,n,l]

                # numerators N = r^a_nm (r^b_ml r^c_ln + r^c_ml r^b_ln)
                num_xyz = rx_nm * (ry_ml*rz_ln + rz_ml*ry_ln)
                num_yyy = ry_nm * (ry_ml*ry_ln + ry_ml*ry_ln)
                num_yxx = ry_nm * (rx_ml*rx_ln + rx_ml*rx_ln)

                Δw = w_ln - w_ml

                if abs(Δw) < eps_Δ
                    # Removable singularity. Since f_nm + f_ln + f_ml == 0, the
                    # 1/Δw prefactor is cancelled by a bracket vanishing
                    # linearly in Δw. Exact limit:
                    #     2 * N * (f_ml - f_ln) / (w_mn - 2ω)^2
                    g = 2 * (f_ml - f_ln)
                    A2xyz[m,n] += num_xyz * g
                    A2yyy[m,n] += num_yyy * g
                    A2yxx[m,n] += num_yxx * g
                else
                    invΔw = 1.0 / Δw
                    pxyz = num_xyz * invΔw
                    pyyy = num_yyy * invΔw
                    pyxx = num_yxx * invΔw

                    Axyz[m,n] += pxyz * (2 * f_nm)   # -> 1/(w_mn - 2ω)
                    Bxyz[l,n] += pxyz * f_ln         # -> 1/(w_ln -  ω)
                    Cxyz[l,m] += pxyz * f_ml         # -> 1/(w_ml -  ω)

                    Ayyy[m,n] += pyyy * (2 * f_nm)
                    Byyy[l,n] += pyyy * f_ln
                    Cyyy[l,m] += pyyy * f_ml

                    Ayxx[m,n] += pyxx * (2 * f_nm)
                    Byxx[l,n] += pyxx * f_ln
                    Cyxx[l,m] += pyxx * f_ml
                end
            end

            # ---- intraband term χᵢ ----
            iszero(f_nm) && continue  # skip if f_nm == 0

            ryz_mn = rgterm_yz[m,n] |> conj
            rzy_mn = rgterm_zy[m,n] |> conj
            rxz_nm = rgterm_xz[m,n]
            ry_mn  = rterm_mat[2,m,n] |> conj
            rxy_nm = rgterm_xy[m,n]
            rz_mn  = rterm_mat[3,m,n] |> conj
            Δz_mn  = -Δterm[3,m,n]
            Δy_mn  = -Δterm[2,m,n]
            ryx_nm = rgterm_yx[m,n]
            rzx_nm = rgterm_zx[m,n]

            ry_nm  = rterm_mat[2,m,n]
            ryy_nm = rgterm_yy[m,n]
            ryy_mn = rgterm_yy[n,m]
            rx_mn  = rterm_mat[1,n,m]
            Δx_mn  = Δterm[1,n,m]
            rxx_mn = rgterm_xx[n,m]

            inv_w   = 1.0 / w_mn
            inv_w2  = inv_w * inv_w

            # frequency-independent scalars (typed complex constants, no
            # Complex{Int64} / Int64 in the product chain)
            s1xyz = f_nm * IM2 * rx_nm * (ryz_mn + rzy_mn) * inv_w
            s2xyz = f_nm * IM1 * (rxz_nm*ry_mn + rxy_nm*rz_mn) * inv_w
            s3xyz = f_nm * IM1 * rx_nm * (ry_mn*Δz_mn + rz_mn*Δy_mn) * inv_w2
            s4xyz = f_nm * IM1 * (ryx_nm*rz_mn + rzx_nm*ry_mn) * (0.5 * inv_w)

            s1yyy = f_nm * IM2 * ry_nm * (ryy_mn + ryy_mn) * inv_w
            s2yyy = f_nm * IM1 * (ryy_nm*ry_mn + ryy_nm*ry_mn) * inv_w
            s3yyy = f_nm * IM1 * ry_nm * (ry_mn*Δy_mn + ry_mn*Δy_mn) * inv_w2
            s4yyy = f_nm * IM1 * (ryy_nm*ry_mn + ryy_nm*ry_mn) * (0.5 * inv_w)

            s1yxx = f_nm * IM2 * ry_nm * (rxx_mn + rxx_mn) * inv_w
            s2yxx = f_nm * IM1 * (ryx_nm*rx_mn + ryx_nm*rx_mn) * inv_w
            s3yxx = f_nm * IM1 * ry_nm * (rx_mn*Δx_mn + rx_mn*Δx_mn) * inv_w2
            s4yxx = f_nm * IM1 * (rxy_nm*rx_mn + rxy_nm*rx_mn) * (0.5 * inv_w)

            # regroup:  s1/X + (s2-s4)/Y + s3*(1/Y - 4/X)
            #        =  (s1 - 4 s3)/X  +  (s2 - s4 + s3)/Y
            Pxyz[m,n] = s1xyz - 4*s3xyz
            Qxyz[m,n] = s2xyz - s4xyz + s3xyz

            Pyyy[m,n] = s1yyy - 4*s3yyy
            Qyyy[m,n] = s2yyy - s4yyy + s3yyy

            Pyxx[m,n] = s1yxx - 4*s3yxx
            Qyxx[m,n] = s2yxx - s4yxx + s3yxx
        end
    end

    # ---------------------------------------------------------------------
    # single frequency pass: 3 divisions per (m,n), shared by all components
    # ---------------------------------------------------------------------
    d1 = data.d1   # 1/(w_mn - 2ω)
    d2 = data.d2   # 1/(w_mn -  ω)
    d3 = data.d3   # 1/(w_nm -  ω)

    @inbounds for n in 1:Ne
        for m in 1:Ne
            w_nm = ωterm[m,n]              # = ω_nm
            abs(w_nm) < eps_ω && continue  # skip if bands are too close
            w_mn = -w_nm                   # = ω_mn

            @. d1 = 1.0 / (w_mn - 2.0*ωvec)
            @. d2 = 1.0 / (w_mn -     ωvec)
            @. d3 = 1.0 / (w_nm -     ωvec)

            axyz = Axyz[m,n]; bxyz = Bxyz[m,n]; cxyz = Cxyz[m,n]; a2xyz = A2xyz[m,n]
            pxyz = Pxyz[m,n]; qxyz = Qxyz[m,n]
            @. χₑxyz += axyz*d1 + bxyz*d2 + cxyz*d3 + a2xyz*d1*d1
            @. χᵢxyz += pxyz*d1 + qxyz*d2

            ayyy = Ayyy[m,n]; byyy = Byyy[m,n]; cyyy = Cyyy[m,n]; a2yyy = A2yyy[m,n]
            pyyy = Pyyy[m,n]; qyyy = Qyyy[m,n]
            @. χₑyyy += ayyy*d1 + byyy*d2 + cyyy*d3 + a2yyy*d1*d1
            @. χᵢyyy += pyyy*d1 + qyyy*d2

            ayxx = Ayxx[m,n]; byxx = Byxx[m,n]; cyxx = Cyxx[m,n]; a2yxx = A2yxx[m,n]
            pyxx = Pyxx[m,n]; qyxx = Qyxx[m,n]
            @. χₑyxx += ayxx*d1 + byxx*d2 + cyxx*d3 + a2yxx*d1*d1
            @. χᵢyxx += pyxx*d1 + qyxx*d2
        end
    end

    return data.result_xyz, data.result_yyy, data.result_yxx
end


"""
    make_shg_data(Ne, Nω)

Allocate one full set of scratch buffers for `shg_integrand`. One set per
thread if you parallelise the k-loop.
"""
function make_shg_data(Ne::Integer, Nω::Integer)
    return (
        eigD0     = Vector{Float64}(undef, Ne),
        Δterm     = Array{Float64}(undef, 3, Ne, Ne),
        ωterm     = Array{Float64}(undef, Ne, Ne),
        ωinvterm  = Array{Float64}(undef, Ne, Ne),
        fterm_mat = Array{Float64}(undef, Ne, Ne),
        rterm_mat = Array{ComplexF64}(undef, 3, Ne, Ne),

        rgterm_xy = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_zx = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_yx = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_yz = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_zy = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_xz = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_yy = Array{ComplexF64}(undef, Ne, Ne),
        rgterm_xx = Array{ComplexF64}(undef, Ne, Ne),

        Axyz = zeros(ComplexF64, Ne, Ne), Bxyz = zeros(ComplexF64, Ne, Ne),
        Cxyz = zeros(ComplexF64, Ne, Ne), A2xyz = zeros(ComplexF64, Ne, Ne),
        Ayyy = zeros(ComplexF64, Ne, Ne), Byyy = zeros(ComplexF64, Ne, Ne),
        Cyyy = zeros(ComplexF64, Ne, Ne), A2yyy = zeros(ComplexF64, Ne, Ne),
        Ayxx = zeros(ComplexF64, Ne, Ne), Byxx = zeros(ComplexF64, Ne, Ne),
        Cyxx = zeros(ComplexF64, Ne, Ne), A2yxx = zeros(ComplexF64, Ne, Ne),

        Pxyz = zeros(ComplexF64, Ne, Ne), Qxyz = zeros(ComplexF64, Ne, Ne),
        Pyyy = zeros(ComplexF64, Ne, Ne), Qyyy = zeros(ComplexF64, Ne, Ne),
        Pyxx = zeros(ComplexF64, Ne, Ne), Qyxx = zeros(ComplexF64, Ne, Ne),

        d1 = Vector{ComplexF64}(undef, Nω),
        d2 = Vector{ComplexF64}(undef, Nω),
        d3 = Vector{ComplexF64}(undef, Nω),

        result_xyz = zeros(ComplexF64, 2, Nω),
        result_yyy = zeros(ComplexF64, 2, Nω),
        result_yxx = zeros(ComplexF64, 2, Nω),
    )
end


"""
    get_shg_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1, scissor=0.0;
                      nbuffers=1)

Returns `integrand(k)` giving `(result_xyz, result_yyy, result_yxx)`, each a
`2 x length(ωvec)` matrix with row 1 = χₑ and row 2 = χᵢ.

The returned arrays are REUSED buffers. Consume them before the next call.

For a threaded k-loop, pass `nbuffers = Threads.nthreads()` and use
`Threads.@threads :static`, with one accumulator per thread.
"""
function get_shg_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1, scissor=0.0;
                           nbuffers::Int=1)
    Hk, _, _, _ = get_hamiltonian(SVector{3,Float64}(0.0, 0.0, 0.0))
    Ne = size(Hk, 1)

    # WARNING: "last 4 bands" is a GaAs-specific heuristic (4 valence + 4
    # conduction in an sp3 Wannier set). It is meaningless for a semimetal or
    # any entangled manifold. Keep scissor = 0 for PbTaSe2.
    scissorvec = zeros(Float64, Ne)
    if !iszero(scissor)
        Ne >= 4 || error("scissor requested but Ne < 4")
        scissorvec[end-3:end] .= scissor
        @warn "scissor = $scissor applied to the last 4 of $Ne bands — verify this is what you want" maxlog=1
    end

    ωvecc = ωvec .+ im * eps   # complex frequencies, broadening folded in
    Nω = length(ωvecc)

    if nbuffers == 1
        data = make_shg_data(Ne, Nω)
        integrand(k) = shg_integrand(k, get_hamiltonian, ωvecc, data, Val(Ne),
                                     Efermi, eps, scissorvec)
        return integrand
    else
        bufs = [make_shg_data(Ne, Nω) for _ in 1:nbuffers]
        integrand_mt(k) = shg_integrand(k, get_hamiltonian, ωvecc,
                                        bufs[Threads.threadid()], Val(Ne),
                                        Efermi, eps, scissorvec)
        return integrand_mt
    end
end
