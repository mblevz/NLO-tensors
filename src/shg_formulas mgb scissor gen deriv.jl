""" Changes relative to original Rodrigo version:
1. η        ~ 50 meV :  Protects against 1/ω singularities in the rg_{nm} term
"""

"""
Parameters to consider for convergence:
Thresholding:
    eps_ω:   |w_nm| < eps_ω: Degeneracy threshold. Skips calculations for bands that are too close. Used to zero out degenerate bands in the rg_{nm} term
    eps_res: |w_ln - w_ml| < eps_res: Resonance threshold. Skips calculations for bands that are too close. Used to skip calculations for 2E_l - E_n - E_m is too small
Broadening:
    η:       ωinv = ω / (ω*ω + η*η): Protects against 1/ω singularities in the rg_{nm} term
    eps:     ωvec = ωvec .+ im * eps: Adds imaginary part. Broadening. Absolutely required. 
"""

function compute_generalized_pos_der_tensor!(rmat, ωterm, ωinvterm,ra, rb, Δa, Δb)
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

function shg_integrand(k, get_hamiltonian, ωvec, data, ::Val{Ne}, Efermi=0.0, eps=0.1, η = 0.03,  eps_ω = 1e-3, eps_res = eps_ω, scissorvec=zeros(Float64,Ne)) where {Ne}
 # --- Degeneracy threshold -------------------------------------------------
    # r^a_nm is gauge-arbitrary inside a degenerate subspace, so it is zeroed
    # there. Choose eps_ω <~ min(ωvec)/2 and eps_ω << eps (broadening), so that
    # no transition you can resolve is removed. With ωvec starting at 0.01 eV
    # and eps = 0.05 eV, anything up to ~5e-3 is safe. Sweep it and confirm a
    # plateau.
    # eps_ω = 1e-3
    Hout = get_hamiltonian(k)
    Hk, dHdkx, dHdky, dHdkz = Hout
    d2H = length(Hout) >= 5 ? Hout[5] : nothing   # ∂a∂bH (only from get_dft_hamiltonian_function_d2)

    #Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)
    # apply scissor correction, hard coded for 8-band GaAs example
    eigD .+= scissorvec

    # precompute Δterm, ωterm, fterm_mat, rterm_mat
    Δterm = data.Δterm  # Δ_{nm} = Δterm[a,m,n]
    ωterm = data.ωterm  # ω_{nm} = ωterm[m,n]
    ωterm_dft = data.ωterm_dft  # unshifted (DFT) ω_{nm} = ωterm_dft[m,n], for scissor correction
    ωinvterm = data.ωinvterm  # 1/ω_{nm} = ωinvterm[m,n]
    fterm_mat = data.fterm_mat  # f_{nm} = fterm_mat[m,n]
    rterm_mat = data.rterm_mat  # r_{nm} = rterm_mat[a,m,n]
    @inbounds for n in 1:Ne
        en = eigD[n]
        evn = @view eigV[:, n]
        vnnx,vnny,vnnz = vterm(evn,evn,dHdkx,dHdky,dHdkz)

        # diagonal terms (m == n)
        Δterm[1,n,n] = 0.0; Δterm[2,n,n] = 0.0; Δterm[3,n,n] = 0.0
        ωterm[n,n] = 1.0  # set to 1 for safe division; will be zeroed out later
        ωterm_dft[n,n] = 0.0
        ωinvterm[n,n] = 0.0 # set to zero to zero out diagonals
        fterm_mat[n,n] = 0.0
        rterm_mat[1,n,n] = 0.0 + 0.0im 
        rterm_mat[2,n,n] = 0.0 + 0.0im
        rterm_mat[3,n,n] = 0.0 + 0.0im
        # triangular loop over m>n
        for m in (n+1):Ne
            em = eigD[m]
            evm = @view eigV[:, m]
            vmmx,vmmy,vmmz = vterm(evm,evm,dHdkx,dHdky,dHdkz)

            f = fterm(en, em, Efermi)

            ω = en - em
            Δx =  (vnnx - vmmx) |> real   # these are real for Hermitian H
            Δy =  (vnny - vmmy) |> real
            Δz =  (vnnz - vmmz) |> real
            # Scissor is applied to the energies, but not to the velocity matrix elements:
            rx, ry, rz = rterm(en - scissorvec[n], em - scissorvec[m], evn, evm, dHdkx, dHdky, dHdkz)

            ω_dft = ω - (scissorvec[n] - scissorvec[m])
            ωterm_dft[m,n] =  ω_dft
            ωterm_dft[n,m] = -ω_dft

            # protect against singularities in the r_{nm} term, which can occur when ω_{nm} is small
            # η = 0.03   # eV
            # sc = ω*ω / (ω*ω + η*η)
            # use the unshifted energies:
            sc = ω_dft*ω_dft / (ω_dft*ω_dft + η*η)
            rx *= sc; ry *= sc; rz *= sc
            ωinvterm[m,n] =  1.0 / ω
            ωinvterm[n,m] = -1.0 / ω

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

    # generalized derivarive term rg_{nm}
    rgterm_xy = data.rgterm_xy  # rg_{nm;y}^x = rgterm_xy[m,n]
    rgterm_zx = data.rgterm_zx  # rg_{nm;x}^z
    rgterm_yx = data.rgterm_yx  # rg_{nm;x}^y
    rgterm_yz = data.rgterm_yz  # rg_{nm;z}^y
    rgterm_zy = data.rgterm_zy  # rg_{nm;y}^z
    rgterm_xz = data.rgterm_xz  # rg_{nm;z}^x
    rgterm_yy = data.rgterm_yy  # rg_{nm;y}^y
    rgterm_xx = data.rgterm_xx  # rg_{nm;x}^x
    @inbounds for n in 1:Ne
        for m in (n+1):Ne  # triangular loop over m>n
            # unpack
            ω = ωterm_dft[m,n]
            if abs(ω) < eps_ω  # iszero(ω)
                # avoid division by zero
                rgterm_xy[m,n] = zero(ComplexF64)
                rgterm_xy[n,m] = zero(ComplexF64)   # mirror term

                rgterm_zx[m,n] = zero(ComplexF64)
                rgterm_zx[n,m] = zero(ComplexF64)   # mirror term

                rgterm_yx[m,n] = zero(ComplexF64)
                rgterm_yx[n,m] = zero(ComplexF64)   # mirror term

                rgterm_yz[m,n] = zero(ComplexF64)
                rgterm_yz[n,m] = zero(ComplexF64)   # mirror term

                rgterm_zy[m,n] = zero(ComplexF64)
                rgterm_zy[n,m] = zero(ComplexF64)   # mirror term

                rgterm_xz[m,n] = zero(ComplexF64)
                rgterm_xz[n,m] = zero(ComplexF64)   # mirror term

                rgterm_yy[m,n] = zero(ComplexF64)
                rgterm_yy[n,m] = zero(ComplexF64)   # mirror term

                rgterm_xx[m,n] = zero(ComplexF64)
                rgterm_xx[n,m] = zero(ComplexF64)   # mirror term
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
                # unpack
                ωlm = ωterm_dft[m,l]
                ωnl = ωterm_dft[l,n]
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
            # Protect against 1/ω singularities in the rg_{nm} term:
            # η    = 0.03
            ωinv = ω / (ω*ω + η*η)      # was 1.0/ω

            rxy = im*ωinv*rxy - (ry*Δx + rx*Δy)*ωinv
            rzx = im*ωinv*rzx - (rx*Δz + rz*Δx)*ωinv
            ryx = im*ωinv*ryx - (rx*Δy + ry*Δx)*ωinv
            ryz = im*ωinv*ryz - (rz*Δy + ry*Δz)*ωinv
            rzy = im*ωinv*rzy - (ry*Δz + rz*Δy)*ωinv
            rxz = im*ωinv*rxz - (rz*Δx + rx*Δz)*ωinv
            ryy = im*ωinv*ryy - (ry*Δy + ry*Δy)*ωinv
            rxx = im*ωinv*rxx - (rx*Δx + rx*Δx)*ωinv

            # ⟨n|∂a∂bH|m⟩ term (Wang et al. PRB 96, 115147, Eq. 5): nonzero in Wannier/TB models (p ≠ m v)
            # r^b_{nm;a} += -i W^{ab}_{nm} / ω_nm, with W^{ab} = U† ∂a∂bH U symmetric in (a,b), DFT ω_nm
            if d2H !== nothing
                evn = @view eigV[:, n]; evm = @view eigV[:, m]
                Wxy = dot(evn, d2H.xy, evm); Wxz = dot(evn, d2H.xz, evm); Wyz = dot(evn, d2H.yz, evm)
                Wxx = dot(evn, d2H.xx, evm); Wyy = dot(evn, d2H.yy, evm)
                rxy -= im*Wxy*ωinv;  ryx -= im*Wxy*ωinv
                rxz -= im*Wxz*ωinv;  rzx -= im*Wxz*ωinv
                ryz -= im*Wyz*ωinv;  rzy -= im*Wyz*ωinv
                rxx -= im*Wxx*ωinv;  ryy -= im*Wyy*ωinv
            end

            rgterm_xy[m,n] = rxy;
            rgterm_xy[n,m] = conj(rxy)    # mirror term

            rgterm_zx[m,n] = rzx
            rgterm_zx[n,m] = conj(rzx)    # mirror term

            rgterm_yx[m,n] = ryx
            rgterm_yx[n,m] = conj(ryx)    # mirror term

            rgterm_yz[m,n] = ryz
            rgterm_yz[n,m] = conj(ryz)    # mirror term

            rgterm_zy[m,n] = rzy
            rgterm_zy[n,m] = conj(rzy)    # mirror term

            rgterm_xz[m,n] = rxz
            rgterm_xz[n,m] = conj(rxz)    # mirror term

            rgterm_yy[m,n] = ryy
            rgterm_yy[n,m] = conj(ryy)    # mirror term

            rgterm_xx[m,n] = rxx
            rgterm_xx[n,m] = conj(rxx)    # mirror term
        end
    end
    #= compute_generalized_pos_der_tensor!(rgterm_xy, ωterm, ωinvterm,
                                        @view(rterm_mat[2,:,:]), 
                                        @view(rterm_mat[1,:,:]),
                                        @view(Δterm[2,:,:]),
                                        @view(Δterm[1,:,:]))
    compute_generalized_pos_der_tensor!(rgterm_zx, ωterm, ωinvterm,
                                        @view(rterm_mat[1,:,:]), 
                                        @view(rterm_mat[3,:,:]),
                                        @view(Δterm[1,:,:]),
                                        @view(Δterm[3,:,:]))
    compute_generalized_pos_der_tensor!(rgterm_yx, ωterm, ωinvterm,
                                        @view(rterm_mat[1,:,:]), 
                                        @view(rterm_mat[2,:,:]),
                                        @view(Δterm[1,:,:]),
                                        @view(Δterm[2,:,:]))
    compute_generalized_pos_der_tensor!(rgterm_yz, ωterm, ωinvterm,
                                        @view(rterm_mat[3,:,:]), 
                                        @view(rterm_mat[2,:,:]),
                                        @view(Δterm[3,:,:]),
                                        @view(Δterm[2,:,:]))
    compute_generalized_pos_der_tensor!(rgterm_zy, ωterm, ωinvterm,
                                        @view(rterm_mat[2,:,:]), 
                                        @view(rterm_mat[3,:,:]),
                                        @view(Δterm[2,:,:]),
                                        @view(Δterm[3,:,:]))
    compute_generalized_pos_der_tensor!(rgterm_xz, ωterm, ωinvterm,
                                        @view(rterm_mat[3,:,:]), 
                                        @view(rterm_mat[1,:,:]),
                                        @view(Δterm[3,:,:]),
                                        @view(Δterm[1,:,:])) =#

    # compute intra χₑ and interbands χᵢ
    fill!(data.result_xyz, 0.0 + 0.0im)
    χₑxyz = @view data.result_xyz[1, :]
    χᵢxyz = @view data.result_xyz[2, :]
    fill!(data.result_yyy, 0.0 + 0.0im)
    χₑyyy = @view data.result_yyy[1, :]
    χᵢyyy = @view data.result_yyy[2, :]
    fill!(data.result_yxx, 0.0 + 0.0im)
    χₑyxx = @view data.result_yxx[1, :]
    χᵢyxx = @view data.result_yxx[2, :]
    # Coefficient matrices
    Axyz = data.Axyz  # coeffs for 1/(w_mn - 2ω)
    Bxyz = data.Bxyz  # coeffs for 1/(w_ln - ω)
    Cxyz = data.Cxyz  # coeffs for 1/(w_ml - ω)
    fill!(Axyz, 0.0 + 0.0im)
    fill!(Bxyz, 0.0 + 0.0im)
    fill!(Cxyz, 0.0 + 0.0im)
    Ayyy = data.Ayyy  # coeffs for 1/(w_mn - 2ω)
    Byyy = data.Byyy  # coeffs for 1/(w_ln - ω)
    Cyyy = data.Cyyy  # coeffs for 1/(w_ml - ω)
    fill!(Ayyy, 0.0 + 0.0im)
    fill!(Byyy, 0.0 + 0.0im)
    fill!(Cyyy, 0.0 + 0.0im)
    Ayxx = data.Ayxx  # coeffs for 1/(w_mn - 2ω)
    Byxx = data.Byxx  # coeffs for 1/(w_ln - ω)
    Cyxx = data.Cyxx  # coeffs for 1/(w_ml - ω)
    fill!(Ayxx, 0.0 + 0.0im)
    fill!(Byxx, 0.0 + 0.0im)
    fill!(Cyxx, 0.0 + 0.0im)
    @inbounds @fastmath for n in 1:Ne
        for m in 1:Ne
            # unpack
            rx_nm = rterm_mat[1,m,n]
            w_mn  = -ωterm[m,n] 
            f_nm  = fterm_mat[m,n]

            abs(w_mn) < eps_ω && continue  # skip if bands are too close

            for l in 1:Ne
                # unpack 
                w_ln  = -ωterm[l,n]
                w_ml  = ωterm[l,m]
                abs(w_ln - w_ml) < eps_res && continue  # skip if 2E_l − E_n − E_m is too small

                ry_ml = rterm_mat[2,l,m]
                rz_ln = rterm_mat[3,l,n] |> conj
                rz_ml = rterm_mat[3,l,m]
                ry_ln = rterm_mat[2,l,n] |> conj
                f_ln  = -fterm_mat[l,n]
                f_ml  = fterm_mat[l,m]
                #
                ry_nm = rterm_mat[2,m,n]
                rx_ml = rterm_mat[1,l,m]
                rx_ln = rterm_mat[1,n,l]

                pxyz = rx_nm * (ry_ml*rz_ln + rz_ml*ry_ln) / (w_ln - w_ml)

                # Group by which denominator they belong to
                Axyz[m,n] += pxyz * 2 * f_nm    # → 1/(w_mn - 2ω)
                Bxyz[l,n] += pxyz * f_ln         # → 1/(w_ln - ω)
                Cxyz[l,m] += pxyz * f_ml         # → 1/(w_ml - ω)

                pyyy = ry_nm*(ry_ml*ry_ln + ry_ml*ry_ln)/(w_ln-w_ml)
                pyxx = ry_nm*(rx_ml*rx_ln + rx_ml*rx_ln)/(w_ln-w_ml)

                Ayyy[m,n] += pyyy * 2 * f_nm
                Byyy[l,n] += pyyy * f_ln
                Cyyy[l,m] += pyyy * f_ml

                Ayxx[m,n] += pyxx * 2 * f_nm
                Byxx[l,n] += pyxx * f_ln
                Cyxx[l,m] += pyxx * f_ml
            end

            # intraband term χᵢ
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
            #
            ry_nm = rterm_mat[2,m,n]
            ryy_nm = rgterm_yy[m,n]
            ryy_mn = rgterm_yy[n,m]
            rx_mn = rterm_mat[1,n,m]
            Δx_mn = Δterm[1,n,m]
            rxx_mn = rgterm_xx[n,m]

            # Precompute frequency-independent scalars
            s1xyz = f_nm * 1im * 2 * rx_nm * (ryz_mn + rzy_mn) / w_mn
            s2xyz = f_nm * 1im * (rxz_nm*ry_mn + rxy_nm*rz_mn) / w_mn
            s3xyz = f_nm * 1im * rx_nm * (ry_mn*Δz_mn + rz_mn*Δy_mn) / w_mn^2
            s4xyz = f_nm * 1im * (ryx_nm*rz_mn + rzx_nm*ry_mn) / (2*w_mn)

            # Single broadcast with precomputed scalars
            @. χᵢxyz += s1xyz / (w_mn - 2*ωvec) +
                    (s2xyz - s4xyz) / (w_mn - ωvec) +
                    s3xyz * (1/(w_mn - ωvec) - 4/(w_mn - 2*ωvec))

            s1yyy = f_nm * 1im * 2 * ry_nm * (ryy_mn + ryy_mn) / w_mn
            s2yyy = f_nm * 1im * (ryy_nm*ry_mn + ryy_nm*ry_mn) / w_mn
            s3yyy = f_nm * 1im * ry_nm * (ry_mn*Δy_mn + ry_mn*Δy_mn) / w_mn^2
            s4yyy = f_nm * 1im * (ryy_nm*ry_mn + ryy_nm*ry_mn) / (2*w_mn)

            @. χᵢyyy += s1yyy / (w_mn - 2*ωvec) +
                    (s2yyy - s4yyy) / (w_mn - ωvec) +
                    s3yyy * (1/(w_mn - ωvec) - 4/(w_mn - 2*ωvec))

            s1yxx = f_nm * 1im * 2 * ry_nm * (rxx_mn + rxx_mn) / w_mn
            s2yxx = f_nm * 1im * (ryx_nm*rx_mn + ryx_nm*rx_mn) / w_mn
            s3yxx = f_nm * 1im * ry_nm * (rx_mn*Δx_mn + rx_mn*Δx_mn) / w_mn^2
            s4yxx = f_nm * 1im * (rxy_nm*rx_mn + rxy_nm*rx_mn) / (2*w_mn)        

            @. χᵢyxx += s1yxx / (w_mn - 2*ωvec) +
                    (s2yxx - s4yxx) / (w_mn - ωvec) +
                    s3yxx * (1/(w_mn - ωvec) - 4/(w_mn - 2*ωvec))
        end
    end
    @inbounds for n in 1:Ne
        for m in 1:Ne
            w_nm = ωterm[m,n]    # = ω_nm = -ω_mn
            abs(w_nm) < eps_ω && continue  # skip if bands are too close
            w_mn = -w_nm    # = ω_mn  (using convention ωterm[j,i] = ω_ij)

            axyz = Axyz[m,n]    # denominator: ω_mn - 2ω
            bxyz = Bxyz[m,n]    # both use denominator: ω_nm - ω
            cxyz = Cxyz[m,n]

            @. χₑxyz += axyz / (w_mn - 2*ωvec) + bxyz / (w_mn - ωvec) + cxyz / (w_nm - ωvec)

            ayyy = Ayyy[m,n]    
            byyy = Byyy[m,n]  
            cyyy = Cyyy[m,n]

            @. χₑyyy += ayyy / (w_mn - 2*ωvec) + byyy / (w_mn - ωvec) + cyyy / (w_nm - ωvec)

            ayxx = Ayxx[m,n]    
            byxx = Byxx[m,n]   
            cyxx = Cyxx[m,n]

            @. χₑyxx += ayxx / (w_mn - 2*ωvec) + byxx / (w_mn - ωvec) + cyxx / (w_nm - ωvec)
        end
    end
    return data.result_xyz, data.result_yyy, data.result_yxx
end
function get_shg_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1, η = 0.03,  eps_ω = 1e-3, eps_res = eps_ω, scissor=0.0)
    Hk, _, _, _ = get_hamiltonian(SVector{3,Float64}(0.0, 0.0, 0.0))  
    Ne = size(Hk, 1)  # number of bands
    # apply scissor correction to last 4 conduction bands
    scissorvec = zeros(Float64, Ne)
    scissorvec[end-3:end] .= scissor
    # preallocate arrays
    Δterm = Array{Float64}(undef,3,Ne,Ne)  # Δ_{nm} = Δterm[a,m,n]
    ωterm = Array{Float64}(undef,Ne,Ne)  # ω_{nm} = ωterm[m,n]
    ωterm_dft = Array{Float64}(undef,Ne,Ne)  # unshifted (DFT) ω_{nm} = ωterm_dft[m,n], for scissor correction
    ωinvterm = Array{Float64}(undef,Ne,Ne)  # 1/ω_{nm} = ωinvterm[m,n]
    fterm_mat = Array{Float64}(undef,Ne,Ne)  # f_{nm} = fterm_mat[m,n]
    rterm_mat = Array{ComplexF64}(undef,3,Ne,Ne)  # r_{nm} = rterm_mat[a,m,n]
    rgterm_xy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^x = rgterm_xy[m,n]
    rgterm_zx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^z
    rgterm_yx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^y
    rgterm_yz = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;z}^y
    rgterm_zy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^z
    rgterm_xz = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;z}^x
    rgterm_yy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^y
    rgterm_xx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^x
    Axyz = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_mn - 2ω)
    Bxyz = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_ln - ω)
    Cxyz = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_ml - ω)
    Ayyy = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_mn - 2ω)
    Byyy = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_ln - ω)
    Cyyy = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_ml - ω)
    Ayxx = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_mn - 2ω)
    Byxx = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_ln - ω)
    Cyxx = zeros(ComplexF64, Ne, Ne)  # coeffs for 1/(w_ml - ω)
    ωvec = ωvec .+ im * eps  # add imaginary part
    result_xyz = zeros(ComplexF64, 2, length(ωvec))  # intra χₑ and interbands χᵢ
    result_yyy = zeros(ComplexF64, 2, length(ωvec))  # intra χₑ and interbands χᵢ
    result_yxx = zeros(ComplexF64, 2, length(ωvec))  # intra χₑ and interbands χᵢ
    data = (Δterm=Δterm, ωterm=ωterm, ωinvterm=ωinvterm, ωterm_dft=ωterm_dft, fterm_mat=fterm_mat, rterm_mat=rterm_mat, 
            rgterm_xy=rgterm_xy, rgterm_zx=rgterm_zx, rgterm_yx=rgterm_yx, Axyz=Axyz, Bxyz=Bxyz, Cxyz=Cxyz,
            rgterm_yz=rgterm_yz, rgterm_zy=rgterm_zy, rgterm_xz=rgterm_xz, result_xyz=result_xyz,
            rgterm_yy=rgterm_yy, rgterm_xx=rgterm_xx,
            Ayyy=Ayyy, Byyy=Byyy, Cyyy=Cyyy,
            Ayxx=Ayxx, Byxx=Byxx, Cyxx=Cyxx,
            result_yyy=result_yyy, result_yxx=result_yxx)
    integrand(k) = shg_integrand(k, get_hamiltonian, ωvec, data, Val(Ne), Efermi, eps, η, eps_ω, eps_res, scissorvec)
    return integrand
end
