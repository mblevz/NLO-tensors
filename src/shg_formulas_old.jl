
function shg_integrand_old(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)

    Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)

    # preallocate arrays
    Δterm = Array{Float64}(undef,3,Ne,Ne)  # Δ_{nm} = Δterm[a,m,n]
    ωterm = Array{Float64}(undef,Ne,Ne)  # ω_{nm} = ωterm[m,n]
    fterm_mat = Array{Float64}(undef,Ne,Ne)  # f_{nm} = fterm_mat[m,n]
    rterm_mat = Array{ComplexF64}(undef,3,Ne,Ne)  # r_{nm} = rterm_mat[a,m,n]

    # precompute Δterm, ωterm, fterm_mat, rterm_mat
    for n in 1:Ne
        en = eigD[n]
        evn = eigV[:, n]
        vnnx,vnny,vnnz = vterm(evn,evn,dHdkx,dHdky,dHdkz)

        # triangular loop over m>n
        for m in (n+1):Ne
            em = eigD[m]
            evm = eigV[:, m]
            vmmx,vmmy,vmmz = vterm(evm,evm,dHdkx,dHdky,dHdkz)

            f = fterm(en, em, Efermi)

            ω = en - em
            Δx =  (vnnx - vmmx) |> real   # these are real for Hermitian H
            Δy =  (vnny - vmmy) |> real
            Δz =  (vnnz - vmmz) |> real
            rx, ry, rz = rterm(en, em, evn, evm, dHdkx, dHdky, dHdkz)
            # store
            Δterm[1,m,n] = Δx; Δterm[2,m,n] = Δy; Δterm[3,m,n] = Δz
            ωterm[m,n] = ω
            fterm_mat[m,n] = f
            rterm_mat[1,m,n] = rx; rterm_mat[2,m,n] = ry; rterm_mat[3,m,n] = rz
            # store mirror terms
            Δterm[1,n,m] = -Δx; Δterm[2,n,m] = -Δy; Δterm[3,n,m] = -Δz
            ωterm[n,m] = -ω
            fterm_mat[n,m] = -f
            rterm_mat[1,n,m] = conj(rx); rterm_mat[2,n,m] = conj(ry); rterm_mat[3,n,m] = conj(rz)
        end
    end

    # generalized derivarive term rg_{nm}
    rgterm_xy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^x = rgterm_xy[m,n]
    rgterm_zx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^z
    rgterm_yx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^y
    rgterm_yz = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;z}^y
    rgterm_zy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^z
    rgterm_xz = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;z}^x
    rgterm_yy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^y
    rgterm_xx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^x
    for n in 1:Ne
        for m in (n+1):Ne  # triangular loop over m>n
            # unpack
            ω = ωterm[m,n]
            if iszero(ω)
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
            rxy *= im/ω  
            rxy += -(ry*Δx + rx*Δy)/ω   # add the no-loop term

            rzx *= im/ω
            rzx += -(rx*Δz + rz*Δx)/ω  # add the no-loop term

            ryx *= im/ω
            ryx += -(rx*Δy + ry*Δx)/ω   # add the no-loop term

            ryz *= im/ω
            ryz += -(rz*Δy + ry*Δz)/ω   # add the no-loop term

            rzy *= im/ω
            rzy += -(ry*Δz + rz*Δy)/ω   # add the no-loop term

            rxz *= im/ω
            rxz += -(rz*Δx + rx*Δz)/ω   # add the no-loop term

            ryy *= im/ω
            ryy += -(ry*Δy + ry*Δy)/ω   # add the no-loop term

            rxx *= im/ω
            rxx += -(rx*Δx + rx*Δx)/ω   # add the no-loop term

            rgterm_xy[m,n] = rxy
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

    # compute result
    ωvec = ωvec .+ im * eps  # add imaginary part
    result_xyz = zeros(ComplexF64, length(ωvec))
    result_yyy = zeros(ComplexF64, length(ωvec))
    result_yxx = zeros(ComplexF64, length(ωvec))
    for n in 1:Ne
        for m in 1:Ne
            m==n && continue  # skip if m == n

            # unpack
            rx_nm = rterm_mat[1,m,n]
            w_mn  = ωterm[n,m] 
            f_nm  = fterm_mat[m,n]

            for l in 1:Ne
                ((l==n)||(l==m)) && continue  # skip if l == n or l == m
            
                # unpack 
                ry_ml = rterm_mat[2,l,m]
                rz_ln = rterm_mat[3,n,l]
                rz_ml = rterm_mat[3,l,m]
                ry_ln = rterm_mat[2,n,l]
                w_ln  = ωterm[n,l]
                w_ml  = ωterm[l,m]
                f_ln  = fterm_mat[n,l]
                f_ml  = fterm_mat[l,m]

                # interband term χₑ
                @. result_xyz += rx_nm*(ry_ml*rz_ln + rz_ml*ry_ln)/(w_ln-w_ml) * 
                                 (2*f_nm/(w_mn-2*ωvec) + 
                                  f_ln/(w_ln-ωvec) + 
                                  f_ml/(w_ml-ωvec))

                ry_nm = rterm_mat[2,m,n]

                @. result_yyy += ry_nm*(ry_ml*ry_ln + ry_ml*ry_ln)/(w_ln-w_ml) * 
                                 (2*f_nm/(w_mn-2*ωvec) + 
                                  f_ln/(w_ln-ωvec) + 
                                  f_ml/(w_ml-ωvec))

                rx_ml = rterm_mat[1,l,m]
                rx_ln = rterm_mat[1,n,l]

                @. result_yxx += ry_nm*(rx_ml*rx_ln + rx_ml*rx_ln)/(w_ln-w_ml) * 
                                 (2*f_nm/(w_mn-2*ωvec) + 
                                  f_ln/(w_ln-ωvec) + 
                                  f_ml/(w_ml-ωvec))
            end

            # intraband term χᵢ
            iszero(f_nm) && continue  # skip if f_nm == 0

            ryz_mn = rgterm_yz[n,m]
            rzy_mn = rgterm_zy[n,m]
            rxz_nm = rgterm_xz[m,n]
            ry_mn  = rterm_mat[2,n,m]
            rxy_nm = rgterm_xy[m,n]
            rz_mn  = rterm_mat[3,n,m]
            Δz_mn  = Δterm[3,n,m]
            Δy_mn  = Δterm[2,n,m]
            ryx_nm = rgterm_yx[m,n]
            rzx_nm = rgterm_zx[m,n]

            @. result_xyz += f_nm*1im*(2*rx_nm*(ryz_mn+rzy_mn)/(w_mn*(w_mn-2*ωvec)) + 
                                       (rxz_nm*ry_mn+rxy_nm*rz_mn)/(w_mn*(w_mn-ωvec)) + 
                                       rx_nm*(ry_mn*Δz_mn+rz_mn*Δy_mn)/w_mn^2*(1/(w_mn-ωvec)-4/(w_mn-2*ωvec)) - 
                                       (ryx_nm*rz_mn+rzx_nm*ry_mn)/(2*w_mn*(w_mn-ωvec))
                                       )

            ry_nm = rterm_mat[2,m,n]
            ryy_nm = rgterm_yy[m,n]
            ryy_mn = rgterm_yy[n,m]

            @. result_yyy += f_nm*1im*(2*ry_nm*(ryy_mn+ryy_mn)/(w_mn*(w_mn-2*ωvec)) + 
                                       (ryy_nm*ry_mn+ryy_nm*ry_mn)/(w_mn*(w_mn-ωvec)) + 
                                       ry_nm*(ry_mn*Δy_mn+ry_mn*Δy_mn)/w_mn^2*(1/(w_mn-ωvec)-4/(w_mn-2*ωvec)) - 
                                       (ryy_nm*ry_mn+ryy_nm*ry_mn)/(2*w_mn*(w_mn-ωvec))
                                       )

            rx_mn = rterm_mat[1,n,m]
            Δx_mn = Δterm[1,n,m]
            rxx_mn = rgterm_xx[n,m]

            @. result_yxx += f_nm*1im*(2*ry_nm*(rxx_mn+rxx_mn)/(w_mn*(w_mn-2*ωvec)) + 
                                       (ryx_nm*rx_mn+ryx_nm*rx_mn)/(w_mn*(w_mn-ωvec)) + 
                                       ry_nm*(rx_mn*Δx_mn+rx_mn*Δx_mn)/w_mn^2*(1/(w_mn-ωvec)-4/(w_mn-2*ωvec)) - 
                                       (rxy_nm*rx_mn+rxy_nm*rx_mn)/(2*w_mn*(w_mn-ωvec)))

        end
    end
    return result_xyz, result_yyy, result_yxx
end
function get_shg_integrand_old(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = shg_integrand_old(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end
