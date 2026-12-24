
function shift_integrand(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hout = get_hamiltonian(k)
    Hk, dHdkx, dHdky, dHdkz = Hout
    d2H = length(Hout) >= 5 ? Hout[5] : nothing   # ∂a∂bH (only from get_dft_hamiltonian_function_d2)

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
    rgterm_yy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm} = rgterm[m,n], rg_{nm;y}^y
    rgterm_xy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^x
    rgterm_zx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^z
    rgterm_yx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^y
    for n in 1:Ne
        for m in (n+1):Ne  # triangular loop over m>n
            # unpack
            ω = ωterm[m,n]
            if iszero(ω)
                # avoid division by zero
                rgterm_yy[m,n] = zero(ComplexF64)
                rgterm_yy[n,m] = zero(ComplexF64)   # mirror term

                rgterm_xy[m,n] = zero(ComplexF64)
                rgterm_xy[n,m] = zero(ComplexF64)   # mirror term

                rgterm_zx[m,n] = zero(ComplexF64)
                rgterm_zx[n,m] = zero(ComplexF64)   # mirror term

                rgterm_yx[m,n] = zero(ComplexF64)
                rgterm_yx[n,m] = zero(ComplexF64)   # mirror term
                continue
            end

            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]
            ryy = zero(ComplexF64)
            rxy = zero(ComplexF64)
            rzx = zero(ComplexF64)
            ryx = zero(ComplexF64)
            for l in 1:Ne
                ((l == n) || (l == m)) && continue
                ωlm = ωterm[m,l]
                ωnl = ωterm[l,n]

                ry_nl = rterm_mat[2,l,n]
                ry_lm = rterm_mat[2,m,l]
                ryy += ωlm*ry_nl*ry_lm - ωnl*ry_nl*ry_lm

                rx_nl = rterm_mat[1,l,n]
                rx_lm = rterm_mat[1,m,l]
                rxy += ωlm*ry_nl*rx_lm - ωnl*rx_nl*ry_lm

                rz_nl = rterm_mat[3,l,n]
                rz_lm = rterm_mat[3,m,l]
                rzx += ωlm*rx_nl*rz_lm - ωnl*rz_nl*rx_lm

                ryx += ωlm*rx_nl*ry_lm - ωnl*ry_nl*rx_lm
            end
            ryy *= im/ω  
            ryy += -(ry*Δy + ry*Δy)/ω   # add the no-loop term

            rxy *= im/ω  
            rxy += -(ry*Δx + rx*Δy)/ω   # add the no-loop term

            rzx *= im/ω
            rzx += -(rx*Δz + rz*Δx)/ω  # add the no-loop term

            ryx *= im/ω
            ryx += -(rx*Δy + ry*Δx)/ω   # add the no-loop term

            # ⟨n|∂a∂bH|m⟩ term (Wang et al. PRB 96, 115147, Eq. 5): nonzero in Wannier/TB models (p ≠ m v)
            if d2H !== nothing
                evn = view(eigV, :, n); evm = view(eigV, :, m)
                Wyy = dot(evn, d2H.yy, evm); Wxy = dot(evn, d2H.xy, evm); Wxz = dot(evn, d2H.xz, evm)
                ryy -= im*Wyy/ω     # r^y_{nm;y}
                rxy -= im*Wxy/ω     # r^x_{nm;y}
                rzx -= im*Wxz/ω     # r^z_{nm;x}
                ryx -= im*Wxy/ω     # r^y_{nm;x}
            end

            rgterm_yy[m,n] = ryy
            rgterm_yy[n,m] = conj(ryy)    # mirror term

            rgterm_xy[m,n] = rxy
            rgterm_xy[n,m] = conj(rxy)    # mirror term

            rgterm_zx[m,n] = rzx
            rgterm_zx[n,m] = conj(rzx)    # mirror term

            rgterm_yx[m,n] = ryx
            rgterm_yx[n,m] = conj(ryx)    # mirror term
        end
    end

    # compute result
    result = zeros(ComplexF64, length(ωvec), 3)
    result_yyy = view(result,:,1)
    result_yxx = view(result,:,2)
    result_xyz = view(result,:,3)       
    for n in 1:Ne
        # triangular loop over m>n
        for m in (n+1):Ne

            f = fterm_mat[m,n]
            iszero(f) && continue  # skip if fterm_mat is zero

            # unpack
            ω = ωterm[m,n]  
            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]
            rx_conj = conj(rx)
            ry_conj = conj(ry)
            rz_conj = conj(rz)

            ryy = rgterm_yy[m,n] 
            rxy = rgterm_xy[m,n]
            rzx = rgterm_zx[m,n]
            ryx = rgterm_yx[m,n]

            # σabc = f * (r_{mn}^b r_{nm;a}^c + r_{mn}^c r_{nm;a}^b)
            σyyy = f*(ry_conj*ryy + ry_conj*ryy)  # f*(r_{mn}^y r_{nm;y}^y + r_{mn}^y r_{nm;y}^y))
            σyxx = f*(rx_conj*rxy + rx_conj*rxy)  # f*(r_{mn}^x r_{nm;y}^x + r_{mn}^x r_{nm;y}^x))
            σxyz = f*(ry_conj*rzx + rz_conj*ryx)  # f*(r_{mn}^y r_{nm;x}^z + r_{mn}^z r_{nm;x}^y))

            lorentzian!(result_yyy,ωvec,σyyy,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_yyy,ωvec,-conj(σyyy),ω,eps)

            lorentzian!(result_yxx,ωvec,σyxx,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_yxx,ωvec,-conj(σyxx),ω,eps)

            lorentzian!(result_xyz,ωvec,σxyz,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_xyz,ωvec,-conj(σxyz),ω,eps)
        end
    end
    return result
end
function get_shift_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = shift_integrand(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end

function shift_integrand_general(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hout = get_hamiltonian(k)
    Hk, dHdkx, dHdky, dHdkz = Hout
    d2H = length(Hout) >= 5 ? Hout[5] : nothing   # ∂a∂bH (only from get_dft_hamiltonian_function_d2)

    Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)

    # preallocate arrays
    Δterm = Array{Float64}(undef,3,Ne,Ne)  # Δ_{nm} = Δterm[a,m,n]
    ωterm = Array{Float64}(undef,Ne,Ne)  # ω_{nm} = ωterm[m,n]
    fterm_mat = Array{Float64}(undef,Ne,Ne)  # f_{nm} = fterm_mat[m,n]
    rterm_mat = Array{ComplexF64}(undef,3,Ne,Ne)  # r_{nm} = rterm_mat[a,m,n]
    vterm_mat = Array{ComplexF64}(undef,3,Ne,Ne)  # v_{nm} = vterm_mat[a,m,n]

    # precompute Δterm, ωterm, fterm_mat, rterm_mat, vterm_mat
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

            vx, vy, vz = vterm(evn, evm, dHdkx, dHdky, dHdkz)
            vterm_mat[1,m,n] = vx; vterm_mat[2,m,n] = vy; vterm_mat[3,m,n] = vz
            vterm_mat[1,n,m] = conj(vx); vterm_mat[2,n,m] = conj(vy); vterm_mat[3,n,m] = conj(vz)
        end
        vterm_mat[1,n,n] = vnnx; vterm_mat[2,n,n] = vnny; vterm_mat[3,n,n] = vnnz
    end

    # generalized derivarive term rg_{nm}
    rgterm = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm} = rterm[m,n]
    for n in 1:Ne
        for m in (n+1):Ne
            # unpack
            ω = ωterm[m,n]
            if iszero(ω)
                # avoid division by zero
                rgterm[m,n] = zero(ComplexF64)
                rgterm[n,m] = zero(ComplexF64)   # mirror term
                continue
            end

            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]
            ryy = zero(ComplexF64)
            for l in 1:Ne
                ((l == n) || (l == m)) && continue

                ωlm = ωterm[m,l]
                ωnl = ωterm[l,n]
                ry_nl = rterm_mat[2,l,n]
                ry_lm = rterm_mat[2,m,l]

                ryy += ωlm*ry_nl*ry_lm - ωnl*ry_nl*ry_lm
            end
            ryy *= im/ω  
            ryy += -(ry*Δy + ry*Δy)/ω   # add the no-loop term

            if d2H !== nothing   # ⟨n|∂a∂bH|m⟩ term
                ryy -= im*dot(view(eigV, :, n), d2H.yy, view(eigV, :, m))/ω
            end
            rgterm[m,n] = ryy
            rgterm[n,m] = conj(ryy)    # mirror term
        end
    end

    # compute result
    result = zeros(ComplexF64, size(ωvec))
    for n in 1:Ne
        # triangular loop over m>n
        for m in (n+1):Ne

            f = fterm_mat[m,n]
            iszero(f) && continue  # skip if fterm_mat is zero

            # unpack
            ω = ωterm[m,n]
            ωrev = ω   
            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]

            ryy = conj(rgterm[m,n])  # we want the mirror term here

            σyy = f*(ry*ryy + ry*ryy)
            lorentzian!(result,ωvec,σyy,-ωrev,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result,ωvec,conj(σyy),ωrev,eps)
        end
    end
    return result
end
function get_shift_integrand_general(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = shift_integrand_general(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end