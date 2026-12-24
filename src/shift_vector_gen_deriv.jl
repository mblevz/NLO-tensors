

function shiftvector_integrand(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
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
    rgterm_yy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm} = rgterm[m,n], rg_{nm;y}^y
    rgterm_xy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^x
    for n in 1:Ne
        for m in (n+1):Ne
            # unpack
            ω = ωterm[m,n]
            if iszero(ω)
                # avoid division by zero
                rgterm_yy[m,n] = zero(ComplexF64)
                rgterm_yy[n,m] = zero(ComplexF64)

                rgterm_xy[m,n] = zero(ComplexF64)
                rgterm_xy[n,m] = zero(ComplexF64)
                continue
            end

            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]
            ryy = zero(ComplexF64)
            rxy = zero(ComplexF64)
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
            end
            ryy *= im/ω  
            ryy += -(ry*Δy + ry*Δy)/ω   # add the no-loop term

            rxy *= im/ω  
            rxy += -(ry*Δx + rx*Δy)/ω   # add the no-loop term

            # ⟨n|∂a∂bH|m⟩ term (Wang et al. PRB 96, 115147, Eq. 5): nonzero in Wannier/TB models (p ≠ m v)
            if d2H !== nothing
                evn = view(eigV, :, n); evm = view(eigV, :, m)
                ryy -= im*dot(evn, d2H.yy, evm)/ω     # r^y_{nm;y}
                rxy -= im*dot(evn, d2H.xy, evm)/ω     # r^x_{nm;y}
            end

            rgterm_yy[m,n] = ryy
            rgterm_yy[n,m] = conj(ryy) 

            rgterm_xy[m,n] = rxy
            rgterm_xy[n,m] = conj(rxy)
        end
    end

    # compute result
    result = zeros(Float64, length(ωvec), 2, 3)
    result_Ryyy = view(result,:,1, 1)
    result_Ryxx = view(result,:,2, 1)  
    result_ϵyyy = view(result,:,1, 2)
    result_ϵyxx = view(result,:,2, 2)
    result_Syyy = view(result,:,1, 3)
    result_Syxx = view(result,:,2, 3)
    for n in 1:Ne
        # triangular loop over m>n
        for m in (n+1):Ne

            f = fterm_mat[m,n]
            iszero(f) && continue  # skip if fterm_mat is zero

            # unpack
            ω = ωterm[m,n]  
            Δx = Δterm[1,m,n]; Δy = Δterm[2,m,n]; Δz = Δterm[3,m,n]
            rx = rterm_mat[1,m,n]; ry = rterm_mat[2,m,n]; rz = rterm_mat[3,m,n]

            ryy = rgterm_yy[m,n] 
            rxy = rgterm_xy[m,n]

            Ryy = iszero(ry) ? zero(Float64) : f*imag(ryy/ry)
            Ryx = iszero(rx) ? zero(Float64) : f*imag(rxy/rx)

            lorentzian!(result_Ryyy,ωvec,Ryy,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_Ryyy,ωvec,Ryy,ω,eps)   # both f and imag(ryy/ry) flip sign

            lorentzian!(result_Ryxx,ωvec,Ryx,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_Ryxx,ωvec,Ryx,ω,eps)   # both f and imag(rxy/rx) flip sign

            ϵyy = f*abs2(ry)
            ϵyx = f*abs2(rx)

            lorentzian!(result_ϵyyy,ωvec,ϵyy,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_ϵyyy,ωvec,-ϵyy,ω,eps)  # only f flips sign

            lorentzian!(result_ϵyxx,ωvec,ϵyx,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_ϵyxx,ωvec,-ϵyx,ω,eps)  # only f flips sign

            Syy = 2*f*imag(ryy/ry)*abs2(ry)
            Syx = 2*f*imag(rxy/rx)*abs2(rx)

            lorentzian!(result_Syyy,ωvec,Syy,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_Syyy,ωvec,Syy,ω,eps)  # both f and imag(ryy/ry) flip sign

            lorentzian!(result_Syxx,ωvec,Syx,-ω,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_Syxx,ωvec,Syx,ω,eps)  # both f and imag(ryy/ry) flip sign

        end
    end
    return result
end
function get_shiftvector_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = shiftvector_integrand(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end