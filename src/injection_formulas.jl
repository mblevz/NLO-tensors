
function fterm(e1, e0, Efermi)
    f1 = ifelse(e1 <= Efermi, 1.0, 0.0)
    f0 = ifelse(e0 <= Efermi, 1.0, 0.0)
    return f1 - f0
end

function vterm(evA, evB, dHdkx, dHdky, dHdkz)
    # TODO: missing hbar?
    vx = dot(evA, dHdkx * evB)
    vy = dot(evA, dHdky * evB)
    vz = dot(evA, dHdkz * evB)
    return vx, vy, vz
end

function rterm(eA, eB, evA, evB, dHdkx, dHdky, dHdkz)
    # TODO: missing hbar?
    vx, vy, vz = vterm(evA, evB, dHdkx, dHdky, dHdkz)
    w = eA - eB

    rx = ifelse(iszero(w), zero(ComplexF64), -im * vx / w)
    ry = ifelse(iszero(w), zero(ComplexF64), -im * vy / w)
    rz = ifelse(iszero(w), zero(ComplexF64), -im * vz / w)
    return rx, ry, rz
end

function lorentzian!(y,w,sigma,e10,eps)
    @. y += sigma * (eps / π) / ((w - e10)^2 + eps^2) # 1D lorentzian broadening  TODO: hbar?
    return nothing
end

function injection_integrand(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)

    Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)
    result = zeros(ComplexF64, size(ωvec))
    # triangular loops over bands
    for n in 1:Ne
        en = eigD[n]
        evn = eigV[:, n]
        vnnx,vnny,vnnz = vterm(evn,evn,dHdkx,dHdky,dHdkz)
        for m in (n+1):Ne
            em = eigD[m]
            evm = eigV[:, m]
            vmmx,vmmy,vmmz = vterm(evm,evm,dHdkx,dHdky,dHdkz)
            enm = en - em
            f = fterm(en, em, Efermi)
            iszero(f) && continue  # skip if fterm is zero

            Δx =  vnnx - vmmx
            Δy =  vnny - vmmy
            Δz =  vnnz - vmmz
            rx, ry, rz = rterm(en, em, evn, evm, dHdkx, dHdky, dHdkz) 
            βx = f * Δx * (ry*conj(rz) - rz*conj(ry))
            βy = f * Δy * (rz*conj(rx) - rx*conj(rz))
            βz = f * Δz * (rx*conj(ry) - ry*conj(rx))

            β = βx + βy + βz  # trace
            lorentzian!(result,ωvec,β,-enm,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result,ωvec,conj(β),enm,eps)
        end
    end
    return result
end
function get_injection_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = injection_integrand(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end

function injection_integrand_xu(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)

    Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)
    result = zeros(ComplexF64, length(ωvec), 2)
    result_xyx = view(result,:,1)
    result_xxy = view(result,:,2)
    # triangular loops over bands
    for n in 1:Ne
        en = eigD[n]
        evn = eigV[:, n]
        vnnx,vnny,vnnz = vterm(evn,evn,dHdkx,dHdky,dHdkz)
        for m in (n+1):Ne
            em = eigD[m]
            evm = eigV[:, m]
            vmmx,vmmy,vmmz = vterm(evm,evm,dHdkx,dHdky,dHdkz)

            enm = en - em
            f = fterm(en, em, Efermi)
            iszero(f) && continue  # skip if fterm is zero

            Δx =  vnnx - vmmx
            Δy =  vnny - vmmy
            Δz =  vnnz - vmmz
            rx, ry, rz = rterm(en, em, evn, evm, dHdkx, dHdky, dHdkz) 

            # σ tensor
            σ_x_yx = f * Δx * (conj(rx)*ry - conj(ry)*rx)
            lorentzian!(result_xyx,ωvec,σ_x_yx,-enm,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_xyx,ωvec,conj(σ_x_yx),enm,eps)

            σ_x_xy  = f * Δx * (conj(ry)*rx - conj(rx)*ry)
            lorentzian!(result_xxy,ωvec,σ_x_xy,-enm,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result_xxy,ωvec,conj(σ_x_xy),enm,eps)
        end
    end
    return result
end
function get_injection_integrand_xu(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = injection_integrand_xu(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end

function jointdos_integrand(k, get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)

    Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)
    result = zeros(Float64, size(ωvec))
    # triangular loops over bands
    for n in 1:Ne
        en = eigD[n]
        for m in (n+1):Ne
            em = eigD[m]
            f = fterm(en, em, Efermi)
            iszero(f) && continue  # skip if fterm is zero
            enm = en - em

            lorentzian!(result,ωvec,f,-enm,eps)
            # add also the mirror term (n,m) → (m,n)
            lorentzian!(result,ωvec,-f,enm,eps)
        end
    end
    return result
end
function get_jointdos_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    integrand(k) = jointdos_integrand(k, get_hamiltonian, ωvec, Efermi, eps)
    return integrand
end
