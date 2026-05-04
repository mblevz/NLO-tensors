
function compute_generalized_pos_der_tensor!(rmat, ωterm, ωinvterm,ra, rb, Δa, Δb)
    # Compute the entire 3x3xNxN tensor in one macro call.
    # Tullio uses Einstein summation. Because 'p' only appears on the right side, 
    # Tullio automatically knows to sum over it. 
    @tullio threads=false rmat[m,n] = (
            ωterm[m,l] * ra[l,n] * rb[m,l] - 
            ωterm[l,n] * rb[l,n] * ra[m,l]
        )
    @. rmat *= im * ωinvterm
    @. rmat += -(ra * Δb + rb * Δa) * ωinvterm

    return rmat
end

function shg_integrand(k, get_hamiltonian, ωvec, data, ::Val{Ne}, Efermi=0.0, eps=0.1) where {Ne}
    Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)

    #Ne = size(Hk, 1)  # number of bands
    eigD, eigV = eigen(Hk)

    # precompute Δterm, ωterm, fterm_mat, rterm_mat
    Δterm = data.Δterm  # Δ_{nm} = Δterm[a,m,n]
    ωterm = data.ωterm  # ω_{nm} = ωterm[m,n]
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
        ωinvterm[n,n] = 0.0 # set to zero to zero out diagonals
        fterm_mat[n,n] = 0.0
        rterm_mat[1,n,n] = 0.0 + 0.0im; rterm_mat[2,n,n] = 0.0 + 0.0im; rterm_mat[3,n,n] = 0.0 + 0.0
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
            rx, ry, rz = rterm(en, em, evn, evm, dHdkx, dHdky, dHdkz)
            # store
            Δterm[1,m,n] = Δx; Δterm[2,m,n] = Δy; Δterm[3,m,n] = Δz
            ωterm[m,n] = ω
            ωinvterm[m,n] = ifelse(iszero(ω), 0.0, 1.0 / ω)
            fterm_mat[m,n] = f
            rterm_mat[1,m,n] = rx; rterm_mat[2,m,n] = ry; rterm_mat[3,m,n] = rz
            # store mirror terms
            Δterm[1,n,m] = -Δx; Δterm[2,n,m] = -Δy; Δterm[3,n,m] = -Δz
            ωterm[n,m] = -ω
            ωinvterm[n,m] = ifelse(iszero(ω), 0.0, 1.0 / -ω)
            fterm_mat[n,m] = -f
            rterm_mat[1,n,m] = conj(rx); rterm_mat[2,n,m] = conj(ry); rterm_mat[3,n,m] = conj(rz)
        end
    end

    # generalized derivarive term rg_{nm}
    rgterm_xy = data.rgterm_xy  # rg_{nm;y}^x = rgterm_xy[m,n]
    rgterm_zx = data.rgterm_zx  # rg_{nm;x}^z
    rgterm_yx = data.rgterm_yx  # rg_{nm;x}^y
    rgterm_yz = data.rgterm_yz  # rg_{nm;z}^y
    rgterm_zy = data.rgterm_zy  # rg_{nm;y}^z
    rgterm_xz = data.rgterm_xz  # rg_{nm;z}^x
    compute_generalized_pos_der_tensor!(rgterm_xy, ωterm, ωinvterm,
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
                                        @view(Δterm[1,:,:]))

    # compute result
    result_xyz = data.result_xyz
    fill!(result_xyz, 0.0 + 0.0im)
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
        end
    end
    return result_xyz
end
function get_shg_integrand(get_hamiltonian, ωvec, Efermi=0.0, eps=0.1)
    Hk, _, _, _ = get_hamiltonian(SVector{3,Float64}(0.0, 0.0, 0.0))  
    Ne = size(Hk, 1)  # number of bands
    # preallocate arrays
    Δterm = Array{Float64}(undef,3,Ne,Ne)  # Δ_{nm} = Δterm[a,m,n]
    ωterm = Array{Float64}(undef,Ne,Ne)  # ω_{nm} = ωterm[m,n]
    ωinvterm = Array{Float64}(undef,Ne,Ne)  # 1/ω_{nm} = ωinvterm[m,n]
    fterm_mat = Array{Float64}(undef,Ne,Ne)  # f_{nm} = fterm_mat[m,n]
    rterm_mat = Array{ComplexF64}(undef,3,Ne,Ne)  # r_{nm} = rterm_mat[a,m,n]
    rgterm_xy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^x = rgterm_xy[m,n]
    rgterm_zx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^z
    rgterm_yx = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;x}^y
    rgterm_yz = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;z}^y
    rgterm_zy = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;y}^z
    rgterm_xz = Array{ComplexF64}(undef,Ne,Ne)  # rg_{nm;z}^x
    ωvec = ωvec .+ im * eps  # add imaginary part
    result_xyz = zeros(ComplexF64, length(ωvec))
    data = (Δterm=Δterm, ωterm=ωterm, ωinvterm=ωinvterm, fterm_mat=fterm_mat, rterm_mat=rterm_mat, 
            rgterm_xy=rgterm_xy, rgterm_zx=rgterm_zx, rgterm_yx=rgterm_yx, 
            rgterm_yz=rgterm_yz, rgterm_zy=rgterm_zy, rgterm_xz=rgterm_xz, result_xyz=result_xyz)
    integrand(k) = shg_integrand(k, get_hamiltonian, ωvec, data, Val(Ne), Efermi, eps)
    return integrand
end
