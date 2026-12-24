
"""
    getwanhr(seedname)

Read Wannier Hamiltonian from hr.dat file and wannier centers from wcenter.dat file.
Returns R vectors, Hamiltonian matrices HR, weights wtR, wannier centers wc, 
number of wannier functions nw, and number of R points nR.
"""
function getwanhr(seedname; trs = false)
    # Read hr.dat file
    hr_file = seedname * "_hr.dat"
    lines = readlines(hr_file)
    
    # Skip first line (comment)
    line_idx = 2
    
    # Read number of wannier functions
    nw = parse(Int, strip(lines[line_idx]))
    line_idx += 1
    
    # Read number of R points
    nR = parse(Int, strip(lines[line_idx]))
    line_idx += 1
    
    # Read degeneracy weights
    Rdeg = Int[]
    Rlines = ceil(Int, nR/15)
    for iline in 1:Rlines
        deg_vals = parse.(Int, split(lines[line_idx]))
        append!(Rdeg, deg_vals)
        line_idx += 1
    end
    wtR = 1.0 ./ Rdeg
    
    # Read R vectors and Hamiltonian matrix elements
    R = zeros(Int, nR, 3)
    HR = zeros(ComplexF64, nR, nw, nw)
    
    for iR in 1:nR
        for j in 1:nw
            for i in 1:nw
                parts = split(lines[line_idx])
                R1 = parse(Int, parts[1])
                R2 = parse(Int, parts[2])
                R3 = parse(Int, parts[3])
                # parts[4] and parts[5] are orbital indices (i,j)
                Hr_real = parse(Float64, parts[6])
                Hr_imag = parse(Float64, parts[7])
                
                if j == 1 && i == 1  # First matrix element for this R
                    R[iR, 1] = R1
                    R[iR, 2] = R2
                    R[iR, 3] = R3
                end
                
                HR[iR, i, j] = Hr_real + 1im * Hr_imag
                line_idx += 1
            end
        end
    end
    
    # Symmetrize HR
    for i in 1:nR
        HR[i, :, :] = 0.5 * (HR[i, :, :] + conj(transpose(HR[nR+1-i, :, :])))
    end

    # Time-reversal symmetrize: H(R) = U H(R)* U†, with U = iσ_y on each interleaved (↑,↓) pair
    if trs
        U = kron(Matrix{ComplexF64}(I, nw ÷ 2, nw ÷ 2), ComplexF64[0 1; -1 0])
        for i in 1:nR
            HR[i, :, :] = 0.5 * (HR[i, :, :] + U * conj(HR[i, :, :]) * U')
        end
    end
    
    # Read wannier centers
    wc_file = seedname * "-wcenter.dat"
    wc_lines = readlines(wc_file)
    wc = zeros(Float64, nw, 3)
    
    for i in 1:nw
        parts = split(wc_lines[i])
        wc[i, 1] = parse(Float64, parts[1])
        wc[i, 2] = parse(Float64, parts[2])
        wc[i, 3] = parse(Float64, parts[3])
    end
    
    return R, HR, wtR, wc, nw, nR
end

"""
    readlattice(filename)

Read lattice vectors from POSCAR file and calculate reciprocal lattice vectors.
Returns real space lattice vectors alatt and reciprocal lattice vectors blatt.
"""
function readlattice(filename)
    lines = readlines(filename)
    
    # Skip first line (comment)
    line_idx = 2
    
    # Read scaling factor
    scale = parse(Float64, strip(lines[line_idx]))
    line_idx += 1
    
    # Read lattice vectors
    alatt = zeros(Float64, 3, 3)
    for i in 1:3
        parts = split(lines[line_idx])
        alatt[i, 1] = parse(Float64, parts[1])
        alatt[i, 2] = parse(Float64, parts[2])
        alatt[i, 3] = parse(Float64, parts[3])
        line_idx += 1
    end
    
    # Apply scaling
    alatt = scale * alatt
    
    # Calculate volume of unit cell
    V = det(alatt)
    
    # Calculate reciprocal lattice vectors
    blatt = zeros(Float64, 3, 3)
    blatt[1, :] = 2π * cross(alatt[2, :], alatt[3, :]) / V
    blatt[2, :] = 2π * cross(alatt[3, :], alatt[1, :]) / V
    blatt[3, :] = 2π * cross(alatt[1, :], alatt[2, :]) / V
    
    return alatt, blatt
end

"""
    buildHk(R, HR, wtR, wc, nw, nR, kpt, alatt, blatt)

Build Hamiltonian matrix Hk and its derivatives at k-point kpt.
Returns Hk, dHdkx, dHdky, dHdkz.
"""
function buildHk(kpt; bff, aRmat, HR, HR_zeroidx, Kder, wcdiff, nw::Val{NW}, blatt) where {NW}
    mul!(bff.bk, blatt, kpt)   # from fractional coordinates to cartesian, svector
    mul!(bff.kdotR, aRmat, bff.bk)  # vector nR

    @. bff.super_phase[:,1] = exp(1im * bff.kdotR)  # vector nR
    # derivatives
    Kderx, Kdery, Kderz = Kder.Kderx, Kder.Kdery, Kder.Kderz
    mul!(view(bff.super_phase,:,2), Kderx, view(bff.super_phase,:,1))
    mul!(view(bff.super_phase,:,3), Kdery, view(bff.super_phase,:,1))
    mul!(view(bff.super_phase,:,4), Kderz, view(bff.super_phase,:,1))

    # put all together
    mul!(bff.superH, HR, bff.super_phase) # matrix NW^2 x 4}
    bff.Hk    .= reshape(view(bff.superH,:,1), NW, NW)
    bff.dHdkx .= reshape(view(bff.superH,:,2), NW, NW) 
    bff.dHdky .= reshape(view(bff.superH,:,3), NW, NW)
    bff.dHdkz .= reshape(view(bff.superH,:,4), NW, NW)

    # add hermitian terms
    bff.Hk .+= bff.Hk' + HR_zeroidx   # include zero R term
    bff.dHdkx .+= bff.dHdkx' 
    bff.dHdky .+= bff.dHdky' 
    bff.dHdkz .+= bff.dHdkz' 

    # include Wannier centers
    mul!(view(bff.phase_wc,:), wcdiff, bff.bk)  # matrix NW, NW
    @. bff.phase_wc = exp(1im * bff.phase_wc)

    wx = reshape(view(wcdiff,:,1), NW, NW)
    wy = reshape(view(wcdiff,:,2), NW, NW)
    wz = reshape(view(wcdiff,:,3), NW, NW)
    @. bff.dHdkx = bff.phase_wc * (bff.dHdkx + 1im*wx*bff.Hk)
    @. bff.dHdky = bff.phase_wc * (bff.dHdky + 1im*wy*bff.Hk)
    @. bff.dHdkz = bff.phase_wc * (bff.dHdkz + 1im*wz*bff.Hk)
    bff.Hk .*= bff.phase_wc
    
    return Hermitian(bff.Hk), Hermitian(bff.dHdkx), Hermitian(bff.dHdky), Hermitian(bff.dHdkz)
end

function get_dft_hamiltonian_data(seedname_folder; trs = false)
    seedname_file = joinpath(seedname_folder, "wannier90")
    poscar_file = joinpath(seedname_folder, "POSCAR")
    # get data
    R, HR, wtR, wc, nw, nR = getwanhr(seedname_file; trs)
    alatt, blatt = readlattice(poscar_file)
    # reformat data to pass from Matlab ordering to Julia ordering
    hdata = (R=permutedims(R), 
             HR=permutedims(HR, (2,3,1)), 
             wtR=wtR, 
             wc=SMatrix{3,nw}(permutedims(wc)), 
             nw=Val(nw), 
             nR=Val(nR), 
             alatt=SMatrix{3,3}(permutedims(alatt)), 
             blatt=SMatrix{3,3}(permutedims(blatt))
             )
    @assert hdata.alatt * transpose(hdata.blatt) ≈ 2π*I(3) "Lattice and reciprocal lattice vectors do not satisfy relation alatt*transpose(blatt) = 2π*I(3)"

    ## reformat data again for better optimization
    aRmat = hdata.alatt*hdata.R |> transpose |> collect;  # matrix nR x 3

    HR_new = deepcopy(hdata.HR)
    # include weights
    for i in 1:nR
        HR_new[:, :, i] *= wtR[i]
    end
    HR_new = reshape(HR_new, :, nR)  # matrix NW^2 x nR

    wcdiff = zeros(nw, nw, 3)
    for j in 1:nw, i in 1:nw
        wcdiff[j, i, :] = transpose(hdata.wc[:,i] - hdata.wc[:,j])
    end
    wcdiff = reshape(wcdiff, nw^2, 3)  # matrix NW^2 x 3

    # matrices to compute derivatives with respect to k
    Kderx = zeros(ComplexF64,nR)
    Kdery = zeros(ComplexF64,nR)
    Kderz = zeros(ComplexF64,nR)
    for i in 1:nR
        Rvec = aRmat[i, :]
        Kderx[i] = 1im * Rvec[1]
        Kdery[i] = 1im * Rvec[2]
        Kderz[i] = 1im * Rvec[3]
    end
    Kderx = Diagonal(Kderx)
    Kdery = Diagonal(Kdery)
    Kderz = Diagonal(Kderz)
    Kder = (Kderx=Kderx, Kdery=Kdery, Kderz=Kderz)

    # Find opposite and unique R vectors
    # for each vector i in arMar (nR x 3), find the opposite vector inside arMat (nR x 3)
    # if it exists, store the index i,
    # if not throw an error
    # also save the index where opposite vector = original vector
    unique_Rindices = Int[]
    opposite_indices = Array{Union{Int,Nothing}}(undef, size(aRmat, 1))
    zero_Rindex = nothing
    for i in 1:size(aRmat, 1)
        opposite_vector = -aRmat[i, :]
        found_index = findfirst(row -> all(row .== opposite_vector), eachrow(aRmat))
        if isnothing(found_index)
            error("No opposite vector found for index $i")
        elseif found_index == i  # found zero vector
            opposite_indices[i] = found_index
            if isnothing(zero_Rindex)
                zero_Rindex = i
            else
                error("Multiple zero vectors found at indices $zero_Rindex and $i")
            end
        else
            opposite_indices[i] = found_index
            min_index = min(i, found_index)
            if !(min_index in unique_Rindices)
                push!(unique_Rindices, min_index)
            end
        end
    end
    @assert !isnothing(zero_Rindex) "No zero vector found"
    @assert length(unique_Rindices) == div(size(aRmat, 1)-1, 2) "Number of unique indices does not match expected value"

    # check hermiticity
    for idx in 1:size(hdata.HR, 3)
        idx_opposite = opposite_indices[idx]
        hermiticity_norm = norm(hdata.HR[:,:,idx] - hdata.HR[:,:,idx_opposite]')/norm(hdata.HR[:,:,idx])
        @assert hermiticity_norm < 1e-10 "Hermiticity check failed for index $idx"
        # check the weight of opposite vectors are equal
        @assert wtR[idx] ≈ wtR[idx_opposite] "Weights of opposite vectors do not match for index $idx"
    end

    # filter matrices for optimization
    aRmat_new = aRmat[unique_Rindices, :]
    HR_zeroidx = zeros(ComplexF64, nw, nw)
    HR_zeroidx .= reshape(HR_new[:,zero_Rindex], nw, nw)
    HR_new_new = HR_new[:, unique_Rindices]
    Kderx = Kderx[unique_Rindices, unique_Rindices] |> Diagonal
    Kdery = Kdery[unique_Rindices, unique_Rindices] |> Diagonal
    Kderz = Kderz[unique_Rindices, unique_Rindices] |> Diagonal
    Kder = (Kderx=Kderx, Kdery=Kdery, Kderz=Kderz)

    # buffer
    bff = (
        bk = zeros(3),
        kdotR = zeros(length(unique_Rindices)),
        super_phase = zeros(ComplexF64, length(unique_Rindices), 4),
        superH = zeros(ComplexF64, nw^2, 4),
        phase_wc = zeros(ComplexF64, nw, nw),
        Hk = (zeros(ComplexF64, nw, nw)),
        dHdkx = (zeros(ComplexF64, nw, nw)),
        dHdky = (zeros(ComplexF64, nw, nw)),
        dHdkz = (zeros(ComplexF64, nw, nw))
    )

    hdata_opt = (aRmat=aRmat_new, 
            HR=HR_new_new,
            HR_zeroidx=HR_zeroidx,
            Kder=Kder,
            wcdiff=wcdiff, 
            nw=Val(nw),
            blatt=SMatrix{3,3}(permutedims(blatt)),
            bff=bff
            )
    Vcell = abs(det(hdata.alatt))  # volume of unit cell in angstrom^3
    return hdata_opt, nw, Vcell
end

function get_dft_hamiltonian_function(seedname_folder)
    hdata_opt, nw, Vcell = get_dft_hamiltonian_data(seedname_folder)
    get_hamiltonian(kpt) = buildHk(kpt; hdata_opt...)
    return get_hamiltonian, nw, Vcell
end

function get_dft_hamiltonian_function(seedname_folder,threshold::Float64)
    hdata_opt, nw, Vcell = get_dft_hamiltonian_data(seedname_folder)
    # apply threshold
    Happrox = deepcopy(hdata_opt.HR)
    Happrox[abs.(Happrox) .< threshold] .= 0.0
    Happrox = sparse(Happrox)
    hdata_opt_sparse = deepcopy(hdata_opt)
    hdata_opt_sparse = merge(hdata_opt_sparse, (HR = Happrox,))
    get_hamiltonian_sparse(kpt) = buildHk(kpt; hdata_opt_sparse...)
    return get_hamiltonian_sparse, nw
end

function get_dft_latticevecs(seedname_folder)
    poscar_file = joinpath(seedname_folder, "POSCAR")
    # get data
    alatt, blatt = readlattice(poscar_file)
    # reformat data to pass from Matlab ordering to Julia ordering
    alatt=SMatrix{3,3}(permutedims(alatt))
    blatt=SMatrix{3,3}(permutedims(blatt))
    return alatt, blatt
end
# ---------------------------------------------------------------------------
# Second k-derivatives of the Wannier Hamiltonian, ∂a∂bH(k)
# Needed for the ⟨n|∂a∂bH|m⟩ term of the generalized derivative r^b_{nm;a}
# (Wang et al., PRB 96, 115147 (2017), Eq. 5 and Sec. III C/E). In a Wannier /
# tight-binding model p ≠ m v, so this term does NOT vanish off the diagonal.
#
# buildHk_d2: same conventions as buildHk (fractional kpt, derivatives w.r.t.
# Cartesian k, Wannier-centre phases included). Allocates its own arrays, so it
# is thread safe. Returns (Hk, dHdkx, dHdky, dHdkz, d2H) with
# d2H = (xx=…, yy=…, zz=…, xy=…, xz=…, yz=…), each ∂a∂bH in eV·Å².
# The first four outputs are the usual ones, so every integrand that does
# `Hk, dHdkx, dHdky, dHdkz = get_hamiltonian(k)` keeps working unchanged.
# ---------------------------------------------------------------------------
function buildHk_d2(kpt; aRmat, HR, HR_zeroidx, Kder, wcdiff, nw::Val{NW}, blatt, kwargs...) where {NW}
    bk = blatt * kpt                                   # Cartesian k (1/Å)
    ph = exp.(im .* (aRmat * bk))                      # e^{ik·R}, unique (half) set of R
    iRx = Kder.Kderx.diag; iRy = Kder.Kdery.diag; iRz = Kder.Kderz.diag   # i R_a
    P = hcat(ph, iRx .* ph, iRy .* ph, iRz .* ph,
             iRx .* iRx .* ph, iRy .* iRy .* ph, iRz .* iRz .* ph,
             iRx .* iRy .* ph, iRx .* iRz .* ph, iRy .* iRz .* ph)        # nR × 10
    S = HR * P                                         # NW² × 10
    X = [let M = reshape(S[:, c], NW, NW); M + M' end for c in 1:10]   # add the −R half
    X[1] = X[1] + HR_zeroidx                           # R = 0 term (H only)
    H0, X_x, X_y, X_z, X_xx, X_yy, X_zz, X_xy, X_xz, X_yz = X

    # Wannier-centre phases e^{ik·(τ_i − τ_j)}, as in buildHk
    wx = reshape(wcdiff[:, 1], NW, NW); wy = reshape(wcdiff[:, 2], NW, NW); wz = reshape(wcdiff[:, 3], NW, NW)
    pw = exp.(im .* (wx .* bk[1] .+ wy .* bk[2] .+ wz .* bk[3]))

    # d/dk_a (pw X)        = pw (X_a + i w_a X)
    # d²/dk_a dk_b (pw X)  = pw (X_ab + i w_a X_b + i w_b X_a − w_a w_b X)
    Hk = pw .* H0
    dx = pw .* (X_x .+ im .* wx .* H0)
    dy = pw .* (X_y .+ im .* wy .* H0)
    dz = pw .* (X_z .+ im .* wz .* H0)
    d2(Xab, Xa, Xb, wa, wb) = Hermitian(pw .* (Xab .+ im .* wa .* Xb .+ im .* wb .* Xa .- wa .* wb .* H0))
    d2H = (xx = d2(X_xx, X_x, X_x, wx, wx),
           yy = d2(X_yy, X_y, X_y, wy, wy),
           zz = d2(X_zz, X_z, X_z, wz, wz),
           xy = d2(X_xy, X_x, X_y, wx, wy),
           xz = d2(X_xz, X_x, X_z, wx, wz),
           yz = d2(X_yz, X_y, X_z, wy, wz))
    return Hermitian(Hk), Hermitian(dx), Hermitian(dy), Hermitian(dz), d2H
end

# Like get_dft_hamiltonian_function, but the returned function also gives ∂a∂bH
# (5th output). Pass it to get_shg_integrand / get_shift_integrand /
# get_shiftvector_integrand to include the ⟨n|∂a∂bH|m⟩ term.
# Keep using the plain get_dft_hamiltonian_function for check_hamiltonian.
function get_dft_hamiltonian_function_d2(seedname_folder; trs = false)
    hdata_opt, nw, Vcell = get_dft_hamiltonian_data(seedname_folder; trs)
    get_hamiltonian_d2(kpt) = buildHk_d2(kpt; hdata_opt...)
    return get_hamiltonian_d2, nw, Vcell
end
