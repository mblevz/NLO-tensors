
"""
    getwanhr(seedname)

Read Wannier Hamiltonian from hr.dat file and wannier centers from wcenter.dat file.
Returns R vectors, Hamiltonian matrices HR, weights wtR, wannier centers wc, 
number of wannier functions nw, and number of R points nR.
"""
function getwanhr(seedname)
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
function buildHk(kpt; aRmat, superHR, wcdiff, nw::Val{NW}, blatt) where {NW}
    bk = blatt*kpt   # from fractional coordinates to cartesian, svector
    kdotR = aRmat * bk  # vector nR
    phase = @. exp(1im * kdotR)  # vector nR

    # Hk_vec .= HR_new * phase, size(Hk_vec) = (NW^2)
    #= Hk_vec = LinearAlgebra.BLAS.gemv('N', 1.0+0.0im, HR_new, phase) 
    dHdkx_vec = LinearAlgebra.BLAS.gemv('N', 1.0+0.0im, HRx, phase) 
    dHdky_vec = LinearAlgebra.BLAS.gemv('N', 1.0+0.0im, HRy, phase) 
    dHdkz_vec = LinearAlgebra.BLAS.gemv('N', 1.0+0.0im, HRz, phase) =# 
    # perform discrete Fourier transform for all together,
    # which boils down to a single matrix-vector multiplication: 
    # superH = superHR * phase
    superH = LinearAlgebra.BLAS.gemv('N', 1.0+0.0im, superHR, phase)
    Hk_vec = @view superH[1:NW^2]
    dHdkx_vec = @view superH[NW^2+1:2*NW^2]
    dHdky_vec = @view superH[2*NW^2+1:3*NW^2]
    dHdkz_vec = @view superH[3*NW^2+1:4*NW^2]

    kdotw = wcdiff * bk  # vector NW^2
    phase_wc = @. exp(1im * kdotw)  # matrix NW^2 x 3

    # use product rule for derivatives
    #= for i in 1:NW^2
        dHdkx_vec[i] = phase_wc[i] * (dHdkx_vec[i] + 1im*wcdiff[i,1]*Hk_vec[i])
        dHdky_vec[i] = phase_wc[i] * (dHdky_vec[i] + 1im*wcdiff[i,2]*Hk_vec[i])
        dHdkz_vec[i] = phase_wc[i] * (dHdkz_vec[i] + 1im*wcdiff[i,3]*Hk_vec[i])
        # correct Hk phase
        Hk_vec[i] *= phase_wc[i]
    end =#
    wx = view(wcdiff, :, 1)
    wy = view(wcdiff, :, 2)
    wz = view(wcdiff, :, 3)
    @. dHdkx_vec = phase_wc * (dHdkx_vec + 1im*wx*Hk_vec)
    @. dHdky_vec = phase_wc * (dHdky_vec + 1im*wy*Hk_vec)
    @. dHdkz_vec = phase_wc * (dHdkz_vec + 1im*wz*Hk_vec)
    Hk_vec .*= phase_wc

    Hk::Matrix{ComplexF64} = reshape(Hk_vec, NW, NW)
    dHdkx::Matrix{ComplexF64} = reshape(dHdkx_vec, NW, NW)
    dHdky::Matrix{ComplexF64} = reshape(dHdky_vec, NW, NW)
    dHdkz::Matrix{ComplexF64} = reshape(dHdkz_vec, NW, NW)
    return Hermitian(Hk), Hermitian(dHdkx), Hermitian(dHdky), Hermitian(dHdkz)
end

function get_dft_hamiltonian_function(seedname_folder)
    seedname_file = joinpath(seedname_folder, "wannier90")
    poscar_file = joinpath(seedname_folder, "POSCAR")
    # get data
    R, HR, wtR, wc, nw, nR = getwanhr(seedname_file)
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

    ## reformat data again for better optimization
    aRmat = hdata.alatt*hdata.R |> transpose |> collect;  # matrix nR x 3

    HR_new = deepcopy(hdata.HR)
    HRx = deepcopy(HR_new)
    HRy = deepcopy(HR_new)
    HRz = deepcopy(HR_new)
    for i in 1:nR
        HR_new[:, :, i] *= wtR[i]
        HRx[:, :, i] .*= wtR[i] * 1im * aRmat[i, 1]
        HRy[:, :, i] .*= wtR[i] * 1im * aRmat[i, 2]
        HRz[:, :, i] .*= wtR[i] * 1im * aRmat[i, 3]
    end
    HR_new = reshape(HR_new, :, nR)  # matrix NW^2 x nR
    HRx = reshape(HRx, :, nR)  # matrix NW^2 x nR
    HRy = reshape(HRy, :, nR)  # matrix NW^2 x nR
    HRz = reshape(HRz, :, nR)  # matrix NW^2 x nR
    # stack all together
    superHR = vcat(HR_new, HRx, HRy, HRz)  # matrix 4*NW^2 x nR

    wcdiff = zeros(nw, nw, 3)
    for j in 1:nw, i in 1:nw
        wcdiff[j, i, :] = transpose(hdata.wc[:,i] - hdata.wc[:,j])
    end
    wcdiff = reshape(wcdiff, nw^2, 3)  # matrix NW^2 x 3

    hdata_opt = (aRmat=aRmat, 
                superHR=superHR,
                wcdiff=wcdiff, 
                nw=Val(nw), 
                blatt=SMatrix{3,3}(permutedims(blatt))
                )
    get_hamiltonian(kpt) = buildHk(kpt; hdata_opt...)
    return get_hamiltonian, nw
end