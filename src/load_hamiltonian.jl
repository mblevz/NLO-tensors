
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
Returns Hk, dHdkx, dHdky, dHdkz, and d2Hdk2.
"""
function buildHk(kpt; R, HR, wtR, wc, nw::Val{NW}, nR::Val{NR}, alatt, blatt) where {NW, NR}
    Hk = @MMatrix zeros(ComplexF64,NW,NW)    
    dHdkx = @MMatrix zeros(ComplexF64,NW,NW) 
    dHdky = @MMatrix zeros(ComplexF64,NW,NW)
    dHdkz = @MMatrix zeros(ComplexF64,NW,NW)
    bk = blatt*kpt   # from fractional coordinates to cartesian, svector
    for iR in 1:NR
        @inbounds aRvec = @views alatt*R[:,iR]  # svector
        for j in 1:NW
            @inbounds for i in 1:j   # upper triangular loop
                wcdiff = wc[:,j] - wc[:,i]   # svector
                aR = wcdiff + aRvec
                kdotR = dot(aR, bk)
                phase = exp(1im * kdotR)
                
                Hkij = wtR[iR] * HR[i,j,iR] * phase
                dHdkxij = 1im * wtR[iR] * aR[1] * HR[i,j,iR] * phase
                dHdkyij = 1im * wtR[iR] * aR[2] * HR[i,j,iR] * phase
                dHdkzij = 1im * wtR[iR] * aR[3] * HR[i,j,iR] * phase
                Hk[i,j]    += Hkij
                dHdkx[i,j] += dHdkxij
                dHdky[i,j] += dHdkyij
                dHdkz[i,j] += dHdkzij
            end
        end
    end
    # Round to remove numerical noise (equivalent to MATLAB's roundn)
    Hk = round.(Hk,digits=10)       |> Hermitian
    dHdkx = round.(dHdkx,digits=10) |> Hermitian
    dHdky = round.(dHdky,digits=10) |> Hermitian
    dHdkz = round.(dHdkz,digits=10) |> Hermitian
    return Hk, dHdkx, dHdky, dHdkz
    #return Hermitian(Hk), Hermitian(dHdkx), Hermitian(dHdky), Hermitian(dHdkz)
end

function get_dft_hamiltonian_function(seedname_folder)
    seedname_file = joinpath(seedname_folder, "wannier90")
    poscar_file = joinpath(seedname_folder, "POSCAR")
    # get data
    R, HR, wtR, wc, nw, nR = getwanhr(seedname_file)
    alatt, blatt = readlattice(poscar_file)
    # reformat data
    hdata = (R=permutedims(R), 
             HR=permutedims(HR, (2,3,1)), 
             wtR=wtR, 
             wc=SMatrix{3,nw}(permutedims(wc)), 
             nw=Val(nw), 
             nR=Val(nR), 
             alatt=SMatrix{3,3}(permutedims(alatt)), 
             blatt=SMatrix{3,3}(permutedims(blatt))
             )
    get_hamiltonian(kpt) = buildHk(kpt; hdata...)
    return get_hamiltonian, nw
end