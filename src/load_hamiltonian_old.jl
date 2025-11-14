
# The old function in this files are used to compare
# with the new and better optimized version in src/load_hamiltonian.jl

"""
    buildHk(R, HR, wtR, wc, nw, nR, kpt, alatt, blatt)

Build Hamiltonian matrix Hk and its derivatives at k-point kpt.
Returns Hk, dHdkx, dHdky, dHdkz, and d2Hdk2.
"""
function buildHk_oldversion(kpt; R, HR, wtR, wc, nw::Val{NW}, nR::Val{NR}, alatt, blatt) where {NW, NR}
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

function get_dft_hamiltonian_function_oldversion(seedname_folder)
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
    get_hamiltonian(kpt) = buildHk_oldversion(kpt; hdata...)
    return get_hamiltonian, nw
end