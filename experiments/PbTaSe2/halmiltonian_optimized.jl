using MKL
using Plots
using LinearAlgebra
using Revise
using StaticArrays
using SparseArrays
import Photocurrents as pc

seedname = "/home/rodrigo/Descargas/PbTaSe2_DFT/"
get_hamiltonian, nw = pc.get_dft_hamiltonian_function(seedname)

seedname_file = joinpath(seedname, "wannier90")
poscar_file = joinpath(seedname, "POSCAR")
# get data
R, HR, wtR, wc, nw, nR = pc.getwanhr(seedname_file)
alatt, blatt = pc.readlattice(poscar_file)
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

# matrix to compute derivatives with respect to k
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

hdata_opt = (aRmat=aRmat, 
            HR=HR_new,
            Kder=Kder,
            wcdiff=wcdiff, 
            nw=Val(nw), 
            blatt=SMatrix{3,3}(permutedims(blatt))
            )

# ============================================================================
# Benchmark get_hamiltonian
# ============================================================================
using BenchmarkTools
kpt = SA[0.0, 0.1, 0.3];
@btime get_hamiltonian($kpt)

# ============================================================================
# Find opposite and unique R vectors
# ============================================================================
# for each vector i in arMar (nR x 3), find the opposite vector inside arMat (nR x 3)
# if it exists, store the index i,
#if not throw an error
# also save the index where opposite vector = original vector
unique_Rindices = Int[]
opposite_indices = Array{Union{Int,Nothing}}(undef, size(hdata_opt.aRmat, 1))
zero_Rindex = nothing
for i in 1:size(hdata_opt.aRmat, 1)
    opposite_vector = -hdata_opt.aRmat[i, :]
    found_index = findfirst(row -> all(row .== opposite_vector), eachrow(hdata_opt.aRmat))
    if isnothing(found_index)
        error("No opposite vector found for index $i")
    elseif found_index == i  # found zero vector
        opposite_indices[i] = found_index
        if isnothing(zero_Rindex)
            global zero_Rindex = i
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
@assert length(unique_Rindices) == div(size(hdata_opt.aRmat, 1)-1, 2) "Number of unique indices does not match expected value"

# ============================================================================
# Check hermiticity
# ============================================================================
# check hermiticity
for idx in 1:size(hdata.HR, 3)
    idx_opposite = opposite_indices[idx]
    hermiticity_norm = norm(hdata.HR[:,:,idx] - hdata.HR[:,:,idx_opposite]')/norm(hdata.HR[:,:,idx])
    @assert hermiticity_norm < 1e-10 "Hermiticity check failed for index $idx"

    # check the weight of opposite vectors are equal
    @assert wtR[idx] ≈ wtR[idx_opposite] "Weights of opposite vectors do not match for index $idx"
end

# ============================================================================
# Filter matrices for optimization
# ============================================================================
# filter matrices
aRmat_new = aRmat[unique_Rindices, :]

HR_zeroidx = @MMatrix zeros(ComplexF64, nw, nw)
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
    Hk = @MMatrix(zeros(ComplexF64, nw, nw)),
    dHdkx = @MMatrix(zeros(ComplexF64, nw, nw)),
    dHdky = @MMatrix(zeros(ComplexF64, nw, nw)),
    dHdkz = @MMatrix(zeros(ComplexF64, nw, nw))
)

hdata_opt_opt = (aRmat=aRmat_new, 
            HR=HR_new_new,
            HR_zeroidx=HR_zeroidx,
            Kder=Kder,
            wcdiff=wcdiff, 
            nw=Val(nw),
            blatt=SMatrix{3,3}(permutedims(blatt)),
            bff=bff
            )

# ============================================================================
# Optimized buildHk function
## ============================================================================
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
buildHk_opt(kpt) = buildHk(kpt; hdata_opt_opt...)

kpt = SA[0.0, 0.1, 0.3];
H1, dH1x, dH1y, dH1z = get_hamiltonian(kpt)
H2, dH2x, dH2y, dH2z = buildHk_opt(kpt)
H1-H2 |> norm |> println
dH1x - dH2x |> norm |> println
dH1y - dH2y |> norm |> println
dH1z - dH2z |> norm |> println
@btime buildHk($kpt; h...) setup=(h=deepcopy($hdata_opt_opt));
#@btime buildHk_opt($kpt);

# ============================================================================
# Check HR matrix size
## ============================================================================
hdata_opt_opt.HR |> size

# ============================================================================
# Compute sparsity of HR matrix
# ============================================================================
# compute sparcity
using SparseArrays
size_total = hdata_opt_opt.HR |> length 
Hr_sparse = sparse(hdata_opt_opt.HR)
sparsity = 1.0 - nnz(Hr_sparse)/(size_total)
println("Sparsity of HR matrix: $sparsity")

# ============================================================================
# Profile buildHk_opt
# ============================================================================
@profview (for i = 1:1000; buildHk_opt(kpt); end)

##
using MKL
using LinearAlgebra, BenchmarkTools

# Problem dimensions similar to Wannier calculations
NW  = 30                    # feels realistic
nR  = 3000                   # number of R-vectors
M   = NW^2                  # HR rows
K   = nR                    # HR columns
N   = 4                     # 4 columns in super_phase

# Allocate contiguous matrices
A = randn(ComplexF64, M, K)
B = randn(ComplexF64, K, N)
C1 = zeros(ComplexF64, M, N)   # for GEMM
C2 = zeros(ComplexF64, M, N)   # for 4×GEMV

println("Shapes:")
println("A: $(size(A)), B: $(size(B)), C: $(size(C1))")

# --------------------------
# GEMM benchmark
# --------------------------
println("\nBenchmark GEMM:")
t_gemm = @belapsed mul!($C1, $A, $B)
println("GEMM time: ", t_gemm, " seconds")

# --------------------------
# 4 × GEMV benchmark
# --------------------------
println("\nBenchmark 4×GEMV:")
t_gemv = @belapsed begin
    @inbounds for j in 1:4
        mul!(view($C2, :, j), $A, view($B, :, j))
    end
end
println("4×GEMV time: ", t_gemv, " seconds")

println("\nSpeedup GEMV/GEMM = ", t_gemv / t_gemm)

