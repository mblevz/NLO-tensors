
function check_hamiltonian(get_hamiltonian; period=2π, dim=3)
    k1 = rand(dim)*period
    k2 = k1 .+ period 
    H_and_derivatives_1 = get_hamiltonian(k1)
    H_and_derivatives_2 = get_hamiltonian(k2)

    @assert length(H_and_derivatives_1) == dim + 1 "Expected $(dim + 1) outputs (Hamiltonian + $dim derivatives), got $(length(H_and_derivatives_1))"
    @assert length(H_and_derivatives_2) == dim + 1 "Expected $(dim + 1) outputs (Hamiltonian + $dim derivatives), got $(length(H_and_derivatives_2))"

    default_size = size(H_and_derivatives_1[1])
    for (M1, M2) in zip(H_and_derivatives_1, H_and_derivatives_2)
        @assert size(M1) == default_size "All returned matrices must have the same size"
        # check hermiticity
        @assert isa(M1, Hermitian) "Returned matrix is not Hermitian"
        # check periodicity of eigenvalues
        eigD1, _ = eigen(M1)
        eigD2, _ = eigen(M2)
        @assert all(isapprox.(eigD1, eigD2)) "Eigenvalues are not periodic with period $period"
    end
end