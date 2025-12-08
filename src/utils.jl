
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

function get_shift_prefactor(Vcell)
    V = Unitful.V          # voltage unit
    eV = Unitful.eV        # Electronvolt unit
    Å = Unitful.Å          # Angstrom unit
    μA = Unitful.μA        # Microampere unit
    e_c = Unitful.q          # Elementary charge
    ħ   = Unitful.ħ          # Reduced Planck constant

    ku = 1.0/Å             # Unit of wavevector
    ru = eV / ku / eV      # Unit of position operator
    rgu = ru/ ku             # Unit of generalized derivative of position operator
    δu = ħ / eV            # Unit of δ(ω_nm - ω) = ħ δ(E_n - E_m - ħω)

    # not including (1/(2π)^3), gets cancelled by changing to normalized units
    C3d = -π*e_c^3/ħ^2 * (ku^3/Vcell) * ru * rgu * δu  # Constant factor in shift current formulas
    @assert Unitful.dimension(C3d) == Unitful.dimension(μA/V^2) "Shift current prefactor has incorrect dimensions"
    C3d = Unitful.uconvert(μA/V^2, C3d)
    return Unitful.ustrip(C3d)  # remove units for numerical calculations
end

function get_injection_prefactor(Vcell, τps)
    τps = τps * Unitful.ps  
    V = Unitful.V          # voltage unit
    eV = Unitful.eV        # Electronvolt unit
    Å = Unitful.Å          # Angstrom unit
    μA = Unitful.μA        # Microampere unit
    e_c = Unitful.q          # Elementary charge
    ħ   = Unitful.ħ          # Reduced Planck constant

    ku = 1.0/Å             # Unit of wavevector
    ru = eV / ku / eV      # Unit of position operator
    Δu = 1/ħ * eV / ku                # Unit of velocity operator (include 1/ħ)
    δu = ħ / eV            # Unit of δ(ω_nm - ω) = ħ δ(E_n - E_m - ħω)

    # not including (1/(2π)^3), gets cancelled by changing to normalized units
    C3d = τps*(π/2)*e_c^3/ħ^2 * (ku^3/Vcell) * Δu * ru^2 * δu  # Constant factor in shift current formulas

    @assert Unitful.dimension(C3d) == Unitful.dimension(μA/V^2) "Shift current prefactor has incorrect dimensions"
    C3d = Unitful.uconvert(μA/V^2, C3d)
    return Unitful.ustrip(C3d)  # remove units for numerical calculations
end