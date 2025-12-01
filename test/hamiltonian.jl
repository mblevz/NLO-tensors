using Test
using StaticArrays
using LinearAlgebra
import Photocurrents as pc

#seedname = "/home/rodrigo/Descargas/NLO conductivity - Velocity gauge - DFT outputs/MoS2 DFT ouputs/"
seedname = "/home/rodrigo/Descargas/PbTaSe2_DFT/"

# Check that hamiltonian is working correctly

get_dft_hamiltonian, nw = pc.get_dft_hamiltonian_function(seedname)

kG = SA[0.2, 0.1, 0.3];
Hk, dHdkx, dHdky, dHdkz = get_dft_hamiltonian(kG)

get_dft_hamiltonian_old, _ = pc.get_dft_hamiltonian_function_oldversion(seedname)
Hk_old, dHdkx_old, dHdky_old, dHdkz_old = get_dft_hamiltonian_old(kG)

@test isapprox(Hk,Hk_old)
@test isapprox(dHdkx,dHdkx_old)
@test isapprox(dHdky,dHdky_old)
@test isapprox(dHdkz,dHdkz_old)
