using Profile
import Photocurrents as pc
using StaticArrays

seedname = "/math/home/rarrieta/Downloads/NLO conductivity - Velocity gauge - DFT outputs/MoS2 DFT ouputs/"
get_dft_hamiltonian, nw = pc.get_dft_hamiltonian_function(seedname)

# compile once
kG = SA[0.0, 0.0, 0.0];
get_dft_hamiltonian(kG)

##  Profile hamiltonian
@profview get_dft_hamiltonian(kG)

@profview (for i = 1:1000; get_dft_hamiltonian(kG); end)
# 99% of the time is spent in gemv

## Profile shift current integrand
ωvec = [2.5]
eps = 0.05
Efermi = -2.0
integrand = pc.get_shift_integrand(get_dft_hamiltonian, ωvec, Efermi, eps)

integrand(kG)
@profview (for i = 1:1000; integrand(kG); end)
# 70% of the time is spent in building the hamiltonian