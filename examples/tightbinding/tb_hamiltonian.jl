using StaticArrays
using LinearAlgebra

# Tight-binding model parameters
const t = 1.0
const gamma = 0.8 * t
const M = 2 * t

function hamiltonian(k, Efermi=0.0)
    kx, ky, kz = k
    H = SA[
        -(-M + t * (cos(kx) + cos(ky) + cos(kz))) + gamma * sin(kz) - Efermi    -(t * sin(kx) - im * t * sin(ky))
        -(t * sin(kx) + im * t * sin(ky))                                        -(M - t * (cos(kx) + cos(ky) + cos(kz))) + gamma * sin(kz) - Efermi
    ]
    return Hermitian(H)
end

function hamiltonian_derivatives(k)
    kx, ky, kz = k
    dHdkx = SA[
        -(t * (-sin(kx)))         -(t * cos(kx))
        -(t * cos(kx))            -(-t * (-sin(kx)))
    ]

    dHdky = SA[
        -(t * (-sin(ky)))         -((-im) * t * cos(ky))
        -((im) * t * cos(ky))     -(-t * (-sin(ky)))
    ]

    dHdkz = SA[
        -(t * (-sin(kz))) + gamma * cos(kz)    0
        0                                       -(-t * (-sin(kz))) + gamma * cos(kz)
    ]

    return Hermitian(dHdkx), Hermitian(dHdky), Hermitian(dHdkz)
end

function get_tb_hamiltonian(k, Efermi=0.0)
    Hk = hamiltonian(k, Efermi)
    dHdkx, dHdky, dHdkz = hamiltonian_derivatives(k)
    return Hk, dHdkx, dHdky, dHdkz
end