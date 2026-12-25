# Gapped-model check of velocity_gauge.jl: GaAs (Wannier model, 8 bands, gap 1.27 eV, E_F mid-gap).
# In an insulator the Fermi-surface terms vanish, so the velocity gauge (Parker et al. Eq. 43) and the
# length-gauge kernel (pc.integrate_chi2_terms, Sipe–Shkrebtii) must give the same χ(2) once the k-sum converges.
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/velocity_gauge/check_gapped_GaAs.jl      (from the Photocurrents folder)
# Output: this file's printout, also saved to check_gapped_GaAs.txt.

using LinearAlgebra, StaticArrays, Printf, Random
BLAS.set_num_threads(1)
import Photocurrents as pc
include(joinpath(@__DIR__, "velocity_gauge.jl"))

SEED = normpath(joinpath(@__DIR__, "../../../GaAs DFT outputs/w90data"))
MESHES = [12, 18, 26]                    # N×N×N; the two gauges should converge to each other as N grows
SHIFT = (0.137, 0.381, 0.713)            # irrational-looking mesh shift: keeps k off the high-symmetry lines (band degeneracies)
OMEGAS = [0.3, 0.8, 1.5, 2.5, 3.5, 4.5]  # eV
GAMMA = 0.1                              # eV, broadening ω → ω + iγ in both gauges
COMPS = [(1, 2, 3), (2, 2, 2)]           # χ_xyz (allowed in Td) and χ_yyy (zero by symmetry: shows the k-sum error)

out = IOBuffer()
say(s) = (println(s); println(out, s))
m = load_model(SEED)
Hd2, nw, Vcell = pc.get_dft_hamiltonian_function_d2(SEED)

say("1. Derivatives of H(k) (velocity_gauge.jl) vs pc.buildHk_d2 and finite differences, at a random k")
k = SVector{3}(rand(Xoshiro(1), 3))
D = hamiltonian_derivatives(m, k)
H, dx, dy, dz, d2 = Hd2(k)
say(@sprintf("   max |difference| vs buildHk_d2:  H %.1e   ∂x %.1e  ∂y %.1e  ∂z %.1e   ∂x∂y %.1e  ∂z∂z %.1e   (eV, eV·Å, eV·Å²)",
             norm(D[()] - H), norm(D[(1,)] - dx), norm(D[(2,)] - dy), norm(D[(3,)] - dz), norm(D[(1, 2)] - d2.xy), norm(D[(3, 3)] - d2.zz)))
δ = 1e-4                                 # 1/Å
for key in ((1, 2, 3), (1, 1, 2), (2, 2, 2))
    dk = inv(m.blatt) * (δ .* [key[3] == j for j in 1:3])      # Cartesian step δ along key[3], in fractional units
    fd = (hamiltonian_derivatives(m, k + dk)[key[1:2]] - hamiltonian_derivatives(m, k - dk)[key[1:2]]) / (2δ)
    say(@sprintf("   ∂%s H vs central difference of ∂%s H: rel. err %.1e", join("xyz"[collect(key)]), join("xyz"[collect(key[1:2])]), norm(D[key] - fd) / norm(D[key])))
end

say("\n2. χ(2)(−2ω; ω, ω), velocity gauge vs length gauge (kernel units), γ = $GAMMA eV")
for N in MESHES
    kpts = vec([SVector{3}((i + SHIFT[1]) / N, (j + SHIFT[2]) / N, (l + SHIFT[3]) / N) for i in 0:N-1, j in 0:N-1, l in 0:N-1])
    E4 = [eigvals(Hermitian(Hd2(k)[1]))[4:5] for k in kpts]             # bands 4 (VB top), 5 (CB bottom)
    EF = (maximum(first.(E4)) + minimum(last.(E4))) / 2
    # length gauge: η = 0 (no regularisation of 1/ω_nm: not needed with a gap), tiny skip thresholds
    L = dropdims(sum(pc.integrate_chi2_terms(Hd2, OMEGAS, kpts; comps=COMPS, Efermi=EF, eps=GAMMA, η=0.0,
                                             eps_ω=1e-10, eps_res=1e-10, progress=false)[1].sum; dims=2); dims=2)
    V = shg_chi(m, kpts, OMEGAS .+ im * GAMMA, COMPS, EF)
    say("   mesh $(N)×$(N)×$(N), E_F = $(round(EF; digits=3)) eV")
    say("     ħω (eV)   χ_xyz length            χ_xyz velocity          |vel − len|/|len|    |χ_yyy| len, vel (should be 0)")
    for i in eachindex(OMEGAS)
        say(@sprintf("     %5.2f   %+8.4f %+8.4fi   %+8.4f %+8.4fi   %.1e            %.1e, %.1e", OMEGAS[i], real(L[i, 1]), imag(L[i, 1]),
                     real(V[i, 1]), imag(V[i, 1]), abs(V[i, 1] - L[i, 1]) / abs(L[i, 1]), abs(L[i, 2]), abs(V[i, 2])))
    end
end
write(joinpath(@__DIR__, "check_gapped_GaAs.txt"), String(take!(out)))
