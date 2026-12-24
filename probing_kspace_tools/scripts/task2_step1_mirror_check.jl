# probing_kspace_tools: Task 2 (nodal line), step 1: thread-safe H(k) and the σ_h operator in the Wannier basis.
#
#   (from the Photocurrents folder)
#   julia -t 6 --project=. probing_kspace_tools/scripts/task2_step1_mirror_check.jl [config.toml]
#
# Checks
#   A. hk(m,k) (probing_kspace_tools/src/hk_eigen.jl) equals H(k) of pc.buildHk_d2
#   B. hk is thread safe (threaded == serial eigenvalues); timing
#   C. Wannier-function table vs Wannier centres (spin pairs share a centre; mirror partners exist)
#   D. U unitary, U² = −1
#   E. H(σk) = U H(k) U† at random generic k (both Bloch conventions; TRS and non-TRS model)
#   F. On the planes k3 = 0, ½: [M(k), H(k)] = 0, M² ∝ 1, two 14-dim sectors, eigenstate mirror purity
#   G. Sector-resolved bands along Γ–M–K–Γ (k_z = 0) and A–L–H–A (k_z = π/c) with the
#      crossings between opposite sectors in E_F ± window (a first look at the nodal lines)
# Outputs in probing_kspace_tools/<output.dir>/step1_mirror_check/: report.txt, sector_bands_kz*.dat, path_crossings.dat

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
using Random
using Printf
using Dates
using TOML
import Photocurrents as pc

const TOOLS = normpath(joinpath(@__DIR__, ".."))          # probing_kspace_tools/
const PCROOT = normpath(joinpath(TOOLS, ".."))            # Photocurrents/
include(joinpath(TOOLS, "src", "hk_eigen.jl"))
include(joinpath(TOOLS, "src", "mirror.jl"))

cfgfile = length(ARGS) >= 1 ? ARGS[1] : joinpath(TOOLS, "configs", "task2_nodal_line.toml")
cfg = TOML.parsefile(cfgfile)
seed = normpath(joinpath(PCROOT, cfg["model"]["seedname"]))
EF = cfg["model"]["Efermi"]
mc = cfg["mirror"]
win = cfg["nodal"]["window"]
outdir = joinpath(TOOLS, cfg["output"]["dir"], "step1_mirror_check")
mkpath(outdir)

report = IOBuffer()
say(args...) = (println(args...); println(report, args...))
say("# Task 2 step 1: H(k) builder and σ_h operator — $(now())")
say("# config: $cfgfile")
say("# model:  $seed (trs = $(cfg["model"]["trs"])), E_F = $EF eV, Julia threads = $(Threads.nthreads())")

m = load_wannier_model(seed; trs=cfg["model"]["trs"])
nw = m.nw
rng = MersenneTwister(1234)
nr = mc["n_random_k"]
krand = [SVector{3,Float64}(rand(rng, 3)) for _ in 1:nr]

# ---------------------------------------------------------------- A
Hd2, _, _ = pc.get_dft_hamiltonian_function_d2(seed; trs=cfg["model"]["trs"])
errA = maximum(opnorm(Matrix(hk(m, k)) - Matrix(Hd2(k)[1])) for k in krand)
say("\n[A] max ‖hk − H(buildHk_d2)‖₂ over $nr random k: $(@sprintf("%.2e", errA)) eV  ", errA < 1e-10 ? "PASS" : "FAIL")

# ---------------------------------------------------------------- B
kB = [SVector{3,Float64}(rand(rng, 3)) for _ in 1:600]
Eser = [eigvals_k(m, k) for k in kB]
Ethr = Vector{Vector{Float64}}(undef, length(kB))
Threads.@threads for i in eachindex(kB)
    Ethr[i] = eigvals_k(m, kB[i])
end
errB = maximum(maximum(abs.(Eser[i] - Ethr[i])) for i in eachindex(kB))
t_hk = @elapsed for k in kB; eigvals_k(m, k); end
t_d2 = @elapsed for k in kB[1:100]; eigvals(Hd2(k)[1]); end
say("[B] threaded vs serial eigenvalues, 600 k: max diff $(@sprintf("%.1e", errB)) eV  ", errB == 0 ? "PASS" : "FAIL")
say(@sprintf("    time per k (H + eigvals, 1 thread): hk %.2f ms, buildHk_d2 %.2f ms", 1e3t_hk / 600, 1e3t_d2 / 100))

# ---------------------------------------------------------------- C
tab = orbital_table(mc["projections"]; spin_interleaved=mc["spin_interleaved"])
@assert length(tab) == nw
pairerr = maximum(norm(m.wc[:, 2i-1] - m.wc[:, 2i]) for i in 1:nw÷2)
U, partner, Rimg = mirror_matrix(m, tab; center_tol=mc["center_tol"])
say("\n[C] Wannier-function table (from config) and centres (Å):")
say("    max distance between the ↑/↓ centres of one orbital: $(@sprintf("%.1e", pairerr)) Å  ", pairerr < 1e-3 ? "PASS" : "FAIL")
say("     WF  species atom orbital spin     x         y         z      → σ partner (R)   parity")
for j in 1:nw
    t = tab[j]
    say(@sprintf("    %3d  %-6s %3d   %-7s %3s  %8.4f  %8.4f  %8.4f   → %3d  %-12s %+d", j, t.species, t.atom, t.orbital,
                 t.spin == 1 ? "↑" : "↓", m.wc[1, j], m.wc[2, j], m.wc[3, j], partner[j], string(Tuple(Rimg[:, j])),
                 MIRROR_Z_PARITY[t.orbital]))
end

# ---------------------------------------------------------------- D
errU = opnorm(U' * U - I)
errU2 = opnorm(U * U + I)
say("\n[D] ‖U†U − 1‖ = $(@sprintf("%.1e", errU)), ‖U² + 1‖ = $(@sprintf("%.1e", errU2))  ", max(errU, errU2) < 1e-12 ? "PASS" : "FAIL")

# ---------------------------------------------------------------- E
say("\n[E] ‖H(σk) − U H(k) U†‖₂ at $nr random generic k (eV):")
function residual_stats(model, label)
    r = [mirror_residual(model, U, k) for k in krand]
    say(@sprintf("    %-26s max %.2e   median %.2e", label, maximum(r), sort(r)[end÷2]))
    return maximum(r)
end
resE = residual_stats(m, "model used (trs = $(cfg["model"]["trs"]))")
m_other = load_wannier_model(seed; trs=!cfg["model"]["trs"])
residual_stats(m_other, "comparison (trs = $(!cfg["model"]["trs"]))")
say("    (conj(U) = −U here, so the two Bloch-phase conventions give the same test)")

# ---------------------------------------------------------------- F
say("\n[F] On the mirror planes, M(k) = V(G)† U:")
sectors = Dict{Float64,Any}()
for k3 in cfg["nodal"]["planes"]
    M = mirror_operator(m, U, k3)
    Q1, Q2, λ1, λ2, errM2 = mirror_sectors(M)
    kp = [SVector(rand(rng), rand(rng), k3) for _ in 1:nr]
    comm = [opnorm(M * Matrix(hk(m, k)) - Matrix(hk(m, k)) * M) for k in kp]
    leak = [sector_eigvals(m, Q1, Q2, k)[3] for k in kp]
    # mirror purity of the eigenstates: |⟨ψ|P1|ψ⟩ − ⟨ψ|P2|ψ⟩|, using only non-degenerate states
    pur = Float64[]
    for k in kp
        F = eigen(hk(m, k))
        for n in 1:nw
            gap = min(n > 1 ? F.values[n] - F.values[n-1] : Inf, n < nw ? F.values[n+1] - F.values[n] : Inf)
            gap > 1e-3 || continue
            ψ = F.vectors[:, n]
            push!(pur, abs(norm(Q1' * ψ)^2 - norm(Q2' * ψ)^2))
        end
    end
    sectors[k3] = (Q1=Q1, Q2=Q2, λ1=λ1, λ2=λ2)
    say(@sprintf("    k3 = %.1f: λ = %s, %s (sector sizes %d, %d)", k3, string(round(λ1; digits=6)),
                 string(round(λ2; digits=6)), size(Q1, 2), size(Q2, 2)))
    say(@sprintf("              ‖M² − λ1²‖₂ = %.1e (Wannier-centre asymmetry)", errM2))
    say(@sprintf("              max ‖[M,H]‖₂ = %.2e eV, max ‖Q1†HQ2‖₂ = %.2e eV, min eigenstate purity = %.6f",
                 maximum(comm), maximum(leak), minimum(pur)))
end

# ---------------------------------------------------------------- G
say("\n[G] Sector-resolved bands and crossings between opposite sectors with E − E_F in ±$win eV:")
paths = Dict(0.0 => (["Γ", "M", "K", "Γ"], [(0, 0, 0), (0.5, 0, 0), (1 / 3, 1 / 3, 0), (0, 0, 0)]),
             0.5 => (["A", "L", "H", "A"], [(0, 0, 0.5), (0.5, 0, 0.5), (1 / 3, 1 / 3, 0.5), (0, 0, 0.5)]))
npts = cfg["nodal"]["path_points"]
xings = IOBuffer()
println(xings, "# k3\tx (1/Å)\tsegment\tk1\tk2\tE − E_F (eV)\tband in sector 1\tband in sector 2")
for k3 in cfg["nodal"]["planes"]
    labels, corners = paths[k3]
    ks, x = kpath(m, corners; npts)
    s = sectors[k3]
    E1 = zeros(length(ks), size(s.Q1, 2)); E2 = zeros(length(ks), size(s.Q2, 2)); lk = 0.0
    for (i, k) in enumerate(ks)
        e1, e2, l = sector_eigvals(m, s.Q1, s.Q2, k)
        E1[i, :] = e1 .- EF; E2[i, :] = e2 .- EF; lk = max(lk, l)
    end
    xt = x[1:npts-1:end]
    open(joinpath(outdir, @sprintf("sector_bands_kz%s.dat", k3 == 0 ? "0" : "pi")), "w") do io
        println(io, "# Sector-resolved Wannier bands on the plane k3 = $k3; E − E_F (eV), E_F = $EF")
        println(io, "# sector 1: λ = $(s.λ1), sector 2: λ = $(s.λ2); max inter-sector block $(lk) eV")
        println(io, "# ticks: ", join(xt, " "))
        println(io, "# labels: ", join(labels, " "))
        println(io, "# columns: x (1/Å), k1, k2, k3, E1_1..E1_$(size(E1,2)), E2_1..E2_$(size(E2,2))")
        for i in eachindex(ks)
            println(io, join([x[i]; ks[i]...; E1[i, :]; E2[i, :]], "\t"))
        end
    end
    nx = 0
    for a in axes(E1, 2), b in axes(E2, 2), i in 1:length(ks)-1
        d0 = E1[i, a] - E2[i, b]; d1 = E1[i+1, a] - E2[i+1, b]
        (sign(d0) != sign(d1) && d0 != 0) || continue
        t = d0 / (d0 - d1)
        E = E1[i, a] + t * (E1[i+1, a] - E1[i, a])
        abs(E) <= win || continue
        xx = x[i] + t * (x[i+1] - x[i]); kk = ks[i] + t * (ks[i+1] - ks[i])
        seg = searchsortedlast(xt, xx); seg = clamp(seg, 1, length(labels) - 1)
        println(xings, join([k3, round(xx; digits=5), "$(labels[seg])–$(labels[seg+1])",
                             round(kk[1]; digits=5), round(kk[2]; digits=5), round(E; digits=4), a, b], "\t"))
        nx += 1
    end
    say("    k3 = $k3 ($(join(labels, "–"))): $nx crossings")
end
write(joinpath(outdir, "path_crossings.dat"), String(take!(copy(xings))))
for l in split(String(take!(xings)), '\n')
    isempty(l) || say("    ", l)
end

write(joinpath(outdir, "report.txt"), String(take!(report)))
println("\nwrote $(outdir)")
