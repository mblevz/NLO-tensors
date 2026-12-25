# probing_kspace_tools: Task 2b: Fermi-surface cuts of the Wannier model on planes of constant k_z.
#
#   (from the Photocurrents folder)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2b_fermi_surface.jl [config.toml]
#
# Method: all 28 eigenvalues E_n(k) − E_F on a Cartesian (kx, ky) grid enclosing the hexagonal BZ slice at each
# k3 in [grid].planes. The Fermi surface in that plane is the set of zero contours of E_n − E_F (drawn in the
# manuscript notebook with a contour routine, band by band). Same model, E_F and H(k) as all other tasks
# (src/hk_eigen.jl: hk = pc.buildHk conventions).
# Checks
#   A. hk at a few grid points equals pc's Hamiltonian (via eigenvalues of pc.get_dft_hamiltonian_function_d2)
#   B. periodicity: E(k) = E(k + b1), E(k + b2) at random k
#   C. C3 and time reversal: E(R3 k) = E(k), E(−k) = E(k) at random k in the plane
# Outputs in probing_kspace_tools/<output.dir>/:
#   fermi_surface.h5 — per plane "kz_<k3>": E_minus_EF (nb × ny × nx), kx, ky (1/Å); attributes: parameters,
#   blatt, hexagon corner radius |K|, bands that cross E_F in each plane; summary.txt

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
using Random
using Printf
using Dates
using TOML
using HDF5
import Photocurrents as pc

const TOOLS = normpath(joinpath(@__DIR__, ".."))
const PCROOT = normpath(joinpath(TOOLS, ".."))
include(joinpath(TOOLS, "src", "hk_eigen.jl"))

cfgfile = length(ARGS) >= 1 ? ARGS[1] : joinpath(TOOLS, "configs", "task2b_fermi_surface.toml")
cfg = TOML.parsefile(cfgfile)
seed = normpath(joinpath(PCROOT, cfg["model"]["seedname"]))
EF = cfg["model"]["Efermi"]
gc = cfg["grid"]
outdir = joinpath(TOOLS, cfg["output"]["dir"])
mkpath(outdir)
outfile = joinpath(outdir, "fermi_surface.h5")
isfile(outfile) && error("$outfile exists; move it or change [output].dir (results are never overwritten)")
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end

report = IOBuffer()
say(args...) = (println(args...); println(report, args...))
say("# Task 2b: Fermi-surface cuts — $(now()), git $gitcommit")
say("# config: $cfgfile")
say("# model: $seed (trs = $(cfg["model"]["trs"])), E_F = $EF eV; threads $(Threads.nthreads())")

m = load_wannier_model(seed; trs=cfg["model"]["trs"])
B = m.blatt                                   # columns = b1, b2, b3 (1/Å)
B2inv = inv(B[1:2, 1:2])
Kc = B[1:2, 1:2] * [1 / 3, 1 / 3]
rK = norm(Kc)                                 # hexagon corner radius |K| (1/Å)
rM = norm(B[1:2, 1]) / 2                      # centre-to-edge |M|
say(@sprintf("# |K| = %.5f 1/Å, |M| = %.5f 1/Å", rK, rM))

nx = gc["nx"]; pad = gc["pad"]
xmax = rK * (1 + pad); ymax = rM + rK * pad
dx = 2xmax / (nx - 1)
ny = 2 * round(Int, ymax / dx) + 1
kx = collect(range(-xmax, xmax, length=nx))
ky = collect(range(-(ny - 1) / 2 * dx, (ny - 1) / 2 * dx, length=ny))
say(@sprintf("# grid %d × %d (kx × ky), spacing %.5f 1/Å", nx, ny, dx))

frac(x, y, k3) = (f = B2inv * [x, y]; (f[1], f[2], k3))
Ek(k) = eigvals(Hermitian(Matrix(hk(m, k)))) .- EF

# ---- checks
rng = MersenneTwister(3)
let
    ham, _, _ = pc.get_dft_hamiltonian_function_d2(seed; trs=cfg["model"]["trs"])
    errA = maximum(1:5) do _
        k = (rand(rng), rand(rng), rand(rng))
        maximum(abs.(Ek(k) .- (sort(real(eigvals(Hermitian(Matrix(ham(SVector(k...))[1]))))) .- EF)))
    end
    say(@sprintf("[A] hk vs pc.get_dft_hamiltonian_function_d2: max |ΔE| = %.1e eV  %s", errA, errA < 1e-8 ? "PASS" : "FAIL"))
end

nb = m.nw
h5open(outfile, "w") do f
    attrs(f)["description"] = "Fermi-surface cuts: eigenvalues E_n(k) − E_F of the 28-band Wannier model on Cartesian (kx, ky) grids at fixed k3"
    attrs(f)["config_toml"] = read(cfgfile, String)
    attrs(f)["model"] = seed
    attrs(f)["Efermi_eV"] = EF
    attrs(f)["blatt_invA"] = B
    attrs(f)["rK_invA"] = rK
    attrs(f)["rM_invA"] = rM
    attrs(f)["git_commit"] = gitcommit
    attrs(f)["date"] = string(now())
    attrs(f)["conventions"] = "kx, ky Cartesian (1/Å), same frame as blatt (columns = b1, b2, b3); k_frac = inv(blatt[1:2,1:2]) * [kx, ky]. E_minus_EF[n, iy, ix] sorted ascending in n (band index n = 1..28 as in all other tasks)."
    for k3 in gc["planes"]
        say("\n== plane k3 = $k3 ==")
        errB = maximum(1:20) do _
            k = (rand(rng), rand(rng), k3)
            max(maximum(abs.(Ek(k) .- Ek((k[1] + 1, k[2], k3)))), maximum(abs.(Ek(k) .- Ek((k[1], k[2] + 1, k3)))))
        end
        say(@sprintf("[B] periodicity: max |ΔE| = %.1e eV  %s", errB, errB < 1e-8 ? "PASS" : "FAIL"))
        R3 = [cos(2π / 3) -sin(2π / 3); sin(2π / 3) cos(2π / 3)]
        errC3, errT = 0.0, 0.0
        for _ in 1:20
            v = (rand(rng, 2) .- 0.5) .* 2rK
            E0 = Ek(frac(v..., k3))
            errC3 = max(errC3, maximum(abs.(E0 .- Ek(frac((R3 * v)..., k3)))))
            errT = max(errT, maximum(abs.(E0 .- Ek(frac((-v)..., -k3)))))
        end
        say(@sprintf("[C] C3: max |ΔE| = %.1e eV; time reversal E(−k) = E(k): max |ΔE| = %.1e eV", errC3, errT))

        E = zeros(nb, ny, nx)
        t = @elapsed Threads.@threads for ix in 1:nx
            for iy in 1:ny
                E[:, iy, ix] = Ek(frac(kx[ix], ky[iy], k3))
            end
        end
        say(@sprintf("    %d k-points in %.1f s", nx * ny, t))
        # bands that cross E_F inside the hexagon (|ky| ≤ √3/2 rK and the slanted edges)
        inhex = [abs(ky[iy]) <= rM && abs(ky[iy]) <= sqrt(3) * (rK - abs(kx[ix])) for iy in 1:ny, ix in 1:nx]
        cross = [n for n in 1:nb if minimum(E[n, :, :][inhex]) < 0 < maximum(E[n, :, :][inhex])]
        for n in cross
            En = E[n, :, :][inhex]
            say(@sprintf("    band %2d crosses E_F: E − E_F from %+.3f to %+.3f eV, occupied fraction of the slice %.3f",
                         n, minimum(En), maximum(En), count(<(0), En) / length(En)))
        end
        g = create_group(f, @sprintf("kz_%.1f", k3))
        g["E_minus_EF"] = E
        g["kx"] = kx
        g["ky"] = ky
        attrs(g)["k3"] = k3
        attrs(g)["bands_crossing_EF"] = cross
    end
end
write(joinpath(outdir, "summary.txt"), String(take!(report)))
println("wrote $outfile")
