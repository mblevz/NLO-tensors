# probing_kspace_tools: Task 2b (3D): eigenvalues on a 3D grid for Fermi-surface isosurfaces.
#
#   (from the Photocurrents folder)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2b_fermi_surface_3d.jl [config.toml]
#
# Method: E_n(k) − E_F of the 28-band Wannier model (src/hk_eigen.jl, same H(k) as all tasks) on a Cartesian
# (kx, ky, kz) grid enclosing the hexagonal-prism BZ ([grid3d] of the config). The Fermi surface of band n is the
# zero isosurface of E_n − E_F; it is built and drawn in examples/PbTaSe2/manuscript plotting/
# "PbTaSe2 Fermi surface.ipynb" (clipped to the prism there).
# Same H(k) as task2b_fermi_surface.jl, whose check [A] compares it with pc.get_dft_hamiltonian_function_d2.
# Output: <output.dir>/<grid3d.out>: E_minus_EF (nbands_kept × nz × ny × nx in Julia order), kx, ky, kz (1/Å),
#   bands (1-based indices kept); attributes: parameters, blatt, |K|, |M|, b3/2.

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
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
g3 = cfg["grid3d"]
outdir = joinpath(TOOLS, cfg["output"]["dir"])
mkpath(outdir)
outfile = joinpath(outdir, g3["out"])
isfile(outfile) && error("$outfile exists; move it or change [grid3d].out (results are never overwritten)")
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) *
                (isempty(read(`git -C $PCROOT status --porcelain`, String)) ? "" : "-dirty") catch; "unknown" end
println("# Task 2b (3D) — $(now()), git $gitcommit; threads $(Threads.nthreads())")

m = load_wannier_model(seed; trs=cfg["model"]["trs"])
B = m.blatt
Binv = inv(B)
rK = norm(B[1:2, 1:2] * [1 / 3, 1 / 3]); rM = norm(B[1:2, 1]) / 2; hz = norm(B[:, 3]) / 2
nx, pad = g3["nx"], g3["pad"]
xmax = rK * (1 + pad); dx = 2xmax / (nx - 1)
ny = 2 * round(Int, (rM + pad * rK) / dx) + 1
nz = 2 * round(Int, (hz + pad * rK) / dx) + 1
kx = collect(range(-xmax, xmax, length=nx))
ky = collect(range(-(ny - 1) / 2 * dx, (ny - 1) / 2 * dx, length=ny))
kz = collect(range(-(nz - 1) / 2 * dx, (nz - 1) / 2 * dx, length=nz))
@printf("# |K| = %.4f, |M| = %.4f, |b3|/2 = %.4f 1/Å; grid %d × %d × %d, spacing %.4f 1/Å\n", rK, rM, hz, nx, ny, nz, dx)

nb = m.nw
E = zeros(Float32, nb, nz, ny, nx)
t = @elapsed Threads.@threads for ix in 1:nx
    for iy in 1:ny, iz in 1:nz
        f = Binv * [kx[ix], ky[iy], kz[iz]]
        E[:, iz, iy, ix] = eigvals(Hermitian(Matrix(hk(m, (f[1], f[2], f[3]))))) .- EF
    end
end
@printf("# %d k-points in %.0f s\n", nx * ny * nz, t)
keep = [n for n in 1:nb if minimum(E[n, :, :, :]) < 0 < maximum(E[n, :, :, :])]
println("# bands crossing E_F: ", keep)

h5open(outfile, "w") do f
    attrs(f)["description"] = "E_n(k) − E_F (Float32) of the 28-band Wannier model on a Cartesian 3D grid enclosing the hexagonal-prism BZ, for Fermi-surface isosurfaces; only bands crossing E_F are stored"
    attrs(f)["config_toml"] = read(cfgfile, String)
    attrs(f)["model"] = seed
    attrs(f)["Efermi_eV"] = EF
    attrs(f)["blatt_invA"] = B
    attrs(f)["rK_invA"] = rK; attrs(f)["rM_invA"] = rM; attrs(f)["half_b3_invA"] = hz
    attrs(f)["git_commit"] = gitcommit; attrs(f)["date"] = string(now())
    attrs(f)["conventions"] = "Julia order E_minus_EF[band, iz, iy, ix] (h5py reads it reversed: [ix, iy, iz, band]); bands = 1-based indices in the sorted 28-band spectrum; kx, ky, kz Cartesian (1/Å), frame of blatt (columns b1, b2, b3)."
    f["E_minus_EF"] = E[keep, :, :, :]
    f["bands"] = keep
    f["kx"] = kx; f["ky"] = ky; f["kz"] = kz
end
println("wrote $outfile")
