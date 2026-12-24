# probing_kspace_tools: Task 2 step 5b — band energies on fine in-plane grids at the two production mesh layers
# closest to the mirror planes (k3 = 0.5/nkz and k3 = 0.5 − 0.5/nkz), for the resonance-surface overlays
# (|E_i − E_j| = ω, 2ω) in notebooks/task2_step5b_plots.ipynb.
#
#   (from the Photocurrents folder)
#   julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step5_layer_bands.jl [n] [config.toml]
#   n: grid points per in-plane direction (default 300); config: configs/task2_nodal_line.toml
# Output: probing_kspace_tools/<output.dir>/step5_attribution/layer_bands.h5
#   E [band, i1, i2, layer] (eV, sorted, Julia order), k1, k2 (fractional, i/n), k3 (the layers).

using LinearAlgebra
BLAS.set_num_threads(1)
using StaticArrays
using Dates
using TOML
using HDF5
import Photocurrents as pc

const TOOLS = normpath(joinpath(@__DIR__, ".."))
const PCROOT = normpath(joinpath(TOOLS, ".."))
include(joinpath(TOOLS, "src", "hk_eigen.jl"))

n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 300
cfgfile = length(ARGS) >= 2 ? ARGS[2] : joinpath(TOOLS, "configs", "task2_nodal_line.toml")
cfg = TOML.parsefile(cfgfile)
seed = normpath(joinpath(PCROOT, cfg["model"]["seedname"]))
m = load_wannier_model(seed; trs=cfg["model"]["trs"])
nkz = cfg["mesh"]["nkz"]; s3 = cfg["mesh"]["shift"][3]
k3s = [s3 / nkz, 0.5 - s3 / nkz]                 # layers next to k3 = 0 and k3 = 1/2
g = (0:n-1) ./ n
E = zeros(m.nw, n, n, 2)
t = @elapsed Threads.@threads for i1 in 1:n
    for i2 in 1:n, (il, k3) in enumerate(k3s)
        E[:, i1, i2, il] = eigvals(hk(m, SVector(g[i1], g[i2], k3)))
    end
end
gitcommit = try strip(read(`git -C $PCROOT rev-parse --short HEAD`, String)) catch; "unknown" end
out = joinpath(TOOLS, cfg["output"]["dir"], "step5_attribution", "layer_bands.h5")
mkpath(dirname(out))
h5open(out, "w") do f
    a = attributes(f)
    a["description"] = "band energies on n×n in-plane grids at the production k3 layers nearest the mirror planes"
    a["model"] = seed; a["Efermi_eV"] = cfg["model"]["Efermi"]; a["git_commit"] = gitcommit; a["date"] = string(now())
    a["config_toml"] = read(cfgfile, String); a["blatt_invA"] = m.blatt
    a["axes"] = "E[band, i1, i2, layer] in Julia order (h5py: [layer, i2, i1, band]); k = (k1[i1], k2[i2], k3[layer]) fractional"
    f["E"] = E; f["k1"] = collect(g); f["k2"] = collect(g); f["k3"] = k3s
end
println("layer bands: $n×$n×2, $(round(t; digits=1)) s → $out")
