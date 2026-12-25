# Bands with orbital weights along M–K–Γ (k_z = 0) and L–H–A (k_z = π/c), the paths of Fig. 3a, for the fat bands of Fig. 4b.
#   julia --project=probing_kspace_tools probing_kspace_tools/scripts/fat_bands.jl
# Output: results/task2_nodal_line/step5_attribution/fat_bands.h5 with, per path, x (1/Å along the path), E − E_F (eV) [band, k]
# and weights [group, band, k] in the groups of ORBITAL_GROUPS (spin and atoms of a species summed; each state sums to 1).

using LinearAlgebra, StaticArrays, HDF5, TOML
import Photocurrents as pc
TOOLS = normpath(joinpath(@__DIR__, ".."))
include(joinpath(TOOLS, "src", "hk_eigen.jl"))
include(joinpath(TOOLS, "src", "mirror.jl"))
include(joinpath(TOOLS, "src", "nodal_families.jl"))

NPTS = 300        # points per path segment
# fractional corners; K = (b1 + b2)/3 as in the figure notebook
PATHS = [("kz0", ["M", "K", "Γ"], [[0.5, 0, 0], [1/3, 1/3, 0], [0, 0, 0]]),
         ("kzpi", ["L", "H", "A"], [[0.5, 0, 0.5], [1/3, 1/3, 0.5], [0, 0, 0.5]])]

cfg = TOML.parsefile(joinpath(TOOLS, "configs", "task2_nodal_line.toml"))
seed = normpath(joinpath(TOOLS, "..", cfg["model"]["seedname"])); EF = cfg["model"]["Efermi"]
m = load_wannier_model(seed; trs=cfg["model"]["trs"])
tab = orbital_table([(p[1], p[2], p[3]) for p in cfg["mirror"]["projections"]]; spin_interleaved=cfg["mirror"]["spin_interleaved"])
gidx = [findfirst(==(orbital_group(t)), ORBITAL_GROUPS) for t in tab]

h5open(joinpath(TOOLS, "results/task2_nodal_line/step5_attribution/fat_bands.h5"), "w") do f
    attributes(f)["groups"] = collect(ORBITAL_GROUPS); attributes(f)["Efermi_eV"] = EF
    for (name, labels, corners) in PATHS
        ks = reduce(vcat, [[corners[s] .+ t .* (corners[s+1] .- corners[s]) for t in range(0, 1; length=NPTS)][s == 1 ? (1:end) : (2:end)]
                           for s in 1:length(corners)-1])
        x = cumsum([0.0; [norm(m.blatt * (ks[i] .- ks[i-1])) for i in 2:length(ks)]])
        E = zeros(m.nw, length(ks)); W = zeros(length(ORBITAL_GROUPS), m.nw, length(ks))
        for (ik, k) in enumerate(ks)
            e, V = eigen(Hermitian(Matrix(hk(m, SVector{3}(k)))))
            E[:, ik] = e .- EF
            for b in 1:m.nw, a in 1:m.nw
                W[gidx[a], b, ik] += abs2(V[a, b])
            end
        end
        f["$name/x"] = x; f["$name/E"] = E; f["$name/weights"] = W
        f["$name/ticks"] = x[1:NPTS-1:end]; attributes(f[name])["labels"] = labels
    end
end
println("wrote fat_bands.h5")
