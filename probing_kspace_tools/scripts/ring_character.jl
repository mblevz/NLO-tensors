# Orbital character of the resonant bands at the bright |χ_k| features of panels c, d (SI resonance map): mesh points of
# the layer next to a mirror plane, in a radius window, among the brightest |χ_k| of that layer, that lie on a resonance
# E_j − E_i = n ħω (i occupied, j empty) between the given band sets. Character of i and j averaged over all such (point, i, j).
#   julia --project=probing_kspace_tools probing_kspace_tools/scripts/ring_character.jl

using LinearAlgebra, StaticArrays, HDF5, TOML, Printf
import Photocurrents as pc
TOOLS = normpath(joinpath(@__DIR__, ".."))
include(joinpath(TOOLS, "src", "hk_eigen.jl"))
include(joinpath(TOOLS, "src", "mirror.jl"))
include(joinpath(TOOLS, "src", "nodal_families.jl"))

TOL = 0.05        # eV, |E_j − E_i − n ħω| on the resonance
QUANT = 0.75      # keep points with |χ_k| above this quantile of the layer
# (name, layer, radius window in |ΓK| from the zone centre, initial bands, final bands, n of n ħω)
SETS = [("dark ring around A", "kzpi", (0.0, 0.6), 13:14, 15:16, 1),
        ("dark ring around Γ", "kz0", (0.0, 0.6), 13:14, 15:16, 1),
        ("spots between the ring and H", "kzpi", (0.6, 0.85), 13:14, 19:28, 2)]

cfg = TOML.parsefile(joinpath(TOOLS, "configs", "task2_nodal_line.toml"))
seed = normpath(joinpath(TOOLS, "..", cfg["model"]["seedname"])); EF = cfg["model"]["Efermi"]
m = load_wannier_model(seed; trs=cfg["model"]["trs"])
tab = orbital_table([(p[1], p[2], p[3]) for p in cfg["mirror"]["projections"]]; spin_interleaved=cfg["mirror"]["spin_interleaved"])
gidx = [findfirst(==(orbital_group(t)), ORBITAL_GROUPS) for t in tab]
B = m.blatt                                            # columns = reciprocal vectors (1/Å)
RK = norm((B[:, 1] + B[:, 2]) / 3)                     # |ΓK|
radius(k) = minimum(norm(B[:, 1:2] * (k[1:2] .+ [n1, n2])) for n1 in -1:1, n2 in -1:1)   # in-plane distance to Γ, folded

out = IOBuffer()
say(a...) = (println(a...); println(out, a...))
row(name, w) = @sprintf("  %-8s", name) * join([@sprintf("%14.2f", x) for x in w])
h5open(joinpath(TOOLS, "results/task2_nodal_line/step5_attribution/step5b_figure_data.h5")) do f
    om = read(f["omega_eV"]); iw = argmin(abs.(om .- 1.3051)); w = om[iw]
    say(@sprintf("# ħω = %.3f eV; resonance tolerance %.2f eV; |χ_k| above the %.0f%% quantile of the layer", w, TOL, 100QUANT))
    for (name, layer, (r0, r1), ini, fin, nw) in SETS
        K = read(f["layer/$layer/k_frac"]); χ = abs.(read(f["layer/$layer/chik_orbit_avg"])[iw, :])   # Julia order [iω, ik]
        cut = sort(χ)[round(Int, QUANT * length(χ))]
        Wi, Wf = zeros(length(ORBITAL_GROUPS)), zeros(length(ORBITAL_GROUPS))
        npt, npair, jcount = 0, 0, Dict{Int,Int}()
        for ip in axes(K, 2)
            r = radius(K[:, ip]) / RK
            r0 <= r < r1 && χ[ip] > cut || continue
            E, V = eigen(Hermitian(Matrix(hk(m, SVector{3}(K[:, ip])))))
            E .-= EF
            res = [(i, j) for i in ini, j in fin if abs(E[j] - E[i] - nw * w) < TOL && E[i] <= 0 < E[j]]
            isempty(res) && continue
            npt += 1
            for (i, j) in res
                npair += 1; jcount[j] = get(jcount, j, 0) + 1
                for a in axes(V, 1)
                    Wi[gidx[a]] += abs2(V[a, i]); Wf[gidx[a]] += abs2(V[a, j])
                end
            end
        end
        say(@sprintf("\n== %s (layer %s, r = %.2f–%.2f |ΓK|, %s → %s at %dħω): %d points, %d resonant pairs",
                     name, layer, r0, r1, ini, fin, nw, npt, npair))
        say("  final bands: " * join(["$j ×$(jcount[j])" for j in sort(collect(keys(jcount)))], ", "))
        say("          " * join([@sprintf("%14s", g) for g in ORBITAL_GROUPS]))
        say(row("initial", Wi ./ npair)); say(row("final", Wf ./ npair))
    end
end
write(joinpath(TOOLS, "results/task2_nodal_line/step5_attribution/ring_character.txt"), String(take!(out)))
