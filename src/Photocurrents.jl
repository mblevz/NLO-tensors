module Photocurrents

using LinearAlgebra
using SparseArrays
using StaticArrays
import Unitful
using AutoBZCore
using Tullio
using LoopVectorization

include("utils.jl")
# include("load_hamiltonian.jl")
include("load_hamiltonian_gen_deriv.jl")
include("load_hamiltonian_old.jl")
include("integration.jl")
include("injection_formulas.jl")
# include("shift_formulas.jl")
include("shift_formulas_gen_deriv.jl")
# include("shift_vector.jl")
include("shift_vector_gen_deriv.jl")
include("lazymatrices.jl")
include("shg_formulas_old.jl")
include("shg_formulas mgb scissor gen deriv.jl")
# Term-resolved χ(2) kernel (per-k, per-term contributions; band_mask / gap_mod / k-weight hooks;
# accumulators). It reproduces "shg_formulas mgb scissor gen deriv.jl" to < 1e-10. It lives in
# probing_kspace_tools/, the self-contained folder for the k-space attribution work (nodal line,
# k-masks, band-pair decomposition), and is included here so `pc.integrate_chi2_terms` etc. are
# available everywhere. See probing_kspace_tools/README.md.
include(joinpath(@__DIR__, "..", "probing_kspace_tools", "src", "shg_formulas_terms.jl"))

end # module Photocurrents
