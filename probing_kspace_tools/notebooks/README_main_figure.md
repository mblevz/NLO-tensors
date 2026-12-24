# Main-text figures (Fig. 3 `fig_kspace_main`, Fig. 4 `fig_kspace_mechanism`): what each panel computes and where to check it

Built by `manuscript_figure_kspace.ipynb`: Fig. 3 by cell 5 ("Fig. 3: the nodal lines do not drive χyyy"), Fig. 4 by cell 7
("Fig. 4: what drives χyyy"), after the settings cell (1) and the shared-data cell (3); Fig. 4 also uses the maps of the Fig. 3 cell.
Output: `results/manuscript_figures/fig_kspace_main.{png,pdf}` and `fig_kspace_mechanism.{png,pdf}`. All paths below are relative to `probing_kspace_tools/`.
The notebook only reads and plots; every number comes from a file written by a script listed here.

## Common to every χ in both figures

| Item | Value | Where to check |
|---|---|---|
| Model | 28-band Wannier H(R) of PbTaSe₂, TRS-symmetrised (`trs = true`) | `configs/task2_nodal_line.toml` `[model]`; loader `pc.get_dft_hamiltonian_function_d2` |
| E_F | 5.0615183631 eV; T = 0 step occupations | same config |
| Formula | length-gauge interband χ⁽²⁾ (Sipe–Shkrebtii): three-band Eq. S2 + two-band Eq. S3 of the SI, with generalized derivative r_{nm;b} (Eq. S5). No intraband / Fermi-surface terms. | `src/shg_formulas_terms.jl`: term definitions in the header docstring (lines 1–41), matrix elements `_chi2_matrix_elements!` (line 180), generalized derivative `_chi2_gen_deriv!` (232), term sums `_chi2_sum_terms!` (271), k-loop `integrate_chi2_terms` (558). Included in Photocurrents by `src/Photocurrents.jl` line 29. |
| Seven terms | e_2w, e_w1, e_w2 (three-band); i_A, i_B, i_C, i_D (two-band; i_C is the Δ term) | header docstring of `shg_formulas_terms.jl` |
| Broadening | ω → ω + i·0.03 eV; 1/ω_nm regularised by ω_nm/(ω_nm² + η²), η = 0.10 eV; eps_ω = eps_res = 1e-4 eV | `configs/task2_perk.toml` `[chi2]`; regularisation at `shg_formulas_terms.jl` lines 208, 245 |
| Component | χ_yyy (and χ_yxx, used only for the D3h check) | `[chi2].comps` |
| Units | χ [pm/V] = C × kernel sum, C = e/(ε₀ V_cell) = 181.603 pm/V | attribute `prefactor_pm_per_V` in every h5 file |
| Mesh | 100×100×18, k_z half-shifted (no point on a mirror plane) | `configs/task2_nodal_line.toml` `[mesh]` |

Validation of this code path: `results/task2_nodal_line/step4_perk/validation.txt` (reproduces the stored 30×30×12 baseline of `examples/PbTaSe2/shg/...` to 5e-14, and every accumulator sums back to the total to ~1e-14).
Checks of the approximations: velocity gauge (`velocity_gauge/README.md`: velocity − length = 1.3–3.4% at 1.08–1.50 eV (η = 0.10), 0.3–1.2% at η = 0.05); in-plane mesh (`results/mesh_convergence/chi_150x150x18.txt`: ≤ 5% change outside 1.5–1.7 eV, 1% at 1.30 eV).

# Fig. 3: the nodal lines do not drive χ_yyy

## (a) Bands along M–K–Γ (k_z = 0) and L–H–A (k_z = π/c)

- **Computed:** eigenvalues of H(k) along the two paths, in both σ_h mirror sectors (all bands drawn black); the crossings between opposite-sector bands along the paths.
- **Data:** `results/task2_nodal_line/step1_mirror_check/sector_bands_kz0.dat`, `sector_bands_kzpi.dat`, `path_crossings.dat`.
- **Script:** `scripts/task2_step1_mirror_check.jl` (σ_h sectors from `src/mirror.jl`; sector purity test [F] in `report.txt`).
- **Drawn:** only crossings that belong to NL1, NL2 or NL3. The notebook assigns each path crossing to the family of the nearest nodal-line point on the same plane over the 12 D6h images of k (cutoff 0.02 1/Å); symmetry-enforced crossings (within 3e-3 1/Å of `enforced_removed`) and A-ring / M-arc crossings are not drawn. Band numbers are 1-based energy order over both sectors.
- **Band pairs** (verified by diagonalising H on line points): NL1 = bands 16/17, NL2 = 16/17, NL3 = 15/16.
- **To check:** the family assignment code at the top of the `# --- a` block; `lines/band_lo` and `lines/family` in `nodal_line.h5`.

## (b) Nodal lines NL1–3 in the half BZ

- **Computed:** the nodal lines on the mirror planes k_z = 0 and π/c (crossings between opposite σ_h sectors, traced in the plane), grouped into families.
- **Data:** `results/task2_nodal_line/step2_nodal_line/nodal_line.h5` (`points/*`, `lines/*`).
- **Script:** `scripts/task2_step2_nodal_line.jl`; tracing `src/nodal_line.jl`, family assignment `assign_families` in `src/nodal_families.jl` (line 76).
- **Drawn:** NL1, NL2 (k_z = π/c, around H) and NL3 (k_z = 0, around K); k_z is stretched ×3.1 (printed by the notebook). Energies: NL3 +0.01…+0.06, NL1 +0.04…+0.07, NL2 +0.20…+0.23 eV above E_F.

## (c, d) |χ_k| N_k on the mesh layer next to each mirror plane, ħω = 1.305 eV

- **Computed:** per-k χ_yyy (sum of the 7 terms, weight 1/N_k) on the production mesh, averaged over the orbit of each k under TR (k → −k), σ_x and σ_h (group of order 8; the k-sum is unchanged), then |·| × C × N_k. A map value is therefore the χ that point would give if every k looked like it; the BZ average of the signed quantity is χ_yyy.
- **Layers:** the mesh layer nearest each plane, k3 = 1/36 (k_z = π/(18c), panel c) and k3 = 17/36 (panel d). The nodal lines sit on the planes themselves, 0.009 |b1| away.
- **Data:** `results/task2_nodal_line/step5_attribution/step5b_figure_data.h5`, `layer/{kz0,kzpi}/chik_orbit_avg` (ω index nearest 1.3051 eV).
- **Producers:** per-k terms from `scripts/task2_step4_perk.jl` (production mode; `PerKTerms` accumulator, `shg_formulas_terms.jl` line 415) → `results/task2_nodal_line/step4_perk/perk_100x100x18.h5` `perk/terms`; orbit average `orbit_average` in cell 1 of `notebooks/task2_step5b_plots.ipynb`, exported in its cell 14. (The orbit average was reproduced independently in the SI low-ω cell to max difference 0.)
- **Colour scale:** log, 2.5 decades below the 99.8% quantile of both layers. Insets: zoom on the right-hand corner (K in c, H in d), same colour scale and same dot coverage; the lines are drawn only on the full maps.
- **To check:** the orbit-average group (`orbit_average`) and the layer choice in cell 14 of the step-5b notebook.

## (e, f) |χ_yyy(ω)| with bands removed

- **Computed (dense ω grid, 54 energies 0.3–2.5 eV incl. the 10 measured ones), on the production mesh:**
  - *full model* — `baseline/terms`;
  - *removed from every term* (dashed) — mask `drop16_17_all_BZ` / `drop15_16_all_BZ`: every three-band triple (n, m, l) and two-band pair (n, m) containing band 16 or 17 (15 or 16) is dropped, and the band is also dropped as the intermediate state p of the generalized derivative (Eq. S5); at every k;
  - *removed near NL… only* (solid) — mask `drop16_17_all_nearH` / `drop15_16_all_nearNL3`: the same removal, but only at k within 0.05 |b1| of the H rings (NL1 + NL2) or NL3; elsewhere the full model.
- **Data:** `results/task3_masks/robustness/dense_omega.h5` (`<mask>/terms`, `<mask>/subset_ik`).
- **Script:** `scripts/task3_robustness.jl`, mode `dense` (function `dense`, line 207); mask definitions in `configs/task34_counterfactuals.toml` `[[masks]]` and `maskkw` in `src/counterfactuals.jl` (lines 14–19; kind "all" = `band_mask` on n, m, l + `mask_intermediate = true`); kernel hooks `band_mask` / `mask_intermediate` in `chi2_kpoint_terms!` (`shg_formulas_terms.jl` line 159, docstring lines 130–146).
- **Near-line subset:** distance d(k) to each family from `results/task2_nodal_line/step3_distance/distances.h5` (`scripts/task2_step3_distance.jl`, `nodal_distance` in `src/nodal_distance.jl` line 103). A near-line mask is computed as baseline − χ(subset, full) + χ(subset, masked).
- **Check in the log:** `summary_dense.txt` (dense baseline equals the step-4 production totals at 0.5 and 2.0 eV, rel. err 0).
- **Light grey band:** the measured photon energies (800–1150 nm).
- **Reading:** dashed far below black = the bands at E_F carry most of χ (through transitions to all other bands); solid on black = the region near the lines does not.

# Fig. 4: what drives χ_yyy

## (a) χ_yyy at the measured energies split by resonant transition (band blocks)

- **Computed:** at the 10 measured ω, the k-integrated χ_yyy split by band pair (i, j), summed over all 7 terms and all distance bins (whole BZ), from the `BinnedPairTerms` accumulator (`shg_formulas_terms.jl` line 462).
- **Band-pair attribution** (docstring of `chi2_kpoint_terms!`, lines 147–157): a two-band term of pair (n, m) → pair (m, n); a three-band term goes to the pair of its resonant denominator: e_2w (n, m, l) → (m, n) [ω_mn − 2ω], e_w1 → (l, n) [ω_ln − ω], e_w2 → (m, l) [ω_ml − ω]. The third band of a three-band term enters only as a virtual state. (i, j) and (j, i) are combined.
- **Blocks** (`BLOCKS` in the `# --- a` block of the Fig. 4 cell; a transition goes to the first block that contains it). Bands come in spin-orbit doublets (13/14, 15/16, 17/18: median splitting 52, 84, 31 meV on the mirror-plane layers, `layer_bands.h5`), so the blocks follow the doublets:
  16↔17 (blue, NL1/NL2 bands), 15↔16 (red, NL3 bands), (13,14) → (15,16) (orange, 4 transitions), (13,14) → (17,18) (green, 4), (13,14) → 19 and up (purple, 20), all other transitions (grey, 348).
- **Plotted value:** each block's z as its component along χ_yyy, Re(z χ*)/|χ| × C (pm/V), so a stack adds up to |χ_yyy| (dots). The line is |χ_yyy(ω)| from `dense_omega.h5` `baseline`.
- **Data:** `results/task2_nodal_line/step4_perk/perk_100x100x18.h5` `binned/all` (axes h5py [bin, ic, term, iω, j, i]; Julia [i, j, iω, term, ic, bin]).
- **Script:** `scripts/task2_step4_perk.jl`, production mode (`run_mesh`, lines ~95–115). `validation.txt` / `summary_production.txt` show Σ over bins and pairs = total to ~1e-14.
- **Result** (pm/V along χ_yyy):

  | Transitions | 1.08 | 1.13 | 1.20 | 1.30 | 1.34 | 1.38 | 1.42 | 1.46 | 1.50 | 1.55 eV |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 16↔17 | +1059 | +69 | −27 | +119 | −206 | +185 | +251 | +60 | −48 | +77 |
  | 15↔16 | −34 | −27 | −10 | +21 | +23 | +23 | +22 | +10 | −6 | −18 |
  | (13,14) → (15,16) | +1384 | +1061 | +3094 | +3701 | +2968 | +2461 | +1917 | +1592 | +847 | +400 |
  | (13,14) → (17,18) | +467 | +2424 | −670 | −228 | +5 | −7 | +669 | +1086 | +751 | +304 |
  | (13,14) → 19 and up | −106 | −159 | −248 | −1569 | −1735 | −1766 | −1959 | −2405 | −1560 | −430 |
  | \|χ_yyy\| | 2122 | 2202 | 2079 | 2053 | 1349 | 982 | 851 | 627 | 325 | 43 |

  (13,14) → (15,16) drives χ from 1.20 eV up (1.5–2.5× |χ|) and falls steadily toward 800 nm; (13,14) → 19 and up opposes it from 1.30 eV up; (13,14) → (17,18) changes sign and is large at 1.13 and 1.46 eV.
- **Caveat at 1.08 eV:** the 16↔17 transition gives +1059 pm/V (half of χ). It sits 0.1–0.2 |b1| from the H rings (+4 within 0.05 |b1|, +169 within 0.1, +1048 within 0.2; `binned/H_rings`), where bands 16, 17 have split enough to resonate. Other transitions in the same region cancel it: all transitions within 0.2 |b1| of the H rings give +122 pm/V (6%). Don't state that "16↔17 is small at every ω".
- **Not the same as Fig. 3e, f:** (a) colours by the transition; Fig. 3e, f remove every term in which the bands appear. The pairs containing band 15 or 16 carry 1.80 of χ at 1.30 eV; the 15↔16 transition alone 0.01.
- **Lower plot of a (layer split):** the same χ_yyy at the same ω split by the layer character of the transition into "within a layer" (TaSe₂→TaSe₂ + Pb→Pb, brown) and "between TaSe₂ and Pb" (TaSe₂→Pb + Pb→TaSe₂, teal); both plots add up to the same dots. Definition, data and the four-class table: section "SI: χ_yyy split by the layer character" below. Code: the `layer_decomposition.h5` block and axes `aL` in `# --- a` of the Fig. 4 cell (`LAYER2`). The brown/teal (`TA_PB`) are also the ends of the colour scale of b; note b compares Ta d with Pb p (Se left out) while the layer split counts Se with TaSe₂.
- **SI version:** "SI: Fig. 4a split by term class" cell → `figS_kspace_pairterm_omega` (same blocks, hatched = three-band; whole BZ and only k within 0.05 |b1| of a line).

## (b) Bands along M–K–Γ and L–H–A coloured by orbital character, with the resonant transitions

- **Computed:** eigenvalues and eigenvectors of H(k) (`hk` in `src/hk_eigen.jl`, the same H(k) as the χ kernel) at 300 points per segment on the paths of Fig. 3a (k_z = 0 and π/c on the planes themselves); orbital weights of each state summed over the groups of `ORBITAL_GROUPS` exactly as in step 3 of "How the orbital character was found" below.
- **Data:** `results/task2_nodal_line/step5_attribution/fat_bands.h5` (per path `x` [1/Å], `E` − E_F, `weights`; attribute `groups`).
- **Script:** `scripts/fat_bands.jl`.
- **Colour** (scale `CMAP_B`, ends `TA_PB` shared with the lower plot of a): bands 13–20 only (others thin grey), (Pb p − Ta d)/(Pb p + Ta d) with Pb p = Pb px/py + Pb pz and Ta d = all three Ta d groups; Se is left out of the colour.
- **Arrows:** one resonant transition of each block of (a) at the feature it makes in (c, d), at ħω = 1.305 eV: on each path the notebook finds the k where E_j − E_i crosses n ħω with i occupied and j empty, i ∈ (13,14), j ∈ (15,16) (orange, ħω) or (19,20) (purple, 2ħω), inside the radius window of the feature (ring: < 0.6 |ΓK| from Γ/A; spots: 0.6–0.85 |ΓK|), and draws the middle one. Found crossings: k_z = 0 ring near x ≈ 1.21–1.27 (E_i ≈ −0.5…−0.2, E_j ≈ 0.8–1.1 eV); k_z = π/c ring near x ≈ 1.34–1.37 (−0.7 → 0.6 eV); 2ħω near H at x ≈ 1.05–1.09 (−0.5 → 2.1 eV).
- **What it is and is not:** a path picture of the resonances that the maps show in the full plane; the arrows mark where they cross the path, not their weight in χ.

## (c, d) |χ_k| maps of Fig. 3c, d with the resonance surfaces of the two large blocks

- **Maps:** identical to Fig. 3c, d (same data, layers, ω and colour scale; dots enlarged so the tone matches the larger axes).
- **Contours:** E_j − E_i = ħω (solid) and 2ħω (dashed) for every (i, j) of (13,14) → (15,16) (orange) and (13,14) → 19 and up (purple), drawn only where one of i, j is occupied and the other empty, from the eigenvalues of `results/task2_nodal_line/step5_attribution/layer_bands.h5` (300×300 grid on the same two layers). Nodal lines as in Fig. 3.
- **What the maps show:** at 1.30 eV the dark ring around A on the k_z = π/c layer lies on the E_j − E_i = ħω surface of (13,14) → (15,16); the dark spots between that ring and H lie on 2ħω surfaces of (13,14) → 19 and up. The nodal lines are not on either.
- **Band character of the bright features** (`scripts/ring_character.jl` → `results/task2_nodal_line/step5_attribution/ring_character.txt`): mesh points of a layer in a radius window, with |χ_k| above the layer's 75% quantile, that lie on a resonance E_j − E_i = n ħω at 1.305 eV (|·| < 0.05 eV, i occupied, j empty); character of the initial and final band averaged over all resonant (point, i, j). Weights summed over spin and over the atoms of a species:

  | Feature | Resonance | Initial | Final |
  |---|---|---|---|
  | dark ring around A (k_z = π/c layer, r < 0.6 \|ΓK\|), 456 points | (13,14) → (15,16) at ħω | Ta dz² 0.54, Pb pz 0.32 | Ta dxy/dx²−y² 0.39, Pb pz 0.33, Se p 0.20 |
  | dark ring around Γ (k_z = 0 layer, r < 0.6 \|ΓK\|), 440 points | (13,14) → (15,16) at ħω | Ta dxy/dx²−y² 0.41, Ta dz² 0.37 | Pb px/py 0.66, Pb pz 0.10 |
  | spots between the ring and H (k_z = π/c layer, 0.6–0.85 \|ΓK\|), 266 points | (13,14) → (19,20) at 2ħω | Pb px/py 0.60 | Pb px/py 0.69 |

  Unchanged (≤ 0.03) with tolerance 0.03 eV and the 50% quantile. The driving block (orange) connects Ta-d states with states of large Pb-p weight (between the TaSe₂ and Pb layers); the opposing block (purple) at the spots near H is Pb p → Pb p (within the Pb layer). Band indices are not orbital labels: bands 13/14 are Ta d on the rings but Pb p at the spots.
- **How the orbital character was found** (`scripts/ring_character.jl`; output `results/task2_nodal_line/step5_attribution/ring_character.txt`; shown as the boxes in c, d):
  1. *Which points.* Start from the mesh layers of Fig. 3c, d (k3 = 1/36 and 17/36; 10 000 points each) and their orbit-averaged |χ_k| at 1.305 eV (`step5b_figure_data.h5`). Keep a point if (i) |χ_k| is above the 75% quantile of its layer (it is part of a bright feature), (ii) its in-plane distance to the zone centre, folded into the first BZ, is in the window of the feature (ring: < 0.6 |ΓK|; spots near H: 0.6–0.85 |ΓK|), and (iii) it lies on a resonance of the block that the map shows there: some pair (i, j) with i in the initial and j in the final band set, E_i ≤ E_F < E_j and |E_j − E_i − n ħω| < 0.05 eV (ring: (13,14) → (15,16), n = 1; spots: (13,14) → 19–28, n = 2).
  2. *Which states.* At each kept point, diagonalise H(k) (`hk` in `src/hk_eigen.jl`, the same H(k) as the χ kernel) and take the eigenvectors of every resonant pair (i, j) found in step 1.
  3. *Orbital weights.* Sum |⟨w_a|ψ⟩|² over the Wannier functions w_a of each orbital group (Pb px/py, Pb pz, Ta dxy/dx²−y², Ta dz², Ta dxz/dyz, Se px/py, Se pz; both spins and all atoms of a species; groups from `orbital_group` in `src/nodal_families.jl`, Wannier-function order from `orbital_table` in `src/mirror.jl` with the projections of `configs/task2_nodal_line.toml`). Each state's weights sum to 1.
  4. *Average.* Average the weights of the initial band i and of the final band j over all resonant (point, i, j); the script also counts which final bands resonate (ring: 15 and 16; spots: 19 and 20).
  5. *Robustness.* Rerun with tolerance 0.03 eV and the 50% quantile: all weights change by ≤ 0.03.
  - *What it is and is not:* the character of the bands at the resonant k-points. It does not split χ by orbital (that would need the matrix elements in the orbital basis); "dominated by Ta d → Pb p" rests on the block sums of (a) together with where those resonances sit.

# SI: χ_yyy split by the layer character of the transition (`figS_kspace_layer_split`, `tableS_layer_split.tex`)

- **Computed:** on the production mesh at the 10 measured ω (+ 0.5, 2.0 eV), each band-pair contribution z_ij(k), with the attribution of Fig. 4a (docstring of `chi2_kpoint_terms!`), shared among four classes A → B, A the layer of the lower band and B of the upper band at that k, with weight w_lower^A · w_upper^B. w^Pb = |eigenvector|² summed over the 6 Pb Wannier functions (p orbitals × spin), w^TaSe₂ = 1 − w^Pb (Ta and Se). Both weights of a band sum to 1, so the four classes add up to χ exactly (checked: 7e-13; |χ_yyy| equals the production value at every ω).
- **Script:** `scripts/layer_decomposition.jl` (accumulator `LayerPairSum` defined in the script; it re-diagonalises H(k) with the kernel's own call, so the eigenvectors are the kernel's). Layer of each Wannier function from `orbital_table` / `orbital_group` (as in `ring_character.jl`). Run: `julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/layer_decomposition.jl` (22 min).
- **Data:** `results/task2_nodal_line/step5_attribution/layer_decomposition.h5`: `layer_pair` (Julia [i, j, iω, ic, A, B], h5py [B, A, ic, iω, j, i]; A, B: 1 = TaSe₂, 2 = Pb), `terms` (the plain k-sum, for the check); summary `layer_decomposition.txt`.
- **Plotted** (SI cell "χyyy split by the layer character"): components along χ_yyy as in Fig. 4a, for all transitions (a), the driving block (13,14) → (15,16) (b) and the opposing block (13,14) → 19 and up (c). Browns intralayer, teals interlayer.
- **Result** (pm/V along χ_yyy; interlayer = TaSe₂→Pb + Pb→TaSe₂):

  | ħω (eV) | \|χ_yyy\| | TaSe₂→TaSe₂ | Pb→Pb | TaSe₂→Pb | Pb→TaSe₂ | interlayer / \|χ\| |
  |---|---|---|---|---|---|---|
  | 1.078 | 2122 | +753 | −274 | +1888 | −246 | 0.77 |
  | 1.127 | 2202 | +673 | +505 | +1103 | −78 | 0.47 |
  | 1.204 | 2079 | +968 | −77 | +1118 | +71 | 0.57 |
  | 1.305 | 2053 | +401 | −1 | +1482 | +171 | 0.81 |
  | 1.340 | 1349 | +69 | +65 | +995 | +221 | 0.90 |
  | 1.378 | 982 | −276 | −51 | +1086 | +222 | 1.33 |
  | 1.417 | 851 | −357 | +16 | +1056 | +136 | 1.40 |
  | 1.459 | 627 | −467 | −40 | +1205 | −72 | 1.81 |
  | 1.503 | 325 | −33 | −113 | +629 | −158 | 1.45 |
  | 1.550 | 43 | +172 | −33 | +117 | −213 | (χ ≈ 0) |
  | 0.5 (not measured) | 2170 | +2501 | −782 | −363 | +813 | 0.21 |

  Blocks at 1.305 eV: (13,14) → (15,16) = +1732 (TaSe₂→TaSe₂), +1580 (TaSe₂→Pb), +232, +157; (13,14) → 19 and up = −1277 (TaSe₂→TaSe₂), −238 (TaSe₂→Pb), −47, −7.
- **Reading:** from 1.30 to 1.50 eV, and at 1.08 eV, χ_yyy is mainly TaSe₂ → Pb (interlayer share 0.8–1.8; > 1 where the intralayer classes oppose χ). At 1.13–1.20 eV it is about half. The driving block alone is about half intralayer; its TaSe₂→TaSe₂ part is cancelled by the opposing block, which is mainly TaSe₂→TaSe₂, so the interlayer part is what survives in the sum. At 0.5 eV χ is mainly intralayer TaSe₂.
- **What it is and is not:** it splits χ by the layer character of the two resonant bands, not the matrix elements by intra- and interlayer hopping. The virtual band of the three-band terms is not classified. The weights depend on the Wannier projections (Pb p and Se p hybridise), so state the shares as model-based.

# Checks and limits

## Mesh convergence

|χ_yyy| (pm/V) on the production mesh and on a 150×150×18 mesh (same 18 k_z layers, same parameters and ω grid).
Run: `julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/mesh_convergence.jl 150` (405 000 k, 25 min)
→ `results/mesh_convergence/chi_150x150x18.{h5,txt}`; 100×100×18 values from `dense_omega.h5` `baseline`.
SI table: last cell of `manuscript_figure_kspace.ipynb` → `results/manuscript_figures/tableS_mesh_convergence.tex`.

| ħω (eV) | λ (nm) | 100×100×18 | 150×150×18 | change |
|---|---|---|---|---|
| 1.5498 | 800 | 44 | 59 | +34.5% |
| 1.5028 | 825 | 325 | 322 | −1.0% |
| 1.4586 | 850 | 631 | 607 | −3.8% |
| 1.4170 | 875 | 851 | 873 | +2.6% |
| 1.3776 | 900 | 985 | 978 | −0.8% |
| 1.3404 | 925 | 1346 | 1377 | +2.3% |
| 1.3051 | 950 | 2050 | 2028 | −1.1% |
| 1.2037 | 1030 | 2081 | 2110 | +1.4% |
| 1.1271 | 1100 | 2203 | 2249 | +2.1% |
| 1.0781 | 1150 | 2122 | 2154 | +1.5% |
| 0.3000 | | 3058 | 2960 | −3.2% |
| 0.5000 | | 2170 | 2058 | −5.2% |
| 0.8000 | | 1682 | 1599 | −4.9% |
| 1.0000 | | 2116 | 2106 | −0.5% |
| 1.2750 (peak) | | 2690 | 2686 | −0.2% |
| 1.5250 | | 206 | 185 | −10.3% |
| 1.6000 | | 67 | 77 | +14.7% |
| 2.0000 | | 464 | 458 | −1.4% |
| 2.3000 | | 851 | 843 | −0.9% |
| 2.5000 | | 617 | 618 | +0.2% |

All measured energies except 800 nm change by < 4%. The large relative changes at 1.5–1.7 eV are small absolute ones (≲ 20 pm/V) where χ_yyy is near its minimum.
Only the in-plane mesh is tested here; the near-line masks were also checked on a 300×300×54 mesh around the lines (`results/task3_masks/robustness/fine_mesh.h5`, `scripts/task3_robustness.jl` mode `fine`).

## Known limits to state in the text

- Length gauge, interband terms only; T = 0; η-regularised 1/ω_nm. Supported at 1.08–1.50 eV by the velocity gauge (≤ 3.4%), not at low ω (≲ 0.3 eV), where η dominates.
- Position operator = Wannier centres only (no r̂ hoppings).
- 1.55 eV (800 nm): χ_yyy is at a minimum (≲ 60 pm/V); its value is not converged (44 → 59 pm/V from 100² to 150² in-plane mesh; D3h residual > 1 in both gauges).
- "Interlayer" (SI layer split): χ shared by the layer character of the resonant bands, Wannier-basis dependent; mainly TaSe₂ → Pb at 1.08 and 1.30–1.50 eV, about half at 1.13–1.20 eV.
