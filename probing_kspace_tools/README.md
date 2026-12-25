# probing_kspace_tools

Tools to find **where in k-space, and from which bands and terms**, the χ(2) of PbTaSe₂
comes from, in particular how much comes from near the mirror-protected nodal line.
Everything for this effort lives in this folder (originally the "Week 1" plan).

| where | what |
|---|---|
| `src/shg_formulas_terms.jl` | Term-resolved χ(2) kernel: per-k, per-term contributions; `band_mask`, `gap_mod` and k-weight hooks; accumulators. **Included by `src/Photocurrents.jl`**, so it is available as `pc.integrate_chi2_terms` etc. |
| `src/hk_eigen.jl`, `src/mirror.jl` | Thread-safe H(k); σ_h operator and mirror sectors. Not part of the module: scripts `include` them (they call the package as `pc`). |
| `src/nodal_line.jl` | nodal-line finder (sector-resolved zero contours on the mirror planes) |
| `src/nodal_families.jl` | line families (NL1, NL2, NL3, A_rings, M_arcs, other), orbital character, cuts with high-symmetry segments |
| `src/shg_formulas_terms.jl` (step 4 additions) | `ws.pairterm` (band pair × term), accumulators `BinnedPairTerms` (pair × term per distance shell) and `PerKPairs` (per-k pairs for selected k) |
| `src/nodal_distance.jl` | d(k): densify/bridge lines, KD-tree over periodic images, brute-force reference |
| `Project.toml` | this folder's own Julia environment: Photocurrents (`..`), HDF5, NearestNeighbors |
| `scripts/*.jl` | Julia runners (numerics), one TOML config each, run from the Photocurrents folder |
| `notebooks/*.ipynb` | Python (matplotlib) plotting, one notebook per step; reads the HDF5/text files the runners write and saves the figures next to them. Run from `notebooks/` (Python 3 kernel). |
| `configs/*.toml` | parameters |
| `results/<task>/` | outputs |

Related files outside this folder:
* `examples/PbTaSe2/shg/shg_terms_regression_test.ipynb`,
  `examples/GaAs/SHG results_MGB/shg_terms_regression_test.ipynb`: the term-resolved kernel
  reproduces the original integrand (rel. err. < 1e-10)
* `examples/PbTaSe2/manuscript plotting/PbTaSe2 DFT vs Wannier bands.ipynb`: Wannier
  validation (windows, max |ΔE|), figure `PbTaSe2_Wannier_validation.png`

## Decisions log

* **2026-12-13, production mesh: option (a).** Keep the half-shifted k_z mesh of the SHG
  baseline (100×100×18, shift (0, 0, ½)). No mesh point lies on a mirror plane; the nearest
  layer is ≈ 0.018 1/Å ≈ 0.009 |b₁| away, so F(r) and the k-masks for r ≲ 0.01 |b₁| are
  mesh-limited. **Revisit with option (c)**, a locally refined slab around the nodal line,
  if F(r) looks interesting.
* **σ_h convention.** z → −z through the Pb plane (Wannier frame: Pb at z = 0, Ta at z = −c/2).
  This equals the Ta-plane mirror up to a lattice translation, so it gives the same sectors and lines.
  Spin part −iσ_z; sector labels λ = ±i.
* **band_mask convention** (χ(2) kernel): `true` = drop.
* **Term order** (checked 2026-12-13): i_A..i_D are the 1st..4th bracketed terms of Eq. S3 of the SI in printed
  order (i_D carries the minus sign); e_2w, e_w1, e_w2 are the 1st..3rd terms of Eq. S2. The labels are ours only.
  For χ_yyy, i_C sums to exactly zero (it is odd under k → −k with time reversal).
* **2026-12-13, steps 3–5 (decisions D1–D8):**
  D1 the primary d(k) ("all") uses every σ_h-protected line; per-family distances are stored too.
  D2 the local band-pair gap is stored as a second metric.
  D3 two controls: the removed symmetry-enforced crossings, and the H rings shifted rigidly by random vectors.
  D4 F(r) is reported only for r ≥ 0.01 |b₁|; below that the mesh cannot resolve d.
  D5 extra 50×50×18 runs at η = 0.05 eV and at E_F + 0.05 eV.
  D6 per-k band-pair data are stored only within 0.1 |b₁| of a line. **Amended in step 4:** within
  0.1 |b₁| of any line there are ~120 000 mesh points, which would need ~18 GB. Instead, the band-pair × term
  sums are accumulated exactly in distance shells (`binned/<set>`); this gives the pair and term content
  of every shell, and so of F(r) at the shell edges. Per-k pair data are kept only within 0.01 |b₁| (2044 k,
  χ_yyy, ComplexF32). The radius is set by `perk_pairs_r_b1` in `configs/task2_perk.toml`.
  D7 ω = 0.5 and 2.0 eV are added to the 10 experimental energies.
  D8 the per-k production code must reproduce the stored 30×30×12 spectrum to < 1e-10 first.
* **Family names** follow Bian et al., Nat. Commun. 7, 10556 (2016) where a line has a counterpart there
  (NL1, NL2, NL3). Their reference values are in `configs/task2_nodal_line.toml` `[bian2016]`. They were
  verified against the paper by the user (2026-12-13).

## Task 2, step 1 (done 2026-12-13): H(k) builder and σ_h operator

    julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step1_mirror_check.jl
    notebooks/task2_step1_sector_bands.ipynb

Output in `results/task2_nodal_line/step1_mirror_check/`: `report.txt`, `sector_bands.png`,
`sector_bands_kz*.dat`, `path_crossings.dat`.

Finding: on Γ–M and A–L (and at Γ, M, A, L), every band is degenerate with a partner from the
other mirror sector, by symmetry. These are not the σ_h-protected nodal line, and the finder
must exclude them.

## Task 2, step 2 (done 2026-12-13): nodal-line finder

    julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step2_nodal_line.jl
    notebooks/task2_step2_nodal_line.ipynb

Output in `results/task2_nodal_line/step2_nodal_line/`: `nodal_line.h5`, `summary.txt`,
`nodal_line.png`, `bian_comparison.png`. It takes ~50 s on 6 threads (400×400 grid per plane).

* σ_h-protected crossings in E_F ± 0.6 eV:
  * k_z = π/c: two concentric closed rings around each of H and H′ (bands 16,17; +0.04…+0.07
    and +0.20…+0.23 eV), the **default selection**; a double ring around A (bands 15,16), cut
    into segments where it meets the symmetry-enforced A–L lines; short arcs near −0.55 eV
    (window-clipped).
  * k_z = 0: closed rings around K and K′ (bands 15,16; +0.01…+0.06 eV); arcs near M
    (+0.29…+0.6 eV, window-clipped).
* Checks: C3, time reversal and in-plane mirrors map the set onto itself (99 % within 1.5 h);
  all step-1 path crossings lie on the lines (≤ 0.43 h). The plan's gap criterion (< 5 meV)
  finds 90–97 % of the line points, but also flags thousands of grid points near the
  symmetry-enforced Γ–M / A–L lines and other near-degeneracies: only 30 % (k_z = 0) and 66 %
  (π/c) of its flags are near a protected crossing.
* **Comparison with Bian et al. (2016)** (check [E]). Bian's Figs 4–5 are in the (001) surface BZ, where
  bulk H and K both project onto K̄. In the bulk, NL1 and NL2 lie on k_z = π/c around H, and NL3 lies on
  k_z = 0 around K. All three have counterparts here, with crossings between a Pb px/py-dominated band
  and a Ta dxy/dx²−y²-dominated band, as in Bian:

  | Bian | E_Bian (eV) | here | E − E_F around the ring (eV) | at the H–A / K–Γ cut | at the H–L / K–M cut |
  |---|---|---|---|---|---|
  | NL1 | 0.05 | lines 30, 32 (inner H rings, bands 16,17) | +0.039…+0.074 | +0.040 | +0.073 |
  | NL2 | 0.15 | lines 29, 31 (outer H rings, bands 16,17) | +0.197…+0.230 | +0.197 | +0.230 |
  | NL3 | 0.03 | lines 3, 6 (K rings, bands 15,16) | +0.013…+0.061 | +0.013 | +0.060 |

  NL2 lies about 0.05–0.08 eV higher than in Bian. The A_rings (both bands Pb p), the M_arcs and the
  −0.55 eV arcs have no counterpart in Bian.

## Task 2, step 3 (done 2026-12-13): distance d(k) to the nodal lines

    julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step3_distance.jl
    notebooks/task2_step3_distance.ipynb

Output in `results/task2_nodal_line/step3_distance/`: `distances.h5`, `summary.txt`, `distances_map.png`,
`volume_fraction.png`, `gap_vs_distance.png`. It takes ~1.5 min on 6 threads, most of it the eigenvalues
for the local gaps.

* `distances.h5`: for the production mesh 100×100×18, shift (0, 0, ½), in the order of `pc.kmesh_frac`:
  `distance/<set>` (all, NL1, NL2, H_rings, NL3, A_rings, M_arcs, other), `control/<set>` (enforced,
  shiftedH_1…4), `local_gap/<set>`, `gap/pair_n_m`, `volume/…` (fraction of the BZ with d < r, on the mesh
  and in the continuum), `line_points/<set>` (densified line points).
* Checks: the KD-tree distance equals brute force to 4e-16 1/Å. Lines are densified to h/4. The A_rings are
  bridged across the A–L lines (10 bridges of 3–4 h). Four ends near the A–L lines, where line 21 drops to
  −0.08 eV, have no partner, which leaves gaps of ≲ 5 h there. The mesh volume fraction matches the
  continuum for r ≥ 0.01 |b₁|.
* The nearest mesh layer is 0.0184 1/Å (0.0088 |b₁|) from a mirror plane, and no mesh point has d below
  that. Within 0.01 |b₁| of any line lie 2044 mesh points (1.1 %); within 0.01 |b₁| of the H rings, 468.
* The shifted H-ring controls have a k3 shift of a whole number of mesh layers. With that, their mesh
  statistics match the real H rings (450–468 points within 0.01 |b₁|). Near them (d ≲ 0.03 |b₁|) the local
  gap stays ≳ 0.5 eV, whereas on the real lines it closes as d → 0.

## Task 2, step 4 (2026-12-13): per-k χ(2) production run

    julia -t 6 --project=probing_kspace_tools probing_kspace_tools/scripts/task2_step4_perk.jl all   # or validate | production | sensitivity
    notebooks/task2_step4_perk.ipynb

Config `configs/task2_perk.toml`. It takes the model, mesh and distance shells from `task2_nodal_line.toml`
and the χ parameters from the SHG baseline (eps 0.03, η 0.10, eps_ω = eps_res = 1e-4, no scissor).
Components: χ_yyy and χ_yxx. Photon energies: the 10 experimental ones, plus 0.5 and 2.0 eV (D7).

* **validate (D8)**: 30×30×12 against `shg_results_30x30x12.txt_2026-12-02_11-43-01.txt`.
  (i) all 200 ω (TermSum): rel. err 5e-14 (yyy), 6e-14 (yxx).
  (ii) the full instrumented path (per-k terms, 8 binned sets, per-k pairs) on every 10th ω: same agreement.
  Accumulators agree with each other to ≤ 2e-14 (ComplexF32 per-k pairs: 2e-7). Production and
  sensitivity runs refuse to start unless `validation.txt` says PASS.
* **production**: 100×100×18, all k → `perk_100x100x18.h5`. Distances are recomputed from the step-3
  line sets and checked against `distances.h5`.
* **sensitivity (D5)**: 50×50×18 at the baseline (`ref`), at η = 0.05 eV and at E_F + 0.05 eV →
  `perk_50x50x18_<run>.h5`.
* The kernel file gained an optional band-pair × term array (`pairterm_resolved`) and two accumulators;
  the existing outputs are unchanged (the 30×30×12 regression above goes through it).
* Production totals agree with the stored 100×100×18 spectrum within the interpolation error (the 12
  energies are not on the stored ω grid). Near 1.55 eV χ_yyy passes close to zero (|χ_yyy| = 43 pm/V)
  and |χ_yyy + χ_yxx| > |χ_yyy|; see the memory note on the E_F regularisation. Normalised shares at
  1.550 and 1.503 eV are therefore not reliable.
* Files: production 520 MB; each sensitivity run 124 MB.

## Task 2, step 5 (2026-12-13): F(r), F/V (χ share / volume share), controls

    notebooks/task2_step5_attribution.ipynb     (reads step 4; figures in results/task2_nodal_line/step5_attribution/)

Definitions are in the notebook: signed F (the share along the phase of χ), magnitude F (the share of Σ|χ_k|),
and F/V (χ share / volume share). The representative energy is 1.305 eV. The bands over experimental ω leave out 1.550
and 1.503 eV, where the D3h residual is > 0.2.

**Per-k contributions are symmetry-averaged** over the orbit of k under time reversal, σ_x and σ_h, which
leave χ_yyy and the nodal lines invariant and keep the k-sum unchanged. Per k-point, χ_yyy is ~98 % odd
under k → −k (i_C exactly), so raw single-k magnitudes are dominated by trivially cancelling pieces:
Σ|χ_k|/|χ| = 288 raw, 5.4 averaged. A first version of this notebook used raw magnitudes and reported a
false magnitude F/V ≈ 15 near the H rings; corrected 2026-12-13.

Findings at 1.305 eV (ranges over the 8 experimental ω in brackets), symmetry-averaged. These are numbers,
not interpretation:
* **Magnitude share / volume share** within 0.05 |b₁|: H rings 0.84 (NL1 0.70, NL2 0.93), NL3 0.52;
  A_rings 1.5, M_arcs 1.75, other (−0.55 eV arcs) 3.4; all lines together 1.29. Controls: shiftedH_1–4
  0.8–1.0, enforced ≈ 0.06 (raw) — see the notebook.
* **Signed share** within 0.05 |b₁| of the H rings: 3 % of χ (−4 … +5 %), F/V ≈ 0.8; controls give
  similar values (shiftedH: 0.3–0.7 × V, sign varying with ω).
* Band pairs inside that shell (the shell is symmetric, so these sums are not affected by the trivial
  cancellation): 15↔17, 15↔18 and 15↔16 through the three-band terms, with single pairs at up to 0.30 |χ|
  and the net at 0.08 |χ| (cancellation between pairs). Near NL3: 16↔17 through i_A and i_B.
* Controls were redrawn 2026-12-13 to lie ≥ 0.15 |b₁| from the real H rings (0.15–0.19).

## Task 2, step 5b (2026-12-13): plots for further analysis
`notebooks/task2_step5b_plots.ipynb` (post-processing of perk_100x100x18.h5) and `scripts/task2_step5_layer_bands.jl`
(band energies on 300×300 grids at the two mesh layers next to the mirror planes → step5_attribution/layer_bands.h5).
Figures: null_distribution (each family vs 50 rigid copies ≥ 0.1|b1| away, k3 shift = whole layers),
shell_FoverV_heatmaps (shell × ω), resonance_overlay (E_i − E_j = ω, 2ω for the leading pairs, f_ij ≠ 0 only),
pair_term_shells (binned/H_rings, binned/NL3). Result at 1.305 eV: H rings at the 24–30th percentile of their own
null (F/V not above the null); NL3 depleted (≤ 4th percentile, ω-dependent); A_rings, M_arcs, other at ~100th percentile.

## Tasks 3 and 4a (2026-12-13): band masks and hand-opened gaps
`scripts/task34_counterfactuals.jl` (modes test | masks | gap), `configs/task34_counterfactuals.toml`.
New kernel hook `intermediate_mask(k, n, m, p)` in src/shg_formulas_terms.jl (masks only the intermediate band p
of Eq. S5). Test (results/task3_masks/test_counterfactuals.txt): hooks with trivial arguments = baseline exactly;
no-hook run = stored 30×30×12 to 4e-14; near-line subset trick = direct run to < 1e-15.
- Task 3 (results/task3_masks/masks.h5): "all" removes the bands as n, m, l and as intermediate p.
  Whole BZ: removing {16,17} changes χ_yyy by 26–53 %, {15,16} by 78–140 % (exp. ω); near the lines only
  (d < 0.05|b1|, H rings for {16,17}, NL3 for {15,16}): 2–5 % and 3–16 %.
- Task 4a (results/task4_counterfactuals/gapmod.h5): DECISION occupations follow the changed energies.
  Within 0.1|b1|: H rings (16,17) Δ = 10/30/100 meV alter 0/72/1314 k-points, |Δχ_yyy|/|χ| ≤ 0.7 %;
  NL3 (15,16) ≤ 1.7 %; control (symmetry-enforced crossings, all adjacent pairs in E_F ± 0.6 eV) up to 21 % at
  100 meV. CAVEAT: the mesh has no point on the mirror planes (nearest 0.009|b1|), so few mesh k-points have a
  crossing-pair gap below 10–30 meV; small Δ barely changes anything for that reason.
- Individual three-band terms change by O(|χ|) while their sum changes by < 1 %: the e_* terms cancel near
  degeneracies (see the per-term rows in summary_gap.txt).

## Task 4b (2026-12-13): σ_h broken by a staggered Se potential
`scripts/task4b_se_stagger.jl`, `configs/task4b_se_stagger.toml`. DECISION (approved by the user): +δ on Wannier
17–22 (Se atom 1, z = +3.03 Å), −δ on 23–28 (Se atom 2, z = −3.03 Å); control: +δ on both. δ = 5–50 meV, 50×50×18,
baseline perk_50x50x18_ref.h5. Output: results/task4_counterfactuals/se_stagger.h5, summary_se_stagger.txt.
Result (exp. ω 1.459–1.078 eV): staggered (σ_h broken) δ = 5–50 meV changes χ_yyy by ≤ 0.6 %; uniform control
(σ_h kept) by up to 3 / 10 / 11 / 29 % — the uniform shift moves Se-derived bands relative to the fixed E_F
(cf. E_F + 0.05 sensitivity). True local-minimum gaps (scripts/task4b_local_gap.jl → local_gap.txt; [C] in
summary_se_stagger.txt is at the ORIGINAL line points and counts line displacement as a gap): staggered δ = 50 meV
opens median 0.69 meV (H rings), 0.52 meV (NL3), 5.7 meV (A_rings); uniform leaves all lines closed (≤ 0.01 meV median).
The lines at E_F have little Se weight, so even δ = 50 meV gaps them by < 1 meV: Task 4b is a weak probe of the H rings.

## Task 3 robustness (2026-12-14)
`scripts/task3_robustness.jl`, `configs/task3_robustness.toml`, output results/task3_masks/robustness/.
- sens (sens.h5): near-line masks unchanged within ~0.01 for η = 0.05 and E_F + 0.05 (50×50×18).
- fine (fine_mesh.h5): 300×300×54 near-line masks agree with 100×100×18 within ~0.01 at all experimental ω
  (production-mesh check: exact). Also Task 4a gaps on the fine mesh (H rings, NL3; 10/30/100 meV).
- dense (dense_omega.h5): 54 ω incl. exact hc/λ; baseline checks at 0.5, 2.0 eV exact. D3h residual
  |χyyy+χyxx| is 35–100 pm/V throughout 1.2–1.7 eV; relative residual > 0.2 on 1.50–1.70 eV, where χ is small.
  At 800 nm: |χyyy| 44, |χyxx| 104, symmetrized 62 pm/V, all below the residual.
Manuscript figure: notebooks/manuscript_figure_kspace.ipynb (Python 3.12, paper_style) → results/manuscript_figures/.
