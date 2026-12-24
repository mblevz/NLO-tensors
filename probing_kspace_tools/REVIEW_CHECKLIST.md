# Review checklist: k-space attribution of χ⁽²⁾yyy (probing_kspace_tools)

This list covers what to go over before trusting the methods and outputs. It is ordered by how much each item
could change the conclusions. **[critical]** items carry the main claim; **[check]** items are choices or
conventions to confirm; **[hygiene]** items concern reproducibility. File paths are relative to `probing_kspace_tools/`.

Main claim being tested: χ_yyy is *not* concentrated at the σ_h-protected nodal lines (H rings NL1/NL2, K ring NL3);
removing, gapping or symmetry-breaking them changes χ_yyy by about its volume share (a few %), while the bands that form
them matter through their contributions across the whole BZ.

---

## A. Things that could change the conclusion

1. **[critical] The symmetry average of the per-k contributions** (step 5; `orbit_average` in
   `notebooks/task2_step5_attribution.ipynb`).
   - Without it, the H rings had magnitude F/V ≈ 15. With it, F/V ≈ 0.84 (no excess).
   - The averaging group is TR (k → −k), σ_x (x → −x) and σ_h (k_z → −k_z), of order 8.
   - The k-sum is unchanged by *any* permutation of the mesh, so the total-χ check does not validate the choice of group.
   - Things to decide:
     - (i) Are σ_x and σ_h symmetries of the model in this Cartesian frame, and do they leave χ_yyy invariant? D3h has σ_v planes; check which of x → −x or y → −y is one in the Wannier frame.
     - (ii) Is averaging over TR legitimate? Per k, the integrand is ~98% odd under k → −k (i_C exactly odd). Those parts cancel between k and −k in any physical observable, so a per-k magnitude only makes sense after the pairing.
     - (iii) Would a reader accept "symmetry-averaged integrand" as the quantity mapped in main-figure panel b and ranked in panel e?
   - Alternative to compare: average only over TR (pairs k, −k) and see whether the conclusions hold.
   - Checked 2026-12-13 (scratch script). Band energies satisfy E(Rk) = E(k) to within the model error for x → −x
     (3.8 meV), y → −y (3.7 meV), z → −z (0.8 meV) and k → −k (exact).
     - In k-space, with TR, both in-plane mirrors map the bands onto themselves (the Laue group), so energies cannot tell which one is the crystal mirror.
     - χ_yyy ≠ 0 requires the real-space mirror x → −x (a y → −y mirror would forbid χ_yyy), so the group used is the right one.
     - Note: the in-plane mirror error (3.7 meV) is larger than the ~1 meV C3 error in the memory note.

2. **[critical] What "near the lines" means, and the mesh.**
   - The production mesh never samples the mirror planes. The nearest layer is 0.009|b1| away; the fine mesh brings it to 0.003|b1|.
   - Regions are d < 0.05|b1| for the masks and d < 0.1|b1| for the gaps. These radii are choices; check that the conclusions hold at other r (step-5 curves, shell heatmaps).
   - Compare fine and production in `results/task3_masks/robustness/summary_fine.txt` and panel b of `figS_kspace_counterfactuals`.

3. **[critical] The band-removal masks are counterfactual operations, not physical states** (`src/shg_formulas_terms.jl`, the hooks).
   - "all" drops every term containing the bands, and drops them as intermediate states p in the generalized derivative (Eq. S5).
   - **Not masked:** the ⟨n|∂a∂bH|m⟩ (W^{ab}) term of the generalized derivative. Decide whether that is right.
   - Removing whole bands at E_F deletes part of the Fermi surface. That makes it a reference scale, not a test.
   - Look at `task3_masks.ipynb` (term table) and check that the masks do what the text will say they do.

4. **[critical] Task 4a gap opening** (`gap_mod`).
   - Only the energies change; the eigenvectors, and hence the velocity matrix elements, do not. So the result is not the χ of any Hamiltonian.
   - Occupations follow the new energies (your decision).
   - The control (enforced crossings, all adjacent pairs within E_F ± 0.6 eV) alters 10–50k k-points, against 0.07–5k for the protected lines. It is not a like-for-like control. Decide whether to present it, or to restrict the control to a matched number of k-points.
   - On the production mesh, Δ = 10 meV alters 0 k-points near the H rings: the test is mesh-limited. Check the fine-mesh numbers (`summary_fine.txt`, "gap" rows).

5. **[critical] Task 4b staggered Se potential.**
   - At δ = 50 meV the H rings and NL3 open by < 1 meV (median 0.5–0.7 meV), far below η = 0.1 eV and eps = 30 meV. χ cannot see such gaps, so this test is weak by construction.
   - The uniform control changes χ by up to 29%, through filling and band shifts relative to E_F, not topology.
   - Decide whether 4b appears at all; at most it belongs in the SI with that caveat.

6. **[critical] Unreliable photon energies (1.50–1.70 eV on the dense grid; 1.503 and 1.550 eV among the experimental ones).**
   - Dense-grid result: the ABSOLUTE residual |χ_yyy + χ_yxx| is 35–100 pm/V at every ω from 1.2 to 1.7 eV (largest, ~100 pm/V, at 1.53–1.70 eV). It is an error floor. Above 1.5 eV χ itself falls to 40–200 pm/V, so the relative residual exceeds 0.2.
   - At 800 nm (1.5498 eV): |χ_yyy| = 44, |χ_yxx| = 104, symmetrized |(χ_yyy − χ_yxx)/2| = 62 pm/V, residual 100 pm/V. The model's statement there is only "χ ≲ 100 pm/V, a deep minimum, ~15–20× below the 1.3 eV peak". Moving to 1.551 eV changes nothing (the curve is flat on a 1 meV scale; 1.5498 vs 1.5500 differ by < 1 pm/V).
   - χ_yyy is near zero there and |χ_yyy + χ_yxx| > 0.2|χ_yyy|: the model's ~1 meV C3 error, amplified by small-gap two-band terms (memory note: η/eps_res diagnosis).
   - The 0.2 threshold is a choice. Figures grey these points out; the summaries exclude them.
   - 800 nm is an experimental energy, so decide what the paper compares there. Section 5 of `manuscript_figure_kspace.ipynb` prints the D3h-symmetrized (χ_yyy − χ_yxx)/2 on the dense grid.
   - Your existing manuscript figures plot |χ_yxx| as "calculated". Check that this is consistent with what this analysis uses (χ_yyy).

## B. Model and kernel (inputs everything rests on)

7. **[check] Wannier model** (Task 2a figure `PbTaSe2_Wannier_validation`).
   - The frozen window is only E_F −2.06 … +1.94 eV, and disentanglement hit the 200-iteration limit.
   - Max |ΔE| vs DFT is 28 meV in the window and 491 meV near E_F − 3 eV.
   - 2ω reaches 3.1 eV above E_F at 1.55 eV, so final states above the frozen window enter the e_2w term.
   - `trs = true` symmetrises the model; know what that does to H_R.

8. **[check] Parameters.**
   - E_F = 5.0615 eV (DFT), eps = 0.03 eV, η = 0.10 eV, eps_ω = eps_res = 1e-4, no scissor.
   - Prefactor C = e/(ε0 V_cell) = 181.60 pm/V, g_s = 1. Spin is explicit in the 28-band SOC model, so no factor 2; confirm.

9. **[check] The term-resolved kernel equals the original code** (D8: 5e-14 against the stored 30×30×12 baseline).
   - This proves equality with the *existing* implementation, not that Eqs. S2, S3 and S5 are right.
   - Term labels: e_2w/e_w1/e_w2 = 1st–3rd bracketed terms of Eq. S2; i_A–i_D = 1st–4th of Eq. S3. You checked this on 2026-12-13.
   - i_C sums to zero for yyy by symmetry.

10. **[check] Band-pair attribution convention** (kernel docstring: which resonant denominator assigns a contribution to which pair). It is a convention; the pair × shell plots depend on it.

## C. Geometry: mirror, nodal lines, distances

11. **[check] σ_h operator and sectors** (`results/task2_nodal_line/step1_mirror_check/report.txt`): U†U = 1, U² = −1, the commutator and sector leakage on the planes. The residual away from the planes is 1.2 meV, the model's own.
12. **[check] The nodal-line finder** (step 2, `summary.txt`):
    - tolerances, and exclusion of the symmetry-enforced Γ–M/A–L degeneracies;
    - the **family rules are heuristic** (`src/nodal_families.jl`: position, closedness, plane);
    - A-ring bridging: 10 bridges, 4 ends left unbridged;
    - the Bian et al. mapping: NL2 is 0.05–0.08 eV higher than Bian. Look at `nodal_line.png` and `bian_comparison.png`.
13. **[check] Distance d(k):** a KD-tree over periodic images, checked against brute force to 4e-16. Look at the distance maps and the volume fraction vs the continuum (step-3 notebook).
14. **[check] Controls:**
    - shifted H rings: at least 0.15|b1| from the real rings, k3 shift a whole number of layers, seed 11;
    - per-family nulls in step 5b: 50 copies at least 0.1|b1| away, seed 20261213. At r = 0.1 the copies' shells can touch the real lines.

## D. Attribution numbers and figures

15. **[check] F/V definitions** (step 5): signed F = Re[Σχ_k χ*]/|χ|², magnitude F = Σ|χ_k|/Σ|χ_k|, and F/V = χ share / volume share. The representative ω is 1.305 eV (950 nm).
16. **[check] Null-distribution percentiles** (step 5b printed table): the H rings sit at the 24–30th percentile; NL3 at ≤ 4th at 1.305 eV, but up to the 92nd at other ω; A_rings, M_arcs and other at ~100th.
    Note that "other" (−0.55 eV arcs) and the A rings are the ones with F/V > 1. Are they physically meaningful, or near other band features?
17. **[check] Manuscript figure** (`notebooks/manuscript_figure_kspace.ipynb`, `fig_kspace_main`): confirm each panel's data source and what it claims. Layout: row 1 = a, b; row 2 = c, d; row 3 = e, f, g.
    - (a) σ_h-resolved Wannier bands along M–K–Γ (k_z = 0) and L–H–A (k_z = π/c), true |k| path length (same as `examples/PbTaSe2/manuscript plotting/bands_path.txt`), ±0.6 eV; crossings labelled by family (item 26), bands numbered by energy order, all bands black (σ_h sectors not shown, item 27); A and M crossings grey (NL1–3 coloured); legend above: "mirror-protected crossings" (filled) / "symmetry-enforced crossings" (open).
    - (b) 3D view of the half BZ 0 ≤ k_z ≤ π/c with **NL1, NL2, NL3 only** (A rings, M arcs, other left out: they are open crossing lines, not closed nodal loops; see item 29), from `nodal_line.h5` in stored order, labelled with leader lines; k_z stretched (item 28). The 2D slices with all families are in the SI figure `figS_kspace_bz_cuts`.
    - (c, d) orbit-averaged |χ_k|·N_k at ħω = 1.30 eV on the mesh layer next to k_z = 0 (c) and k_z = π/c (d), log scale, **shared colour scale** (vmax = larger of the two 99.8% quantiles), one colour bar at d; no band-pair contours (n_pairs = 0). NLs only (`families` option), with leader labels outside the hexagon: c: NL3 (red); d: NL1, NL2 (blue, as in a). A rings, M arcs, other not drawn (item 29).
    - (e, f) |χ_yyy(ω)| from the dense-ω run (`dense_omega.h5`), ω axis 1.0–2.5 eV, y 0–5000 pm/V: full model (black), bands removed in every role (as n, m, l and as intermediate p) in the whole BZ (purple `#CC79A7`, `MASK_ALL_COLOR`) and within 0.05|b₁| of the NLs only (e: bands 16, 17 near NL1, NL2, blue; f: bands 15, 16 near NL3, red). "Intermediate only" curves removed from the figure (still in the data). The near-line masks cover the NLs only, not the A rings / M arcs / other; the whole-BZ removal in f also removes 15/16 where the A rings and M arcs are. Purple checked for colour-vision deficiency against the blue and red (dataviz validator: worst ΔE 14.7 protan vs blue, 17.1 deutan vs red; contrast ≥ 3:1). Shading: light grey = experimental ω window, dark grey = χ_yyy unreliable (item 6).
    - (g) magnitude F/V (χ share / volume share) at d < 0.05|b₁|, ħω = 1.30 eV, for "NL1, NL2" (the H_rings set) and NL3 only, each against its 50 rigidly shifted copies (grey dots, median bar). What to compare against beyond the shifted copies is still open (item 29).

## E. Robustness runs (Task 3 follow-up)

18. **[check] Sensitivity** (`summary_sens.txt`): near-line masks at η = 0.05 and E_F + 0.05 on 50×50×18 change by ≤ 1–2 points of %. RESULT: e.g. 16,17 near H 0.02–0.06 in all three runs; medians within a factor ~1.5 of each other (SI fig. b).
19. **[check] Fine mesh** (`summary_fine.txt`): same code on the production mesh reproduces masks.h5 exactly; compare fine with production.
    RESULT: production check max rel. err 0.0 (PASS). 300×300×54 (nearest layer 0.003|b1| from the mirror planes) vs 100×100×18, |Δχ_yyy|/|χ| at the 8 experimental ω: 16,17 near H 0.018–0.042 vs 0.018–0.048; 16,17 interm. near H 0.003–0.032 vs 0.003–0.040; 15,16 near NL3 0.035–0.154 vs 0.034–0.159; 15,16 interm. near NL3 0.025–0.059 vs 0.027–0.063. Agreement within ~0.01 everywhere. Fine-mesh 4a gaps: more k altered (H 100 meV: 33 812 of 661 464; NL3: 125 748 of 637 184), plotted in SI fig. c (`panel_gap_fine`): fine and production agree; at 100 meV the median |Δχ|/|χ| is ~0.5% (H) and ~1% (NL3) on the fine mesh vs ~0.3% and ~0.8% on the production mesh. At 10–30 meV the H-ring values (10⁻⁷–10⁻⁵) rest on few altered k; check the normalisation (fine Δχ ÷ production χ).
20. **[check] Dense ω** (`summary_dense.txt`): the baseline at 0.5 and 2.0 eV equals the production run, and the curve shape near 1.3–1.35 and 1.5–1.6 eV.
    RESULT: rel. err 0.0 at both checks (PASS). 54 ω. The near-mask curves track the baseline over the whole range; 15,16 near NL3 lies ABOVE the baseline at 0.3–1.3 eV (destructive NL3 contribution, as on the 12-ω grid). Unreliable band is 1.50–1.70 eV (see item 6).

## F. Reproducibility and code

21. **[hygiene] Nothing is committed.** `src/Photocurrents.jl` includes the new kernel (with a comment). All result files record `git_commit` as `f682e7f-dirty`. Commit before the paper so the attributes point to real commits.
22. **[hygiene] Kernel changed after the step-4 production run** (`pairterm`, `intermediate_mask`). These are re-validated: the hooks with trivial arguments give results identical to the stored baseline (test_counterfactuals.txt). Rerunning step 4 would confirm the files themselves.
23. **[hygiene] Regression tests (2c, `test/runtests.jl`) not written.**
24. **[hygiene] Python environments.**
    - The step notebooks were run with Anaconda Python 3.8 (matplotlib 3.3).
    - The manuscript notebook needs Python ≥ 3.9 (paper_style) and was run with the Python 3.12 that your other manuscript notebooks use.
25. **[hygiene] Notebooks are generated** by scratch scripts. The .ipynb files in `notebooks/` are now the source of truth; edit them directly.

26. **[figure] Main-figure panel a crossing labels.**
    - Each opposite-sector crossing on Γ–M–K–Γ (k_z = 0) and A–L–H–A (k_z = π/c) gets the family of the nearest nodal-line point in `nodal_line.h5` (12 D6h images, same plane, within 0.02 1/Å).
    - Crossings within 0.003 1/Å of a removed symmetry-enforced point are small open grey circles ("symmetry-enforced crossings" in the legend).
    - Check: the two A–L crossings (+0.28, −0.42 eV) are drawn as enforced, though the A rings are bridged across A–L there (≈0.009 1/Å away). Is that the reading you want?
    - Check: the H–A crossing at −0.54 eV is on a line classed "other".
    - Band pairs (n, n+1) in the labels: energy-ordered indices of the 28-band model (1-based, both sectors), counted from the bands at the crossing k. They agree with `band_lo` in `nodal_line.h5` (NL3, A, M: 15; NL1, NL2: 16; other: 13). A single σ_h-sector curve changes its energy-ordered index at every crossing, which is why the numbers sit on the crossings, not on the curves.
    - Distances use k_cart = k_frac @ B with the rows of `blatt_invA` (as read by h5py) = b1, b2, b3. (A first version used B.T; fixed 2026-12-14, labels unchanged; protected crossings are ≥ 0.30 1/Å from any enforced point.)
    - The "other" crossing (H–A, −0.54 eV, bands 13/14) is not drawn (`hide_families`); band 13 is numbered there instead.
    - Code: `classify_path_crossings` in the manuscript notebook.

27. **[figure/physics] σ_h mirror sectors are no longer shown in main-figure panel a.**
    - Every labelled crossing is a crossing between bands of opposite σ_h eigenvalue (+i and −i) on the mirror planes k_z = 0, π/c; that is what makes them protected nodal lines. Panel a now draws all bands black, so a reader cannot see this.
    - Check the sector assignment you are relying on: `results/task2_nodal_line/step1_mirror_check/report.txt`, test [F] (σ_h eigenvalues ±i, max ‖Q1†HQ2‖ ≈ 2.8–2.9 × 10⁻⁵ eV between sectors, min eigenstate purity 0.9999) and the sector-resolved bands in `sector_bands.png` there.
    - Decide whether the caption or text must state that the marked crossings are between opposite σ_h sectors, and whether the SI should keep a sector-coloured version (set `color_sectors=True` in panel a's options in `FIGURES` to get it back: +i blue solid, −i red dashed, with legend).
    - The open grey "symmetry-enforced crossings" (legend; filled markers = "mirror-protected crossings") are points where the two sectors are degenerate along whole lines (Γ–M, A–L) or at Γ; they are not counted as nodal lines: removed in step 2 (`enforced_removed` in `nodal_line.h5`), so they do not enter d(k) or the near-line masks (they are used only as control (i) in DECISION D3).
28. **[figure/caption] Main-figure panel b, 3D nodal-line BZ view (`panel_nodal_bz3d`): k_z is not to scale.**
    - The 3D view is the half Brillouin zone 0 ≤ k_z ≤ π/c, drawn with height 0.85 |ΓK|; the true height is |b₃|/2 = 0.331 1/Å = 0.275 |ΓK|, so **k_z is stretched ×3.1** (printed by the notebook). At true scale the two mirror planes overlap in any oblique view. The caption should say that k_z is exaggerated.
    - The lines span a range of energies, not E_F: NL3 +0.01…+0.06, NL1 +0.04…+0.07, NL2 +0.20…+0.23 eV (E − E_F); only these three are drawn now (item 29). The caption should give these ranges.
    - Only the two mirror planes carry nodal lines (step 2 searched k_z = 0 and π/c only). The 3D view shows nothing between them. Check this matches what the text claims about where the lines live.
    - NL1 and NL2 each surround every H corner (both rings at each corner); the labels point at different corners only to avoid overlap.
    - The 2D slices with in-place labels are now `results/manuscript_figures/figS_kspace_bz_cuts.{png,pdf}` (a: k_z = 0, b: k_z = π/c; A rings, M arcs, other in grey as in the main figure). Caption for it is yours.

29. **[physics/wording, open] A rings, M arcs and "other" are not called nodal lines in the figure.**
    - Step 2 finds them as crossings between opposite σ_h sectors (sector bands 8/8 or 7/7, like NL3), but they are open: the A rings end on symmetry-enforced lines, the M arcs and "other" at the ±0.6 eV window edge. NL1–3 are the only closed loops near E_F (and the ones in Bian et al. 2016).
    - Removed from b, c, d and g (2026-12-15); still drawn in the SI cuts (`figS_kspace_bz_cuts`). Wording in text and caption is yours.
    - A combined set `A_M_other` (A rings + M arcs + other) is in `step5b_figure_data.h5` (F/V 2.02 / 1.58 / 1.35 at r = 0.02 / 0.05 / 0.10|b₁|) but has no null copies (no rigid shift clears 0.1|b₁| from the union) and is not plotted.
    - Open: a meaningful comparison for g (options: the symmetry-enforced lines, already computed as `enforced` in step 5; an equal-volume shell at E_F, not computed).
