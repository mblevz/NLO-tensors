# Velocity-gauge χ⁽²⁾ (Parker et al., PRB 99, 045121, 2019)

**Why.** The length-gauge kernel (`probing_kspace_tools/src/shg_formulas_terms.jl`, Sipe–Shkrebtii) assumes a cold insulator:
it keeps only f_nm terms and drops the Fermi-surface (∂f/∂k) terms of a metal. For a tight-binding model, Eq. (43) of
Parker, Morimoto, Orenstein & Moore is exact within the model and includes every intraband and Fermi-surface term. So
velocity − length, on a converged mesh, measures the terms the length-gauge kernel leaves out for PbTaSe₂.

## Files
- `velocity_gauge.jl`: the kernel. H(k) derivatives up to third order, Eq. (42), Eq. (43), and the σ → χ conversion.
- `check_gapped_GaAs.jl`: the gapped-model check. Output in `check_gapped_GaAs.txt`. Run from the Photocurrents folder:
  `julia -t 6 --project=probing_kspace_tools probing_kspace_tools/velocity_gauge/check_gapped_GaAs.jl` (~30 s).
- `compare_PbTaSe2.jl`: PbTaSe₂, velocity gauge vs the stored length-gauge runs. Arguments: `50` or `100` (mesh), and
  optionally `low`. Output in `results/velocity_gauge/`. Run time on 6 threads: 50×50×18 ~4 min, 100×100×18 ~17 min.

## How to proof `velocity_gauge.jl` against the paper
Paper: arXiv:1807.09285 (same equation numbers as the PRB). Each function is one equation:

| Code | Paper | What to check |
|---|---|---|
| `hamiltonian_derivatives`, `bands_and_h` | Eq. (11): h^{α…} = D^α…[H₀] | For tight binding these are ⟨a\|∂_α…H(k)\|b⟩ (the Berry-connection part of Eq. 8 is the basis rotation). Checked numerically: see below. |
| `I3` | Eq. (42) | Numerator (ω₂ − ε_cb) f_ab + (ω₁ − ε_ba) f_cb; denominator (ω₁ − ε_ba)(ω₂ − ε_cb)(ω − ε_ca); ε_ab = ε_a − ε_b. |
| `eq43_terms` | Eq. (43), one photon ordering | ½ f_a h^{μαβ}_aa; f_ab h^α_ab h^{μβ}_ba/(ω₁ − ε_ab); f_ab ½h^{αβ}_ab h^μ_ba/(ω − ε_ab); h^α_ab h^β_bc h^μ_ca I₃. |
| `eq43_bracket` | Eq. (43), last line | + [(α, ω₁) ↔ (β, ω₂)] |
| `shg_chi` | Eq. (43) prefactor −e³/(ħ²ω₁ω₂), with ω₁ = ω₂ | σ → χ = iσ/(2ωε₀); derivation in the docstring. |

The only line that is not in the paper is the skip `f[a] == f[b] == f[c] && continue` in `eq43_terms`. Both f-terms
in the numerator of I₃ vanish there, so it changes nothing.

## Conventions (fixed by the GaAs check, not by choice)
- **Broadening:** pass ω + iγ. Eq. (22) then gives 2ω + 2iγ in the two-photon poles, exactly as in the length-gauge
  kernel. With ω − iγ the gauges disagree.
- **Sign of e:** Parker's minimal coupling is H₀(k − eA), so e is the carrier charge, −|e| for electrons. With
  e³ = −|e|³ the velocity gauge equals the length-gauge kernel. With +|e|³ it equals −1 × the kernel at every ω.
- **Units:** `shg_chi` returns χ in the length-gauge kernel's units; multiply by e/(ε₀V_cell) (181.6 pm/V for PbTaSe₂)
  for pm/V.
- **Eq. (46)–(47) are not used.** The printed Eq. (46) has f_bc where Eq. (42) gives f_cb; checked numerically, and
  Eq. (46) with f_cb equals Eq. (42). The code uses the general Eq. (42)–(43) with ω₁ = ω₂.

## Gapped-model check (GaAs, 8-band Wannier model, gap 1.27 eV, E_F mid-gap, γ = 0.1 eV)
1. **Derivatives.** H, ∂H and ∂∂H equal `pc.buildHk_d2` to ≤ 5e-14. ∂∂∂H equals the central difference of ∂∂H to ~2e-7
   (the finite-difference error).
2. **χ_xyz, velocity vs length gauge**, |vel − len| / |len|:

| ħω (eV) | 12³ | 18³ | 26³ |
|---|---|---|---|
| 0.3 | 0.57 | 0.12 | 0.034 |
| 0.8 | 0.12 | 0.027 | 0.0063 |
| 1.5 | 0.049 | 0.0096 | 0.0016 |
| 2.5 | 0.26 | 0.0033 | 0.0014 |
| 3.5 | 0.092 | 0.018 | 0.0006 |
| 4.5 | 0.023 | 0.010 | 0.0033 |

The difference falls about 4–10× per mesh step. It is a k-sampling difference: the two gauges differ at each k by total
k-derivatives, which only cancel in the BZ sum. On 26³ it is smaller than the remaining mesh error of either gauge alone:
χ_yyy, zero by symmetry in Td, is still 0.004–0.4 in both. **Conclusion:** without a Fermi surface, the implementation
reproduces the length-gauge kernel.

**Velocity-gauge caveat:** below ~0.5 eV it converges more slowly (3% at 0.3 eV on 26³), because its terms
∝ 1/(ω₁ω₂) cancel only after the k-sum. Any low-ω velocity-gauge result needs its own mesh-convergence check.

## PbTaSe₂ results (E_F = 5.0615 eV, γ = 0.03 eV, meshes N×N×18 with shift (0, 0, 0.5), as in step 4)
Velocity gauge vs the stored length-gauge runs (step 4) on identical k-points. Δ = |χ_vel − χ_len| / |χ_len| for χ_yyy.
The length gauge has a second approximation the velocity gauge lacks, the η regularisation of 1/ω_nm. So Δ mixes
η and the missing Fermi-surface terms; the η-dependence separates them. Full tables: `results/velocity_gauge/compare_*.txt`.

**Measured photon energies.**

| ħω (eV) | Δ vs η = 0.10, 50 | Δ vs η = 0.10, 100 | Δ vs η = 0.05, 50 |
|---|---|---|---|
| 1.550 | 0.084 | 0.21 | 0.033 |
| 1.503 | 0.025 | 0.026 | 0.012 |
| 1.459 | 0.034 | 0.025 | 0.011 |
| 1.417 | 0.027 | 0.026 | 0.007 |
| 1.378 | 0.024 | 0.026 | 0.006 |
| 1.340 | 0.019 | 0.018 | 0.005 |
| 1.305 | 0.016 | 0.017 | 0.004 |
| 1.204 | 0.015 | 0.014 | 0.003 |
| 1.127 | 0.013 | 0.013 | 0.003 |
| 1.078 | 0.014 | 0.013 | 0.003 |

- For 1.08–1.50 eV Δ is 1.3–3.4% at η = 0.10 and does not change with the mesh. It falls to 0.3–1.2% at η = 0.05, so most of
  it is η. **The Fermi-surface terms are ≲ 1% of χ_yyy at the measured photon energies.**
- At 1.550 eV both gauges fail the D3h test (residual 2.9 velocity, 2.3 length): no conclusion there.
- The velocity gauge's D3h residual is equal to or slightly below the length gauge's at every reliable ω (no η needed).
- χ_yyy itself changes by up to ~30% between the two meshes at some ω (e.g. 1.459 eV: 483 → 642 pm/V), in both gauges
  together. Mesh convergence of χ is a separate, larger question than the gauge.
- This bounds the missing terms in the total χ. It says nothing directly about the nodal lines, whose contribution is
  mostly interband and is in both gauges. It does mean the length-gauge k-space attribution does not miss a significant
  Fermi-surface contribution.

**Low photon energies**, |χ_yyy| in pm/V:

| ħω (eV) | vel 50 | vel 100 | len η = 0.15 (50) | len η = 0.10 (50) | len η = 0.05 (50) | len η = 0.10 (100) |
|---|---|---|---|---|---|---|
| 0.10 | 58 819 | 52 163 | 22 095 | 36 763 | 54 238 | 31 219 |
| 0.15 | 35 744 | 33 738 | 12 574 | 20 871 | 30 873 | 19 268 |
| 0.20 | 16 623 | 13 207 | 5 028 | 8 944 | 13 870 | 6 593 |
| 0.25 | 3 204 | 2 356 | 1 524 | 1 573 | 2 480 | 2 253 |
| 0.30 | 2 790 | 3 240 | 2 617 | 2 806 | 2 846 | 3 058 |
| 0.40 | 2 686 | 2 158 | 1 981 | 2 264 | 2 545 | 1 813 |
| 0.50 | 2 357 | 2 243 | 2 270 | 2 287 | 2 327 | 2 170 |

- The length gauge rises toward the velocity gauge as η falls: Δ at 0.1–0.2 eV is 1.7–2.5 (η = 0.15), 0.6–0.9 (0.10) and
  0.16–0.21 (0.05). **At low ω the η regularisation, not the missing Fermi-surface terms, is the main error of the length
  gauge.** At η = 0.10 it gives about half of χ at 0.1–0.2 eV. What remains at η = 0.05 (≤ ~20%) mixes Fermi-surface terms
  and residual η; this data cannot separate them.
- The velocity gauge has no η, and its D3h residual at 0.1–0.2 eV (0.02–0.06) is below the length gauge's (0.05–0.10).
  It is the better tool at low ω.
- Neither gauge is mesh-converged at low ω: the velocity gauge changes 5–27% between 50 and 100 in-plane. Low-ω
  magnitudes are good to about ±25%, within this model and with the phenomenological γ (no screening, no real
  scattering time).

## Next steps (not done yet)
1. Low ω: a finer in-plane mesh (e.g. 150×150×18) for the velocity gauge, to converge the magnitudes; and, if wanted,
   velocity-gauge |χ_k| maps for the low-ω figure (per-k values are gauge-dependent: use them only as a guide).
2. Optional: the gap-opening counterfactual in the velocity gauge. It modifies H(k), so its effect on the total χ means
   the same in both gauges; this would confirm the nodal-line result without the length gauge.
