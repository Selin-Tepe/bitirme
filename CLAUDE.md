# CLAUDE.md — PINN geoid, Colorado (GEO4902E Bitirme 2)

Goal: PINN-based (quasi)geoid vs DDN (same net, Laplace weight 0), classical models (ITU LSMSA/LSMHA, CGS, NGS) and REFB-only, all scored on GSVS17 with one shared evaluation code. Deadline 31 Dec 2026.

## Hard rules
- No overfitting. GSVS17 (222 stations) is never used for training, tuning, or early stopping. It is read before training (fail early) and scored once after.
- Validation is a spatial block hold-out (0.5° blocks, 20%, whole blocks). Early stopping on validation misfit, best weights restored, train/val gap reported in every run.
- PINN and DDN share the same per-seed terrestrial subsets. Report PINN vs DDN honestly; do not assume PINN wins.
- Outlier flags come from gravity data only (local median), never from GSVS17.
- No curriculum learning, not even as future work.
- Tide-system conversion stays unimplemented (raises) unless a verified formula exists; state it as a limitation.
- Keep the acceptance gate: classical grids must reproduce published GSVS17 STDs.

## Method
Remove–compute–restore: subtract REFB (nmax 2190) and RTM, learn residual T with an MLP (tanh, ECEF input, fixed normalisation first layer), restore ζ = (T_res + T_REFB)/γ + ζ_RTM. Laplace only in mass-free space above the terrain ceiling. RTM is on by default in prepare.py (`--no-rtm` to disable; needs numba).

## Running
- Device: CPU (or cuda if present). MPS only with `--device mps`; it crashes uncatchably on the Mac.
- Order: `python scripts/prepare.py` → `python scripts/run_matrix.py --family arch` → `--family sparse`. Results append to `outputs/results.parquet`. Steps are in `docs/mac_calistirma.md`.
- Tests: `pytest -q` (50 should pass).

## Collaboration
Another thread owns RTM files (`rtm.py`); this thread owns prepare/train/run_matrix/splits. Avoid cross edits. Replies to Selin are in Turkish. Commit messages end with the Co-Authored-By and Claude-Session lines.

## Experiment standards (from ml-experiment-standards / geo-deep-learning audit)
- Every run records config, seed, git commit, train/val gap and min train–val distance (km). Block size (0.5° ≈ 45 km) must exceed the residual autocorrelation range; check it with a variogram of the residuals before the final matrix.
- Headline metric is GSVS17 STD with spread across seeds (mean ± std over seeds 0–2). If a PINN–DDN gap is below the across-seed std, write "no clear difference".
- Baselines always reported: REFB-only, classical models, DDN. A neural model that does not beat REFB-only is a data/physics problem, not a reason to tune on GSVS17.
- Never fit normalisation or scales on validation/GSVS17 data; α_g is the training residual std only.
- Report error maps (GSVS17 residual vs location) and the train/val curve per run.
