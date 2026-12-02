# Loss-function experiments

Each experiment keeps the model, the drivers and the backtest fixed and changes only **what the fit minimises**.
A variant is kept only if it beats the current OLS fit out of sample.

## Experiment 1: multi-horizon loss and ridge (`loss_experiment.py`)

| Variant | Loss | Why it might help |
|---|---|---|
| A. OLS (current) | Σ (y_t − ŷ_t\|t−1)² | — |
| B. Multi-horizon | Σ_t Σ_{h=1..H} (y_{t+h} − ŷ_{t+h\|t})², ŷ iterated as in forecasting | training loss matches use (8 quarters iterated, not 1 step) |
| C. Ridge | OLS + λ Σ (b_j·sd_j)², drivers only | short samples, several drivers: lower variance |
| D. B + C | both | |

λ is chosen at every origin on the last 12 quarters of the training window only (no look-ahead).

```
python experiments/loss_experiment.py                       # example data, literature core drivers, H = 8
python experiments/loss_experiment.py --config config/your_config.yaml --drivers "CODE|dlog|L1" "CODE2|diff|L2"
```

Writes `outputs/loss_experiment/`: `summary.csv`, `errors_by_origin.csv`, `lambda_and_rho_by_origin.csv`,
`coefficients_all_history.csv`.

### Result on the example (simulated) data, 31 origins 2012Q4–2023Q4, COVID paths not scored

| Variant | avg 1–4q | avg 1–8q | at 8q | vs A | bias at 8q |
|---|---|---|---|---|---|
| A. OLS | 0.54 | 0.80 | 1.24 | — | −1.24 |
| B. Multi-horizon | 0.55 | 0.86 | 1.42 | +7.5% | −1.42 |
| C. Ridge | 0.57 | 0.85 | 1.32 | +5.7% | −1.22 |
| D. B + C | 0.57 | 0.90 | 1.50 | +12% | −1.50 |

(average absolute balance error, %; lower is better)

**No variant beats OLS here. The main finding is the bias:** at 8 quarters OLS under-predicts at **all 31 origins**,
and the average absolute error (1.24%) equals the bias (−1.24%). The error is a missing level of growth, not noise,
and no loss on these drivers can remove it:

- Ridge shrinks the drivers but keeps the bias (it cannot add growth the drivers don't explain).
- The multi-horizon loss raises ρ (0.21 → 0.33) and lowers the constant; the long-run growth c/(1−ρ) + drivers
  barely moves, so the bias gets slightly worse, not better.

Next questions this points to: is post-2012 growth above the full-sample mean (a break in the constant), or is a
driver missing? Candidate checks: a rolling or recent-window constant, a break dummy, an intercept-correction
(add the last k quarters' mean residual), or an asymmetric/bias-aware loss.

Caveat: the example data are simulated (`tools/simulate_data.py`). The result says nothing yet about real data; run
the same script on the real target before drawing conclusions.

### Technical notes

- The multi-horizon loss is nonlinear in ρ (ρ^h), so it is minimised with L-BFGS from the OLS start, with ρ bounded
  in (−0.99, 0.99). The loss is computed in percentage points (×10⁴ on squared decimals): in decimals it is ~1e-5,
  below the optimiser's stopping tolerance, and the optimiser stops at the starting point without moving.
- Dummy quarters are left out of every loss (as targets, origins and inside training paths) rather than dummied.
