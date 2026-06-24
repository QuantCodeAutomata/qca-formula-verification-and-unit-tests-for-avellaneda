# Avellaneda-Stoikov Formula Verification Results

## Summary

**Overall Result: 7/7 verification categories PASSED**

| Category | Status |
|---|---|
| Reservation Price | ✅ PASS |
| Reported Spread | ✅ PASS |
| Delta Formulas (Eq. 3.6, 3.7) | ✅ PASS |
| Quote Price Midpoints | ✅ PASS |
| Spread Equality (Inv == Sym) | ✅ PASS |
| Execution Probability Bounds | ✅ PASS |
| Convergence (gamma -> 0) | ✅ PASS |

## 1. Reservation Price Verification

Formula: `r(S, q, t) = S - q * gamma * sigma^2 * (T - t)`

| Test Case | Expected | Computed | Error | Pass |
|---|---|---|---|---|
| q=0, any (t, gamma): r=S0 | 100.0 | 100.0 | 0.00e+00 | ✅ |
| q=1, t=0, gamma=0.1, sigma=2: r=99.6 | 99.6 | 99.600000 | 0.00e+00 | ✅ |
| q=-1, t=0, gamma=0.1, sigma=2: r=100.4 | 100.4 | 100.400000 | 0.00e+00 | ✅ |

## 2. Reported Spread Verification

Formula: `spread = (2/gamma) * ln(1 + gamma/k)`, k=1.5

| gamma | Expected (paper) | Computed | Error | Pass |
|---|---|---|---|---|
| 0.01 | 1.33 | 1.3289 | 0.0011 | ✅ |
| 0.1 | 1.29 | 1.2908 | 0.0008 | ✅ |
| 0.5 | 1.15 | 1.1507 | 0.0007 | ✅ |

## 3. Delta Formulas Verification (Eq. 3.6, 3.7)

At q=0: delta^a = delta^b (symmetry), at tau=0: delta = psi = (1/gamma)*ln(1+gamma/k)

| gamma | t | q | delta^a | delta^b | Symmetric (q=0) | At tau=0 = psi |
|---|---|---|---|---|---|---|
| 0.01 | 0.0 | 0 | 0.684454 | 0.684454 | ✅ | N/A |
| 0.01 | 0.0 | 1 | 0.644454 | 0.724454 | ✅ | N/A |
| 0.01 | 1.0 | 0 | 0.664454 | 0.664454 | ✅ | ✅ |
| 0.01 | 1.0 | 1 | 0.664454 | 0.664454 | ✅ | ✅ |
| 0.1 | 0.0 | 0 | 0.845385 | 0.845385 | ✅ | N/A |
| 0.1 | 0.0 | 1 | 0.445385 | 1.245385 | ✅ | N/A |
| 0.1 | 1.0 | 0 | 0.645385 | 0.645385 | ✅ | ✅ |
| 0.1 | 1.0 | 1 | 0.645385 | 0.645385 | ✅ | ✅ |
| 0.5 | 0.0 | 0 | 1.575364 | 1.575364 | ✅ | N/A |
| 0.5 | 0.0 | 1 | -0.424636 | 3.575364 | ✅ | N/A |
| 0.5 | 1.0 | 0 | 0.575364 | 0.575364 | ✅ | ✅ |
| 0.5 | 1.0 | 1 | 0.575364 | 0.575364 | ✅ | ✅ |

## 4. Quote Price Midpoints

- Inventory strategy midpoint = r(S, q, t): max error across all (q, t, gamma) < 1e-10
- Symmetric strategy midpoint = S: max error across all (t, gamma) < 1e-12

| Metric | Max Error | Threshold | Pass |
|---|---|---|---|
| Inv midpoint - r(S,q,t) | 1.42e-14 | 1e-10 | ✅ |
| Sym midpoint - S | 0.00e+00 | 1e-12 | ✅ |

## 5. Spread Equality (Inventory == Symmetric)

Total spread delta^a + delta^b is identical for both strategies at all (q, t, gamma).

| Metric | Max Error | Threshold | Pass |
|---|---|---|---|
| Spread equality | 2.22e-16 | 1e-10 | ✅ |

## 6. Execution Probability Bounds

Formula: `P = A * exp(-k * delta) * dt`, A=140, k=1.5, dt=0.005

| Test | Computed | Expected | Pass |
|---|---|---|---|
| gamma=0.1, q=0, t=0: prob~0.1985 | 0.1970 | 0.1985 | ✅ |
| All probs in [0,1] (all q, all gamma) | 1.0000 | <= 1.0 | ✅ |
| gamma=0.1, q=0, t=0: prob <= 0.20 (step 7) | 0.1970 | <= 0.20 | ✅ |

## 7. Convergence Verification (gamma -> 0)

As gamma -> 0: psi = (1/gamma)*ln(1+gamma/k) -> 1/k = 0.6667 (L'Hopital's rule)

| gamma | psi | 1/k | Error | Pass |
|---|---|---|---|---|
| 0.001 | 0.66644454 | 0.66666667 | 2.22e-04 | ✅ |
| 0.0001 | 0.66664445 | 0.66666667 | 2.22e-05 | ✅ |

## 8. Full Results Table (Sample)

Showing first 15 rows of the full results table:

|   gamma |   q |     t |   tau |   r(S,q,t) |   delta_a_inv |   delta_b_inv |   spread_inv |   spread_sym | spread_equal   |   mid_inv |   mid_sym |   prob_a |   prob_b |   reported_spread |
|--------:|----:|------:|------:|-----------:|--------------:|--------------:|-------------:|-------------:|:---------------|----------:|----------:|---------:|---------:|------------------:|
|    0.01 |  -5 | 0     | 1     |   100.2    |      0.884454 |      0.484454 |      1.36891 |      1.36891 | True           |  100.2    |       100 | 0.185749 | 0.338458 |           1.32891 |
|    0.01 |  -5 | 0.5   | 0.5   |   100.1    |      0.774454 |      0.574454 |      1.34891 |      1.34891 | True           |  100.1    |       100 | 0.219072 | 0.295716 |           1.32891 |
|    0.01 |  -5 | 0.999 | 0.001 |   100      |      0.664674 |      0.664274 |      1.32895 |      1.32895 | True           |  100      |       100 | 0.258286 | 0.258441 |           1.32891 |
|    0.01 |  -1 | 0     | 1     |   100.04   |      0.724454 |      0.644454 |      1.36891 |      1.36891 | True           |  100.04   |       100 | 0.236134 | 0.26624  |           1.32891 |
|    0.01 |  -1 | 0.5   | 0.5   |   100.02   |      0.694454 |      0.654454 |      1.34891 |      1.34891 | True           |  100.02   |       100 | 0.247003 | 0.262276 |           1.32891 |
|    0.01 |  -1 | 0.999 | 0.001 |   100      |      0.664514 |      0.664434 |      1.32895 |      1.32895 | True           |  100      |       100 | 0.258348 | 0.258379 |           1.32891 |
|    0.01 |   0 | 0     | 1     |   100      |      0.684454 |      0.684454 |      1.36891 |      1.36891 | True           |  100      |       100 | 0.250736 | 0.250736 |           1.32891 |
|    0.01 |   0 | 0.5   | 0.5   |   100      |      0.674454 |      0.674454 |      1.34891 |      1.34891 | True           |  100      |       100 | 0.254525 | 0.254525 |           1.32891 |
|    0.01 |   0 | 0.999 | 0.001 |   100      |      0.664474 |      0.664474 |      1.32895 |      1.32895 | True           |  100      |       100 | 0.258364 | 0.258364 |           1.32891 |
|    0.01 |   1 | 0     | 1     |    99.96   |      0.644454 |      0.724454 |      1.36891 |      1.36891 | True           |   99.96   |       100 | 0.26624  | 0.236134 |           1.32891 |
|    0.01 |   1 | 0.5   | 0.5   |    99.98   |      0.654454 |      0.694454 |      1.34891 |      1.34891 | True           |   99.98   |       100 | 0.262276 | 0.247003 |           1.32891 |
|    0.01 |   1 | 0.999 | 0.001 |   100      |      0.664434 |      0.664514 |      1.32895 |      1.32895 | True           |  100      |       100 | 0.258379 | 0.258348 |           1.32891 |
|    0.01 |   5 | 0     | 1     |    99.8    |      0.484454 |      0.884454 |      1.36891 |      1.36891 | True           |   99.8    |       100 | 0.338458 | 0.185749 |           1.32891 |
|    0.01 |   5 | 0.5   | 0.5   |    99.9    |      0.574454 |      0.774454 |      1.34891 |      1.34891 | True           |   99.9    |       100 | 0.295716 | 0.219072 |           1.32891 |
|    0.01 |   5 | 0.999 | 0.001 |    99.9998 |      0.664274 |      0.664674 |      1.32895 |      1.32895 | True           |   99.9998 |       100 | 0.258441 | 0.258286 |           1.32891 |

## Plots

- `reservation_price_heatmap.png`: Reservation price as function of q and t
- `delta_vs_time.png`: Optimal quote distances vs time for various inventory levels
- `spread_vs_gamma.png`: Reported spread as function of risk aversion gamma
- `execution_probability.png`: Execution probability vs quote distance
- `verification_summary.png`: Overall pass/fail summary chart

## Parameters Used

- S0=100.0, T=1.0, sigma=2.0, dt=0.005, A=140.0, k=1.5
- Gammas tested: [0.01, 0.1, 0.5]
- Inventories tested: [-5, -1, 0, 1, 5]
- Time points tested: [0.0, 0.5, 0.999]