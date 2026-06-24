# Avellaneda-Stoikov Market-Making Model: Formula Verification

This repository implements and verifies all closed-form analytical formulas from the
**Avellaneda-Stoikov (2008)** market-making model as a prerequisite quality-control gate
before Monte Carlo simulation runs.

## Reference

Avellaneda, M., & Stoikov, S. (2008). *High-frequency trading in a limit order book.*
Quantitative Finance, 8(3), 217-224.

## Project Structure

```
.
├── data/                      # Data directory (no external data required for this experiment)
├── src/
│   └── avellaneda_stoikov.py  # Core formula implementations
├── exp/
│   └── run_verification.py   # Experiment: runs all verifications & generates results
├── tests/
│   └── test_as_formulas.py   # Comprehensive pytest test suite
├── results/
│   ├── RESULTS.md            # Experiment results summary
│   ├── verification_table.csv
│   └── *.png                  # Verification plots
└── README.md
```

## Formulas Verified

1. **Reservation Price**: `r(S, q, t) = S - q * gamma * sigma^2 * (T - t)`
2. **Reported Spread**: `(2/gamma) * ln(1 + gamma/k)` — validated against Tables 1, 2, 3
3. **Delta (Inventory Strategy)**: Equations 3.6 and 3.7
   - `delta^a = ((1 - 2q)/2) * gamma * sigma^2 * tau + psi`
   - `delta^b = ((1 + 2q)/2) * gamma * sigma^2 * tau + psi`
4. **Symmetric Strategy**: `half_spread = gamma * sigma^2 * tau / 2 + psi`
5. **Execution Probability**: `P = A * exp(-k * delta) * dt`

## Parameters

| Parameter | Value | Description |
|---|---|---|
| S0 | 100.0 | Initial mid-price |
| T | 1.0 | Terminal time horizon |
| sigma | 2.0 | Mid-price volatility |
| dt | 0.005 | Time step |
| A | 140.0 | Order arrival intensity |
| k | 1.5 | Execution probability shape |
| gamma | {0.01, 0.1, 0.5} | Risk aversion coefficients |

## Running

```bash
# Install dependencies
pip install numpy scipy pandas matplotlib seaborn pytest

# Run experiment (generates results/ outputs)
python exp/run_verification.py

# Run tests
pytest tests/ -v
```

## Expected Results

| gamma | Reported Spread | Expected (paper) | Pass |
|---|---|---|---|
| 0.01 | 1.329 | ~1.33 | ✅ |
| 0.1 | 1.291 | ~1.29 | ✅ |
| 0.5 | 1.151 | ~1.15 | ✅ |

All 7 verification categories pass with zero test failures across all
(q, t, gamma) combinations tested.
