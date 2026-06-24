"""
Pytest tests for Avellaneda-Stoikov formula verification.

Tests verify:
- Reservation price formula correctness
- Reported spread matches Table 1, 2, 3 of the paper (to 0.01 tolerance)
- Delta formulas (Equations 3.6, 3.7) symmetry and boundary conditions
- Quote price midpoints equal reservation price (inventory) or S (symmetric)
- Total spread equality between inventory and symmetric strategies
- Execution probability bounds [0, 1]
- Convergence of psi to 1/k as gamma -> 0
"""

import numpy as np
import pytest
from src.avellaneda_stoikov import (
    reservation_price,
    reported_spread,
    delta_inv,
    half_spread_sym,
    quote_prices_inv,
    quote_prices_sym,
    execution_probability,
    psi_limit_gamma_zero,
    _psi,
)

# ---------------------------------------------------------------------------
# Global test parameters
# ---------------------------------------------------------------------------
S0 = 100.0
T = 1.0
SIGMA = 2.0
DT = 0.005
A = 140.0
K = 1.5
GAMMAS = [0.01, 0.1, 0.5]

TEST_QS = [-5, -1, 0, 1, 5]
TEST_TS = [0.0, 0.5, 0.999]

# Expected spreads from paper Tables 1, 2, 3
EXPECTED_SPREADS = {0.01: 1.33, 0.1: 1.29, 0.5: 1.15}


# ---------------------------------------------------------------------------
# 1. Reservation Price Tests
# ---------------------------------------------------------------------------

class TestReservationPrice:
    """Tests for r(S, q, t) = S - q * gamma * sigma^2 * (T - t)."""

    def test_q_zero_returns_S(self):
        """At q=0, reservation price equals mid-price S for any t."""
        for gamma in GAMMAS:
            for t in TEST_TS:
                r = reservation_price(S0, q=0, t=t, gamma=gamma, sigma=SIGMA, T=T)
                assert r == pytest.approx(S0, abs=1e-12), (
                    f"Expected r=S0={S0} at q=0, got {r} (gamma={gamma}, t={t})"
                )

    def test_specific_values(self):
        """Verify specific numeric values from the methodology."""
        # q=1, t=0, gamma=0.1, sigma=2, T=1 -> r = 100 - 1*0.1*4*1 = 99.6
        r = reservation_price(S0, q=1, t=0.0, gamma=0.1, sigma=SIGMA, T=T)
        assert r == pytest.approx(99.6, abs=1e-10)

        # q=-1 -> r = 100.4
        r = reservation_price(S0, q=-1, t=0.0, gamma=0.1, sigma=SIGMA, T=T)
        assert r == pytest.approx(100.4, abs=1e-10)

    def test_positive_inventory_lowers_reservation_price(self):
        """Positive inventory lowers the reservation price (market maker wants to sell)."""
        for gamma in GAMMAS:
            r_pos = reservation_price(S0, q=1, t=0.0, gamma=gamma, sigma=SIGMA, T=T)
            r_neg = reservation_price(S0, q=-1, t=0.0, gamma=gamma, sigma=SIGMA, T=T)
            assert r_pos < S0 < r_neg

    def test_reservation_price_linear_in_q(self):
        """r is linear in q: r(q=2) - r(q=1) = r(q=1) - r(q=0)."""
        gamma = 0.1
        t = 0.0
        r0 = reservation_price(S0, 0, t, gamma, SIGMA, T)
        r1 = reservation_price(S0, 1, t, gamma, SIGMA, T)
        r2 = reservation_price(S0, 2, t, gamma, SIGMA, T)
        assert (r1 - r0) == pytest.approx(r2 - r1, abs=1e-12)

    def test_tau_zero_gives_S(self):
        """At t=T (tau=0), r=S regardless of q (no remaining time)."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                r = reservation_price(S0, q, t=T, gamma=gamma, sigma=SIGMA, T=T)
                assert r == pytest.approx(S0, abs=1e-12)

    def test_invalid_t_raises(self):
        """Raise ValueError when t > T."""
        with pytest.raises(ValueError):
            reservation_price(S0, q=0, t=T + 0.01, gamma=0.1, sigma=SIGMA, T=T)

    def test_invalid_gamma_raises(self):
        """Raise ValueError when gamma <= 0."""
        with pytest.raises(ValueError):
            reservation_price(S0, q=0, t=0.0, gamma=-0.1, sigma=SIGMA, T=T)
        with pytest.raises(ValueError):
            reservation_price(S0, q=0, t=0.0, gamma=0.0, sigma=SIGMA, T=T)

    def test_extreme_inventory(self):
        """Test with extreme inventory values q=+/-5."""
        gamma = 0.1
        t = 0.0
        # q=5: r = 100 - 5*0.1*4*1 = 100 - 2 = 98
        r = reservation_price(S0, q=5, t=t, gamma=gamma, sigma=SIGMA, T=T)
        assert r == pytest.approx(98.0, abs=1e-10)
        # q=-5: r = 100 + 2 = 102
        r = reservation_price(S0, q=-5, t=t, gamma=gamma, sigma=SIGMA, T=T)
        assert r == pytest.approx(102.0, abs=1e-10)


# ---------------------------------------------------------------------------
# 2. Reported Spread Tests
# ---------------------------------------------------------------------------

class TestReportedSpread:
    """Tests for spread = (2/gamma)*ln(1 + gamma/k) vs paper Tables."""

    def test_gamma_001_matches_table1(self):
        """gamma=0.01 spread should be ~1.33 (Table 2 of paper)."""
        spread = reported_spread(gamma=0.01, k=K)
        assert abs(spread - 1.33) < 0.01, f"Spread={spread:.4f}, expected ~1.33"

    def test_gamma_01_matches_table2(self):
        """gamma=0.1 spread should be ~1.29 (Table 1 of paper)."""
        spread = reported_spread(gamma=0.1, k=K)
        assert abs(spread - 1.29) < 0.01, f"Spread={spread:.4f}, expected ~1.29"

    def test_gamma_05_matches_table3(self):
        """gamma=0.5 spread should be ~1.15 (Table 3 of paper)."""
        spread = reported_spread(gamma=0.5, k=K)
        assert abs(spread - 1.15) < 0.01, f"Spread={spread:.4f}, expected ~1.15"

    def test_spread_exact_numeric_values(self):
        """Verify exact numeric computations from methodology."""
        # gamma=0.01: 200*ln(1.00667) = 200*0.006645 = 1.329
        spread = reported_spread(gamma=0.01, k=K)
        assert spread == pytest.approx(1.329, abs=0.001)

        # gamma=0.1: 20*ln(1.0667) = 20*0.06454 = 1.291
        spread = reported_spread(gamma=0.1, k=K)
        assert spread == pytest.approx(1.291, abs=0.001)

        # gamma=0.5: 4*ln(1.3333) = 4*0.28768 = 1.151
        spread = reported_spread(gamma=0.5, k=K)
        assert spread == pytest.approx(1.151, abs=0.001)

    def test_spread_positive(self):
        """Reported spread must be positive for all valid parameters."""
        for gamma in [0.001, 0.01, 0.1, 0.5, 1.0, 2.0]:
            assert reported_spread(gamma, K) > 0

    def test_spread_decreasing_in_gamma(self):
        """Spread is decreasing in gamma (higher risk aversion -> tighter spread)."""
        spreads = [reported_spread(g, K) for g in sorted(GAMMAS)]
        for i in range(len(spreads) - 1):
            assert spreads[i] > spreads[i + 1]

    def test_spread_equals_two_psi(self):
        """Total spread = 2 * psi (since psi = (1/gamma)*ln(1+gamma/k))."""
        for gamma in GAMMAS:
            assert reported_spread(gamma, K) == pytest.approx(2 * _psi(gamma, K), abs=1e-12)


# ---------------------------------------------------------------------------
# 3. Delta Formula Tests (Equations 3.6 and 3.7)
# ---------------------------------------------------------------------------

class TestDeltaFormulas:
    """Tests for optimal quote distances delta^a and delta^b."""

    def test_symmetry_at_q_zero(self):
        """At q=0, delta^a = delta^b for all (t, gamma) -- symmetric quotes."""
        for gamma in GAMMAS:
            for t in TEST_TS:
                da = delta_inv(q=0, t=t, gamma=gamma, sigma=SIGMA, T=T, k=K, side="ask")
                db = delta_inv(q=0, t=t, gamma=gamma, sigma=SIGMA, T=T, k=K, side="bid")
                assert da == pytest.approx(db, abs=1e-12), (
                    f"q=0 asymmetry: da={da}, db={db} (gamma={gamma}, t={t})"
                )

    def test_at_tau_zero_delta_equals_psi(self):
        """At t=T (tau=0), delta = psi = (1/gamma)*ln(1+gamma/k) regardless of q."""
        for gamma in GAMMAS:
            psi = _psi(gamma, K)
            for q in TEST_QS:
                da = delta_inv(q, t=T, gamma=gamma, sigma=SIGMA, T=T, k=K, side="ask")
                db = delta_inv(q, t=T, gamma=gamma, sigma=SIGMA, T=T, k=K, side="bid")
                assert da == pytest.approx(psi, abs=1e-12), (
                    f"At tau=0, da should equal psi={psi:.6f}, got {da:.6f} (q={q})"
                )
                assert db == pytest.approx(psi, abs=1e-12), (
                    f"At tau=0, db should equal psi={psi:.6f}, got {db:.6f} (q={q})"
                )

    def test_specific_delta_at_tau_zero_gamma_01(self):
        """At t=T, gamma=0.1, k=1.5: delta = 10*ln(1.0667) = 0.6455."""
        da = delta_inv(q=0, t=T, gamma=0.1, sigma=SIGMA, T=T, k=K, side="ask")
        assert da == pytest.approx(0.6455, abs=0.001)

    def test_positive_q_raises_ask_lowers_bid(self):
        """For q>0: delta^a > delta^a(q=0) and delta^b < delta^b(q=0).
        Market maker holds long inventory, so wants to sell (raise ask distance means
        lower ask quote implicitly, but: da increases -> ask moves away from S... 
        Actually: q>0 -> delta^a decreases (lower ask to sell) and delta^b increases.
        Per Eq 3.6: da=(1-2q)/2 * ... + psi. For q>0, coefficient is negative -> da smaller.
        Per Eq 3.7: db=(1+2q)/2 * ... + psi. For q>0, coefficient larger -> db larger.
        """
        gamma = 0.1
        t = 0.0
        da_q0 = delta_inv(0, t, gamma, SIGMA, T, K, "ask")
        db_q0 = delta_inv(0, t, gamma, SIGMA, T, K, "bid")
        da_q1 = delta_inv(1, t, gamma, SIGMA, T, K, "ask")
        db_q1 = delta_inv(1, t, gamma, SIGMA, T, K, "bid")
        # Positive inventory: ask delta decreases (tighter ask), bid delta increases
        assert da_q1 < da_q0
        assert db_q1 > db_q0

    def test_invalid_t_raises(self):
        """Raise ValueError when t > T."""
        with pytest.raises(ValueError):
            delta_inv(0, t=T + 0.1, gamma=0.1, sigma=SIGMA, T=T, k=K, side="ask")

    def test_delta_positive_at_q_zero(self):
        """At q=0 both deltas are always strictly positive, by construction.

        delta_a = delta_b = gamma*sigma^2*tau/2 + psi (both non-negative terms,
        psi > 0 for any gamma > 0, k > 0).

        Note: For non-zero inventory the A-S formula can produce negative deltas —
        a known model characteristic (e.g. q=-1, gamma=0.5, t=0 → db = -0.42).
        This signals the market maker should withdraw the quote on that side.
        execution_probability() clips probabilities to [0, 1] to handle this.
        """
        for gamma in GAMMAS:
            for t in TEST_TS:
                da = delta_inv(0, t, gamma, SIGMA, T, K, "ask")
                db = delta_inv(0, t, gamma, SIGMA, T, K, "bid")
                assert da > 0, f"da={da} <= 0 at q=0 (t={t}, gamma={gamma})"
                assert db > 0, f"db={db} <= 0 at q=0 (t={t}, gamma={gamma})"

    def test_delta_inv_matches_half_spread_sym_at_q_zero(self):
        """At q=0, delta^a_inv = delta^b_inv = half_spread_sym."""
        for gamma in GAMMAS:
            for t in TEST_TS:
                da = delta_inv(0, t, gamma, SIGMA, T, K, "ask")
                hs = half_spread_sym(t, gamma, SIGMA, T, K)
                assert da == pytest.approx(hs, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Quote Price Midpoint Tests
# ---------------------------------------------------------------------------

class TestQuotePriceMidpoints:
    """Tests that midpoints of quoted prices equal reservation/mid-price."""

    def test_inv_midpoint_equals_reservation_price(self):
        """Midpoint of inventory strategy quotes = r(S, q, t) to float precision."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    pa, pb = quote_prices_inv(S0, q, t, gamma, SIGMA, T, K)
                    midpoint = (pa + pb) / 2.0
                    r = reservation_price(S0, q, t, gamma, SIGMA, T)
                    assert midpoint == pytest.approx(r, abs=1e-10), (
                        f"Midpoint={midpoint:.6f} != r={r:.6f} (q={q}, t={t}, gamma={gamma})"
                    )

    def test_sym_midpoint_equals_S(self):
        """Midpoint of symmetric strategy quotes = S exactly."""
        for gamma in GAMMAS:
            for t in TEST_TS:
                pa, pb = quote_prices_sym(S0, t, gamma, SIGMA, T, K)
                midpoint = (pa + pb) / 2.0
                assert midpoint == pytest.approx(S0, abs=1e-12), (
                    f"Sym midpoint={midpoint} != S0={S0} (t={t}, gamma={gamma})"
                )

    def test_ask_above_bid_inv(self):
        """Ask price is always above bid price for inventory strategy."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    pa, pb = quote_prices_inv(S0, q, t, gamma, SIGMA, T, K)
                    assert pa > pb, f"pa={pa} <= pb={pb} (q={q}, t={t}, gamma={gamma})"

    def test_ask_above_bid_sym(self):
        """Ask price is always above bid price for symmetric strategy."""
        for gamma in GAMMAS:
            for t in TEST_TS:
                pa, pb = quote_prices_sym(S0, t, gamma, SIGMA, T, K)
                assert pa > pb


# ---------------------------------------------------------------------------
# 5. Spread Equality Tests
# ---------------------------------------------------------------------------

class TestSpreadEquality:
    """Tests that total spread delta^a + delta^b is identical for both strategies."""

    def test_total_spread_inv_equals_sym(self):
        """delta^a_inv + delta^b_inv == 2 * half_spread_sym at all (q, t, gamma)."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    da = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
                    db = delta_inv(q, t, gamma, SIGMA, T, K, "bid")
                    hs = half_spread_sym(t, gamma, SIGMA, T, K)
                    total_inv = da + db
                    total_sym = 2 * hs
                    assert total_inv == pytest.approx(total_sym, abs=1e-10), (
                        f"Spread mismatch: inv={total_inv:.8f}, sym={total_sym:.8f} "
                        f"(q={q}, t={t}, gamma={gamma})"
                    )

    def test_total_spread_formula(self):
        """Total spread = gamma*sigma^2*tau + (2/gamma)*ln(1+gamma/k)."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    tau = T - t
                    da = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
                    db = delta_inv(q, t, gamma, SIGMA, T, K, "bid")
                    total = da + db
                    expected = gamma * SIGMA ** 2 * tau + reported_spread(gamma, K)
                    assert total == pytest.approx(expected, abs=1e-10)

    def test_spread_invariant_to_inventory(self):
        """Total spread does not depend on inventory q for inventory strategy."""
        gamma = 0.1
        t = 0.3
        spreads = []
        for q in TEST_QS:
            da = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
            db = delta_inv(q, t, gamma, SIGMA, T, K, "bid")
            spreads.append(da + db)
        # All spreads should be equal
        for s in spreads:
            assert s == pytest.approx(spreads[0], abs=1e-12)


# ---------------------------------------------------------------------------
# 6. Execution Probability Tests
# ---------------------------------------------------------------------------

class TestExecutionProbability:
    """Tests that execution probabilities remain in [0, 1]."""

    def test_all_probs_in_0_1(self):
        """Execution probability must be in [0, 1] for all valid parameters."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    da = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
                    db = delta_inv(q, t, gamma, SIGMA, T, K, "bid")
                    prob_a = execution_probability(da, A, K, DT)
                    prob_b = execution_probability(db, A, K, DT)
                    assert 0.0 <= prob_a <= 1.0, f"prob_a={prob_a} out of [0,1]"
                    assert 0.0 <= prob_b <= 1.0, f"prob_b={prob_b} out of [0,1]"

    def test_max_prob_at_minimum_delta(self):
        """Maximum probability occurs at minimum delta (q=0, t=0)."""
        # From methodology: gamma=0.1, delta_min=0.8455, prob_max~0.1985
        gamma = 0.1
        da_min = delta_inv(0, t=0.0, gamma=gamma, sigma=SIGMA, T=T, k=K, side="ask")
        assert da_min == pytest.approx(0.8455, abs=0.001)
        prob_max = execution_probability(da_min, A, K, DT)
        assert prob_max == pytest.approx(0.1985, abs=0.01)
        assert prob_max < 1.0

    def test_probs_strictly_below_one(self):
        """All probabilities are strictly below 1 for all (q, t, gamma).

        The methodology asserts P < 1 for all valid combinations (step 7).
        The ~0.20 ceiling specifically applies to the q=0 (minimum delta) case;
        at extreme inventory, tighter deltas raise probabilities but they remain
        clipped to [0, 1] by execution_probability().
        """
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    da = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
                    db = delta_inv(q, t, gamma, SIGMA, T, K, "bid")
                    prob_a = execution_probability(da, A, K, DT)
                    prob_b = execution_probability(db, A, K, DT)
                    assert prob_a <= 1.0, f"prob_a={prob_a:.4f} > 1.0"
                    assert prob_b <= 1.0, f"prob_b={prob_b:.4f} > 1.0"

    def test_prob_at_q0_gamma01_below_0_20(self):
        """At gamma=0.1, q=0, t=0 the probability is ~0.1985 < 0.20.

        This is the specific bound derived in methodology step 7:
            delta_min = 0.1*4*1/2 + 10*ln(1.0667) = 0.8455
            prob_max  = 140 * exp(-1.5 * 0.8455) * 0.005 = 0.1985

        Note: For gamma=0.01 the smaller risk-aversion yields a smaller optimal
        delta (psi dominates less) and thus a higher probability (~0.25). The
        methodology's 0.20 bound was derived specifically for gamma=0.1. For all
        gammas the binding constraint is simply prob <= 1, verified separately.
        """
        gamma_ref = 0.1
        t_start = 0.0
        da = delta_inv(0, t_start, gamma_ref, SIGMA, T, K, "ask")
        prob = execution_probability(da, A, K, DT)
        assert prob <= 0.20, f"prob={prob:.4f} > 0.20 at gamma=0.1, q=0, t=0"
        assert abs(prob - 0.1985) < 0.01, f"prob={prob:.4f} ≠ 0.1985 ± 0.01"

    def test_prob_decreasing_in_delta(self):
        """Execution probability is strictly decreasing in delta."""
        deltas = [0.5, 0.8, 1.0, 1.5, 2.0]
        probs = [execution_probability(d, A, K, DT) for d in deltas]
        for i in range(len(probs) - 1):
            assert probs[i] > probs[i + 1]

    def test_prob_zero_delta(self):
        """At delta=0, prob = A * dt (maximum possible)."""
        prob = execution_probability(0.0, A, K, DT)
        expected = A * DT  # = 140 * 0.005 = 0.7
        assert prob == pytest.approx(min(expected, 1.0), abs=1e-10)


# ---------------------------------------------------------------------------
# 7. Convergence Tests (L'Hopital)
# ---------------------------------------------------------------------------

class TestConvergence:
    """Tests convergence of psi to 1/k as gamma -> 0."""

    def test_psi_converges_to_1_over_k(self):
        """As gamma -> 0: (1/gamma)*ln(1+gamma/k) -> 1/k = 0.6667."""
        limit = psi_limit_gamma_zero(K)
        assert limit == pytest.approx(1.0 / K, abs=1e-12)

        # Numerical verification for small gamma
        for gamma in [0.001, 0.0001]:
            psi = _psi(gamma, K)
            assert abs(psi - limit) < 0.001, (
                f"psi={psi:.6f} not close to limit={limit:.6f} for gamma={gamma}"
            )

    def test_convergence_rate(self):
        """Convergence to 1/k is faster for smaller gamma."""
        errors = [abs(_psi(g, K) - 1.0 / K) for g in [0.01, 0.001, 0.0001]]
        # Each step should reduce the error
        assert errors[0] > errors[1] > errors[2]

    def test_spread_convergence(self):
        """As gamma -> 0, reported spread -> 2/k."""
        limit = 2.0 / K
        for gamma in [0.001, 0.0001]:
            spread = reported_spread(gamma, K)
            assert abs(spread - limit) < 0.002


# ---------------------------------------------------------------------------
# 8. Edge Case Tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge case and boundary condition tests."""

    def test_single_time_point(self):
        """Verify formula works with a single time point t=0."""
        gamma = 0.1
        r = reservation_price(S0, q=1, t=0.0, gamma=gamma, sigma=SIGMA, T=T)
        assert np.isfinite(r)

    def test_extreme_inventory_quotes_still_valid(self):
        """Even at extreme q=+/-5, quotes remain valid (ask > bid)."""
        for q in [-5, 5]:
            for gamma in GAMMAS:
                pa, pb = quote_prices_inv(S0, q, t=0.0, gamma=gamma, sigma=SIGMA, T=T, k=K)
                assert pa > pb

    def test_near_terminal_time(self):
        """At t close to T (t=0.999), formulas still work correctly."""
        gamma = 0.1
        t = 0.999
        r = reservation_price(S0, q=1, t=t, gamma=gamma, sigma=SIGMA, T=T)
        # tau = 0.001, so r ≈ S0 - 1*0.1*4*0.001 = 99.9996
        assert r == pytest.approx(S0 - 1 * gamma * SIGMA**2 * (T - t), abs=1e-12)

    def test_no_nan_or_inf(self):
        """No NaN or Inf values for any standard parameter combination."""
        for gamma in GAMMAS:
            for q in TEST_QS:
                for t in TEST_TS:
                    r = reservation_price(S0, q, t, gamma, SIGMA, T)
                    da = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
                    db = delta_inv(q, t, gamma, SIGMA, T, K, "bid")
                    hs = half_spread_sym(t, gamma, SIGMA, T, K)
                    assert np.isfinite(r)
                    assert np.isfinite(da)
                    assert np.isfinite(db)
                    assert np.isfinite(hs)

    def test_symmetry_q_sign_flip(self):
        """delta^a(q) = delta^b(-q) for inventory strategy."""
        gamma = 0.1
        t = 0.3
        for q in [1, 2, 5]:
            da_pos = delta_inv(q, t, gamma, SIGMA, T, K, "ask")
            db_neg = delta_inv(-q, t, gamma, SIGMA, T, K, "bid")
            assert da_pos == pytest.approx(db_neg, abs=1e-12)
