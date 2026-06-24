"""
Avellaneda-Stoikov Market-Making Model - Core Formula Implementations

This module implements the closed-form analytical formulas from the
Avellaneda-Stoikov (2008) market-making model.

Reference: Avellaneda, M., & Stoikov, S. (2008). High-frequency trading
in a limit order book. Quantitative Finance, 8(3), 217-224.

Note: Custom implementation — Context7 found no library equivalent for
Avellaneda-Stoikov formulas (paper Equations 3.1, 3.6, 3.7).
"""

import numpy as np
from typing import Literal


# ---------------------------------------------------------------------------
# Global default parameters (Table 1 / Table 2 / Table 3 of the paper)
# ---------------------------------------------------------------------------
S0: float = 100.0    # Initial mid-price
T: float = 1.0       # Terminal time horizon
SIGMA: float = 2.0   # Volatility of the mid-price
DT: float = 0.005    # Time step
Q0: int = 0          # Initial inventory
A: float = 140.0     # Order arrival intensity constant
K: float = 1.5       # Shape parameter for execution probability


# ---------------------------------------------------------------------------
# Core formula implementations
# ---------------------------------------------------------------------------

def reservation_price(
    S: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
) -> float:
    """Compute the reservation (indifference) price r(S, q, t).

    Implements equation r(S,q,t) = S - q * gamma * sigma^2 * (T - t)
    from the Avellaneda-Stoikov paper.

    Parameters
    ----------
    S : float
        Current mid-price.
    q : float
        Current inventory (signed number of shares held).
    t : float
        Current time (must be in [0, T]).
    gamma : float
        Risk-aversion coefficient (>0).
    sigma : float
        Volatility of the mid-price.
    T : float
        Terminal time horizon.

    Returns
    -------
    float
        The reservation price r(S, q, t).
    """
    if t > T:
        raise ValueError(f"t={t} must be <= T={T}")
    if gamma <= 0:
        raise ValueError(f"gamma={gamma} must be > 0")
    tau = T - t
    return S - q * gamma * sigma ** 2 * tau


def _psi(gamma: float, k: float) -> float:
    """Compute the spread component psi = (1/gamma) * ln(1 + gamma/k).

    This term appears in both delta formulas. It represents half the
    reported spread at tau=0.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient (>0).
    k : float
        Shape parameter for execution probability (>0).

    Returns
    -------
    float
        The psi term.
    """
    return (1.0 / gamma) * np.log(1.0 + gamma / k)


def reported_spread(gamma: float, k: float) -> float:
    """Compute the reported (total) spread (2/gamma) * ln(1 + gamma/k).

    This is the full bid-ask spread formula referenced in Tables 1, 2, 3
    of the Avellaneda-Stoikov paper.

    Parameters
    ----------
    gamma : float
        Risk-aversion coefficient (>0).
    k : float
        Shape parameter for execution probability (>0).

    Returns
    -------
    float
        The total reported spread.
    """
    return (2.0 / gamma) * np.log(1.0 + gamma / k)


def delta_inv(
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
    side: Literal["ask", "bid"],
) -> float:
    """Compute optimal quote distance for the inventory strategy.

    Implements Equations 3.6 and 3.7 of Avellaneda-Stoikov:
      delta^a(q,t) = ((1 - 2q)/2) * gamma * sigma^2 * tau + psi
      delta^b(q,t) = ((1 + 2q)/2) * gamma * sigma^2 * tau + psi

    where tau = T - t and psi = (1/gamma)*ln(1 + gamma/k).

    Parameters
    ----------
    q : float
        Current inventory.
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient (>0).
    sigma : float
        Volatility of the mid-price.
    T : float
        Terminal time horizon.
    k : float
        Shape parameter for execution probability (>0).
    side : {'ask', 'bid'}
        Which side of the market to compute.

    Returns
    -------
    float
        The optimal quote distance (delta^a or delta^b).
    """
    if t > T:
        raise ValueError(f"t={t} must be <= T={T}")
    tau = T - t
    psi = _psi(gamma, k)
    if side == "ask":
        # Eq. 3.6
        return (1.0 - 2.0 * q) / 2.0 * gamma * sigma ** 2 * tau + psi
    else:  # bid
        # Eq. 3.7
        return (1.0 + 2.0 * q) / 2.0 * gamma * sigma ** 2 * tau + psi


def half_spread_sym(
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> float:
    """Compute the half-spread for the symmetric benchmark strategy.

    The symmetric strategy quotes symmetrically around S regardless of
    inventory. Half-spread = gamma * sigma^2 * tau / 2 + psi.

    Parameters
    ----------
    t : float
        Current time.
    gamma : float
        Risk-aversion coefficient (>0).
    sigma : float
        Volatility of the mid-price.
    T : float
        Terminal time horizon.
    k : float
        Shape parameter for execution probability (>0).

    Returns
    -------
    float
        The half-spread for the symmetric strategy.
    """
    tau = T - t
    psi = _psi(gamma, k)
    return gamma * sigma ** 2 * tau / 2.0 + psi


def quote_prices_inv(
    S: float,
    q: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> tuple[float, float]:
    """Compute optimal ask and bid quote prices for the inventory strategy.

    p^a = S + delta^a
    p^b = S - delta^b

    Parameters
    ----------
    S : float
        Current mid-price.
    q, t, gamma, sigma, T, k : float
        Model parameters (see delta_inv).

    Returns
    -------
    tuple[float, float]
        (ask_price, bid_price)
    """
    da = delta_inv(q, t, gamma, sigma, T, k, "ask")
    db = delta_inv(q, t, gamma, sigma, T, k, "bid")
    return S + da, S - db


def quote_prices_sym(
    S: float,
    t: float,
    gamma: float,
    sigma: float,
    T: float,
    k: float,
) -> tuple[float, float]:
    """Compute ask and bid quote prices for the symmetric benchmark strategy.

    p^a = S + hs
    p^b = S - hs

    where hs = half_spread_sym.

    Parameters
    ----------
    S : float
        Current mid-price.
    t, gamma, sigma, T, k : float
        Model parameters.

    Returns
    -------
    tuple[float, float]
        (ask_price, bid_price)
    """
    hs = half_spread_sym(t, gamma, sigma, T, k)
    return S + hs, S - hs


def execution_probability(
    delta: float,
    A: float,
    k: float,
    dt: float,
) -> float:
    """Compute the probability that a limit order at distance delta gets filled.

    P(execution) = A * exp(-k * delta) * dt

    This is the arrival rate of market orders hitting the limit order
    within time interval dt.

    Parameters
    ----------
    delta : float
        Distance of the limit order from the mid-price.
    A : float
        Arrival intensity constant.
    k : float
        Shape parameter (sensitivity of execution probability to distance).
    dt : float
        Time step size.

    Returns
    -------
    float
        Execution probability in [0, 1].
    """
    prob = A * np.exp(-k * delta) * dt
    return float(np.clip(prob, 0.0, 1.0))


def psi_limit_gamma_zero(k: float) -> float:
    """Compute limit of (1/gamma)*ln(1 + gamma/k) as gamma -> 0.

    By L'Hopital's rule: lim_{gamma->0} (1/gamma)*ln(1+gamma/k) = 1/k.

    Parameters
    ----------
    k : float
        Shape parameter for execution probability (>0).

    Returns
    -------
    float
        The limit value 1/k.
    """
    return 1.0 / k
