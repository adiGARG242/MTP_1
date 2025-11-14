# Projected SGD for Mean-Variance Portfolio Optimization
# Filename: projected_sgd.py
# Purpose: Implement SGD, Momentum SGD, and Adam optimizers for portfolio weights
# constrained to the simplex (long-only, fully-invested)

import numpy as np

def simplex_projection(v, z=1.0):
    """Project a vector v onto the simplex {w: w >=0, sum(w)=z} using algorithm from [Duchi et al. 2008]."""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, n+1) > (cssv - z))[0][-1]
    theta = (cssv[rho] - z) / (rho + 1.0)
    w = np.maximum(v - theta, 0)
    return w


def projected_sgd(mu, Sigma, risk_aversion=1.0, lr=0.01, epochs=1000, w_init=None):
    """Vanilla Projected SGD for mean-variance portfolio optimization."""
    n = len(mu)
    if w_init is None:
        w = np.ones(n) / n
    else:
        w = w_init.copy()
    for t in range(epochs):
        grad = Sigma @ w - risk_aversion * mu
        w = w - lr * grad
        w = simplex_projection(w)
    return w


def projected_sgd_momentum(mu, Sigma, risk_aversion=1.0, lr=0.01, epochs=1000, beta=0.9, w_init=None):
    """SGD with momentum."""
    n = len(mu)
    if w_init is None:
        w = np.ones(n) / n
    v = np.zeros(n)
    for t in range(epochs):
        grad = Sigma @ w - risk_aversion * mu
        v = beta * v + lr * grad
        w = w - v
        w = simplex_projection(w)
    return w


def projected_adam(mu, Sigma, risk_aversion=1.0, lr=0.01, epochs=1000, beta1=0.9, beta2=0.999, eps=1e-8, w_init=None):
    """Adam optimizer projected onto the simplex."""
    n = len(mu)
    if w_init is None:
        w = np.ones(n) / n
    m = np.zeros(n)
    v = np.zeros(n)
    for t in range(1, epochs+1):
        grad = Sigma @ w - risk_aversion * mu
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad**2)
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        w = simplex_projection(w)
    return w
