# Data loader and baseline portfolio methods
# Filename: data_loader_and_baselines.py
# Purpose: load monthly price data (skip first 2 rows by default), compute returns,
# baseline portfolio constructions (1/N, min-variance, Markowitz with cvxpy),
# Ledoit-Wolf shrinkage covariance, and a walk-forward backtest harness.

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
import cvxpy as cp
from typing import Tuple, Dict


def load_prices(path: str, sheet_name=None, skiprows: int = 2, index_col=0) -> pd.DataFrame:
    """
    Load price data from CSV or Excel. By default, skips first 2 rows (your dataset preference).
    path: file path ('.csv' or '.xlsx')
    sheet_name: optional for Excel
    Returns: DataFrame with datetime index and asset columns (float)
    """
    if path.lower().endswith('.csv'):
        df = pd.read_csv(path, skiprows=skiprows, index_col=index_col)
    else:
        df = pd.read_excel(path, sheet_name=sheet_name, skiprows=skiprows, index_col=index_col)
    # try to parse index to datetime
    try:
        df.index = pd.to_datetime(df.index)
    except Exception:
        pass
    df = df.sort_index()
    return df.astype(float)


def compute_returns(prices: pd.DataFrame, method: str = 'log') -> pd.DataFrame:
    """
    Compute monthly returns from price series.
    method: 'log' for log returns, 'simple' for pct_change
    """
    if method == 'log':
        returns = np.log(prices / prices.shift(1))
    else:
        returns = prices.pct_change()
    returns = returns.dropna(how='all')
    return returns


def equal_weight(n_assets: int) -> np.ndarray:
    w = np.ones(n_assets) / n_assets
    return w


def ledroit_wolf_cov(returns: pd.DataFrame) -> np.ndarray:
    """Compute Ledoit-Wolf shrinkage covariance matrix from returns (rows=time, cols=assets)."""
    lw = LedoitWolf().fit(returns.dropna())
    return lw.covariance_


def sample_cov(returns: pd.DataFrame) -> np.ndarray:
    return np.cov(returns.dropna().T)


def min_variance_weights(cov: np.ndarray, bounds: Tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """Analytical minimum variance with box constraints (if bounds=(0,1) this is not closed form).
    We'll solve QP when bounds are active. Otherwise unconstrained solution is proportional to inv(cov) 1.
    """
    n = cov.shape[0]
    ones = np.ones(n)
    try:
        inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(cov)
    w = inv.dot(ones)
    w = w / (ones.dot(w))
    # note: this ignores box constraints; use qp_markowitz with lambda large for constrained minvar
    return w


def qp_markowitz(cov: np.ndarray,
                 mu: np.ndarray = None,
                 risk_aversion: float = 1.0,
                 lower: float = 0.0,
                 upper: float = 1.0,
                 full_investment: bool = True) -> np.ndarray:
    """
    Solve Markowitz QP: minimize w' Sigma w - risk_aversion * mu' w
    subject to sum(w)=1 (if full_investment) and lower <= w_i <= upper
    Returns weight vector.
    """
    n = cov.shape[0]
    w = cp.Variable(n)
    Sigma = cp.Parameter((n, n), PSD=True)
    Sigma.value = cov
    if mu is None:
        mu = np.zeros(n)
    obj = cp.quad_form(w, Sigma) - risk_aversion * mu @ w
    constraints = [w >= lower, w <= upper]
    if full_investment:
        constraints.append(cp.sum(w) == 1)
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.SCS, verbose=False)
    if w.value is None:
        # fallback to naive
        return equal_weight(n)
    return np.array(w.value).flatten()


# Walk-forward backtest harness

def portfolio_performance(returns: pd.Series) -> Dict[str, float]:
    """Compute simple performance metrics from portfolio returns series (monthly returns expected)."""
    r = returns.dropna()
    if r.empty:
        return {"annual_return": np.nan, "annual_vol": np.nan, "sharpe": np.nan, "cum_return": np.nan}
    ann_ret = (1 + r.mean()) ** 12 - 1
    ann_vol = r.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum = (1 + r).cumprod().iloc[-1] - 1
    return {"annual_return": ann_ret, "annual_vol": ann_vol, "sharpe": sharpe, "cum_return": cum}


def walk_forward_backtest(returns: pd.DataFrame,
                           in_window: int = 36,
                           rebalance_freq: int = 1,
                           method: str = 'markowitz',
                           risk_aversion: float = 1.0,
                           lower: float = 0.0,
                           upper: float = 1.0,
                           cov_method: str = 'sample') -> Tuple[pd.Series, pd.DataFrame]:
    """
    returns: DataFrame of asset returns (index=time, columns=assets)
    Returns: portfolio_returns (Series) and a DataFrame of weights per rebalance date
    """
    dates = returns.dropna(how='all').index
    n_assets = returns.shape[1]
    weight_history = []
    weight_index = []
    port_rets = []

    for t in range(in_window, len(dates), rebalance_freq):
        train_slice = returns.iloc[t-in_window:t]
        test_date = dates[t]
        # estimate mu and cov
        mu = train_slice.mean().values
        if cov_method == 'ledoit':
            cov = ledroit_wolf_cov(train_slice)
        else:
            cov = sample_cov(train_slice)
        # choose weights
        if method == '1/n':
            w = equal_weight(n_assets)
        elif method == 'minvar':
            # use QP to respect bounds
            w = qp_markowitz(cov, mu=None, risk_aversion=0.0, lower=lower, upper=upper, full_investment=True)
        elif method == 'markowitz':
            w = qp_markowitz(cov, mu=mu, risk_aversion=risk_aversion, lower=lower, upper=upper, full_investment=True)
        else:
            raise ValueError('Unknown method')
        weight_history.append(w)
        weight_index.append(test_date)
        # compute next-period return (hold for 1 period)
        try:
            asset_ret = returns.iloc[t]
        except Exception:
            asset_ret = returns.loc[test_date]
        port_ret = np.dot(w, asset_ret.fillna(0).values)
        port_rets.append((test_date, port_ret))

    weight_df = pd.DataFrame(np.vstack(weight_history), index=weight_index, columns=returns.columns)
    port_series = pd.Series([x[1] for x in port_rets], index=[x[0] for x in port_rets])
    return port_series, weight_df


if __name__ == '__main__':
    # Example usage (replace 'prices.csv' with your data path)
    # prices = load_prices('prices.csv')
    # returns = compute_returns(prices, method='log')
    # port, weights = walk_forward_backtest(returns, in_window=36, method='markowitz', risk_aversion=2.0, cov_method='ledoit')
    # perf = portfolio_performance(port)
    # print(perf)
    pass
