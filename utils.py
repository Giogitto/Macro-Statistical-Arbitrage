import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def exponential_rolling_volatility(df, asset_1_name, span=60):
    """
    Calculate the exponential rolling window volatility.
    
    Parameters:
    returns (pd.Series): Series of returns.
    span (int): Span for the exponential weighting.
    df (pd.DataFrame): DataFrame with 'close' prices.
    
    Returns:
    pd.Series: Exponential rolling volatility.
    """
    df[f'{asset_1_name}_log_ret'] = np.log(df[rf'{asset_1_name}_close']/df[rf'{asset_1_name}_close'].shift(1)).dropna()
    df[f'{asset_1_name}_exp_rolling_vol'] = df[f'{asset_1_name}_log_ret'].ewm(span=span, adjust=False).std()*100

    return df

def compute_rolling_beta(
    prices: pd.DataFrame,
    pair: tuple,
    window: int = 60,
    use_log_returns: bool = True,
    shrinkage_alpha: float = 1.0,  # Ridge penalty for shrinkage
    winsorize_pct: float = 0.01  # Winsorize extreme returns
):
    a1, a2 = pair
    p1 = prices[a1]
    p2 = prices[a2]

    if use_log_returns:
        r1 = np.log(p1).diff()
        r2 = np.log(p2).diff()
    else:
        r1 = p1.pct_change()
        r2 = p2.pct_change()

    # Winsorize returns
    def winsorize(series, pct):
        lower = series.quantile(pct)
        upper = series.quantile(1 - pct)
        return series.clip(lower, upper)

    r1 = winsorize(r1, winsorize_pct)
    r2 = winsorize(r2, winsorize_pct)

    betas = pd.Series(index=prices.index, dtype=np.float64)

    for i in range(window, len(prices)):
        x = r2.iloc[i - window:i].values.reshape(-1, 1)
        y = r1.iloc[i - window:i].values

        if np.isnan(x).any() or np.isnan(y).any():
            continue

        model = Ridge(alpha=shrinkage_alpha, fit_intercept=False)
        model.fit(x, y)
        beta = model.coef_[0]
        betas.iloc[i] = beta

    return betas