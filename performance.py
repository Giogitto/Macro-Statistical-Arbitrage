import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

def max_dd(returns):
    """Determines the maximum drawdown of a strategy.

    Args:
        returns : (pandas.Series) Daily returns of the strategy, noncumulative.

    Returns:
        (float): Maximum drawdown.
    """
    r = returns.add(1).cumprod()
    dd = r.div(r.cummax()).sub(1)
    mdd = dd.min()
    end = dd.idxmin()
    start = r.loc[:end].idxmax()
    return {"Max Drawdown": round(mdd * 100, 2),
            "Start": start.strftime("%m/%d/%Y"),
            "End": end.strftime("%m/%d/%Y")}

def period_volatility(x, annualization_factor=252):
    """
    Determines the volatility of a strategy.

    Args:
        x : (pandas.Series) Daily returns of the strategy, noncumulative.

        annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                            52 if data is weekly,
                                                                            12 if data is monthly,
                                                                            4 of data is quarterly)

    Returns:
        (float) Volatility.
    """
    return np.std(x) * (annualization_factor ** 0.5)

def period_downside_volatility(x, annualization_factor=252):
    """
    Determines the downside volatility(using only negative returns) of a strategy.

    Args:
        x : (pandas.Series) Daily returns of the strategy, noncumulative.

        annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                            52 if data is weekly,
                                                                            12 if data is monthly,
                                                                            4 of data is quarterly)

    Returns:
        (float) Downside volatility.
    """
    return (np.std(x[x < 0]) * (annualization_factor ** 0.5))

def cumulative_return(x):
    """
        Calculates the cumulative return of a strategy.

        Args:
            x : (pandas.Series) Daily returns of the strategy, noncumulative.

        Returns:
            (float) Cumulative return.
        """
    return (np.prod(1 + x) - 1)

def period_return(x,
                  annualize=True,
                  annualization_factor=252):
    """
        Determines return of a strategy.

        Args:
            x : (pandas.Series) Daily returns of the strategy, noncumulative.
            annualize: boolean, False if annulization is not used, True otherwise
            annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                                52 if data is weekly,
                                                                                12 if data is monthly,
                                                                                4 of data is quarterly)

        Returns:
            (float) Return
        """


    if annualize:
        ann_factor = len(x) / annualization_factor
        return ((1 + cumulative_return(x)) ** (1 / ann_factor)) - 1
    else:
        return cumulative_return(x)

def period_sharpe_ratio(x,
                        annualize=True,
                        annualization_factor=252):
    """
    Determines Sharpe ratio of a strategy.

    Args:
        x : (pandas.Series) Daily returns of the strategy, noncumulative.
        annualize: boolean, False if annulization is not used, True otherwise
        annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                            52 if data is weekly,
                                                                            12 if data is monthly,
                                                                            4 of data is quarterly)

    Returns:
        (float) Sharpe ratio
    """
    a = period_return(x, annualize=annualize, annualization_factor=annualization_factor)
    b = period_volatility(x, annualization_factor=annualization_factor)
    return a / b

def sortino_ratio(x, annualize=True, annualization_factor=252):
    """
    Determines Sortino ratio of a strategy.

    Args:
        x : (pandas.Series) Daily returns of the strategy, noncumulative.
        annualize: boolean, False if annulization is not used, True otherwise
        annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                            52 if data is weekly,
                                                                            12 if data is monthly,
                                                                            4 of data is quarterly)

    Returns:
        (float) Sortino ratio
    """
    a = period_return(x, annualize=annualize, annualization_factor=annualization_factor)
    b = period_downside_volatility(x, annualization_factor=annualization_factor)
    return a / b

def calmar_ratio(x, annualize=True, annualization_factor=252):
    """
    Determines Calmar ratio of a strategy.

    Args:
        x : (pandas.Series) Daily returns of the strategy, noncumulative.
        annualize: boolean, False if annulization is not used, True otherwise
        annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                            52 if data is weekly,
                                                                            12 if data is monthly,
                                                                            4 of data is quarterly)

    Returns:
        (float) Calmar ratio
    """
    dd = max_dd(x)
    dd = dd["Max Drawdown"]
    if dd < 0:
        a = period_return(x, annualize=annualize, annualization_factor=annualization_factor) * 100
        b = abs(dd)
        return a / b
    else:
        return np.nan

def performance(
        returns,
        annualize=True,
        annualization_factor=252,
        color="brown",
        label="LONG",
        verbose=True,
        plot=True):
    """Calculates basic performance measures on series of returns(Return, Volatility, Sharpe).

    Args:
        returns: (pandas Series), Daily(period) noncumulative returns of the strategy
        annualize: boolean,False if annulization is not used, True otherwise
        annualization_factor : int(default 252 days), factor used for annualization of values (252 if data is daily,
                                                                            52 if data is weekly,
                                                                            12 if data is monthly,
                                                                            4 of data is quarterly)
        color: the color used for the plot and printing if verbose=True
        label: the name for the strategy in returns
        verbose: (boolean) True if you want to print the output
        plot: (boolean) True if you want to plot cumulative return of the strategy (returns)

    Returns:
        pandas DataFrame, plot or print of the calculated measures
    """

    Volatility = np.round(period_volatility(returns, annualization_factor=annualization_factor) * 100, 2)
    Return = np.round(period_return(returns, annualize=annualize, annualization_factor=annualization_factor) * 100, 2)
    Sharpe = np.round(period_sharpe_ratio(returns, annualize=annualize, annualization_factor=annualization_factor), 2)
    Sortino = np.round(sortino_ratio(returns, annualize=annualize, annualization_factor=annualization_factor), 2)
    Calmar = np.round(calmar_ratio(returns, annualize=annualize, annualization_factor=annualization_factor), 2)

    max_drawdown = max_dd(returns)
    Max_DD = max_drawdown["Max Drawdown"]
    start = max_drawdown["Start"]
    end = max_drawdown["End"]

    stat = {
        "Return": [Return],
        "Annualized Volatility": [Volatility],
        "Sharpe": [Sharpe],
        "Sortino ratio": [Sortino],
        "Calmar ratio": [Calmar],
        "Max Draw-Down": [Max_DD],
        "MDD Start": [start],
        "MDD End": [end]
    }

    df_output = pd.DataFrame(stat)

    if verbose:
        pd.options.display.notebook_repr_html = True
        df_to_print = df_output.rename(index={0: label})

        def color_b(s):
            return np.where(s == label, f"background-color: {color};", "")

        display(df_to_print.style.apply_index(color_b))

    if plot:
        start = returns.index.min()
        ptf_cum = pd.Series([1], index=[start])
        ptf_cum = pd.concat([ptf_cum, np.cumprod(returns[returns.index > start] + 1)])
        ptf_cum.plot(figsize=(12, 5), color=color, label=label)
        if label is None or label.startswith('_'):
            pass
        else:
            plt.legend()
    return df_output[["Return", "Annualized Volatility", "Sharpe",
                      "Sortino ratio", "Calmar ratio",
                      "Max Draw-Down"]]