from utils import *

def stat_arb_binary_signal_RV_Macro(df_1_2_hedge, rate_10y_a, rate_10y_b, asset_a, asset_b, asset_1, asset_2, threshold):
    """
    Function to run a backtest on a statistical arbitrage strategy using a binary signal
    Parameters
    ----------      
    asset : str
        Name of the asset to be traded
    df_1 : pd.DataFrame
        DataFrame containing the data of the first asset        
    df_2 : pd.DataFrame
        DataFrame containing the data of the second asset
    sample_freq : str
        Sample frequency of the data    
    rolling_window_spread : int
        Rolling window for the spread
    num_std_dev : int
        Number of standard deviations for the Bollinger Bands
    model_name : str
        Name of the model used to generate the signal
    signal : str
        Signal to be used for the strategy
    Returns
    --- 
    temp1 : pd.DataFrame
        DataFrame containing the data of the signals and the strategy

    """

    df_rate_10y_a = pd.DataFrame(rate_10y_a)
    df_rate_10y_b = pd.DataFrame(rate_10y_b)
    
    df_rate_10y_a.columns = ['rate']
    df_rate_10y_b.columns = ['rate']
    spread_10y = df_rate_10y_a - df_rate_10y_b
    spread_10y.columns = ['10y_spread']

    # Z-score of the spread
    spread_10y['z_score_10y'] = (spread_10y['10y_spread'] - spread_10y['10y_spread'].rolling(10).mean()) / spread_10y['10y_spread'].rolling(10).std()
    
    # Ensure proper DataFrame structure
    df_1 = pd.DataFrame(asset_a)
    df_2 = pd.DataFrame(asset_b)
    df_1_2_hedge = pd.DataFrame(df_1_2_hedge)

    # Rename columns
    df_1.columns = [f'{asset_1}_close']
    df_2.columns = [f'{asset_2}_close']
    df_1_2_hedge.columns = [f'{asset_1}_{asset_2}_beta']

    # Align all on the intersection of available dates
    common_index = df_1.index.intersection(df_2.index).intersection(df_1_2_hedge.index)

    df_1 = df_1.loc[common_index]
    df_2 = df_2.loc[common_index]

    df_1_erv = exponential_rolling_volatility(df_1, asset_1, span=5)
    df_2_erv = exponential_rolling_volatility(df_2, asset_2, span=5)

    # Initialize signal column with 0
    spread_10y['signal'] = 0

    spread_10y['long_entry'] = (spread_10y['z_score_10y'] > threshold) 
    spread_10y['short_entry'] = (spread_10y['z_score_10y'] < -threshold)

    # Set 1 for long entries
    spread_10y.loc[spread_10y['long_entry'], 'signal'] = 1

    # Set -1 for short entries
    spread_10y.loc[spread_10y['short_entry'], 'signal'] = -1

    #Merging DFs    
    df_1 = df_1.merge(df_2[[ asset_2 + '_close']], left_index = True, right_index=True, how = 'left')
    df_1 = df_1.merge(df_1_2_hedge[[f'{asset_1}_{asset_2}_beta']], left_index = True, right_index=True, how = 'left')
    df_1 = df_1.merge(spread_10y[['signal']], left_index = True, right_index=True, how = 'left')

    if f'{asset_1}_exp_rolling_vol' in df_1.columns:
        df_1.drop(columns=[f'{asset_1}_exp_rolling_vol'], inplace=True)
    df_1 = df_1.merge(df_1_erv[[f'{asset_1}_exp_rolling_vol']], left_index=True, right_index=True, how='left')
    df_1 = df_1.merge(df_2_erv[[f'{asset_2}_exp_rolling_vol']], left_index = True, right_index=True, how = 'left')

    #Initial NAVs
    df_1 = df_1.reset_index()
    df_1 = df_1.set_index('Dates')

    #Minutely df creation
    minutely_df = df_1.copy()

    #ffill must be done for all the parameters that will be used that have been compute ad higher and lower TFs
    minutely_df = minutely_df[[asset_1+'_close', asset_2+'_close',  f'{asset_1}_{asset_2}_beta', f'{asset_1}_exp_rolling_vol', f'{asset_2}_exp_rolling_vol', 'signal']].ffill()

    #temp1 df creation
    temp1 = minutely_df.copy()
    temp1 = temp1.dropna(subset=[f'{asset_1}_{asset_2}_beta', f'{asset_1}_exp_rolling_vol', f'{asset_2}_exp_rolling_vol', 'signal'])
    temp1['beta'] = temp1[f'{asset_1}_{asset_2}_beta'].rename('beta')
    
    return temp1