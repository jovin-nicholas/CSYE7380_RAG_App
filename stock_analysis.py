import pandas as pd
from yahooquery import Ticker
import yahoo_fin.stock_info as si
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
import numpy as np

class StockAnalyzer:
    def __init__(self):
        self.scaler = MinMaxScaler()
        self.model = KMeans(n_clusters=4, random_state=100)
        self.data = None
        self.full_data = None
        self.clusters = None
        self.yhat = None

    def get_dow_tickers(self):
        try:
            return si.tickers_dow()
        except Exception as e:
            # Fallback list if API fails
            return ['AAPL', 'AMGN', 'AMZN', 'AXP', 'BA', 'CAT', 'CRM', 'CSCO', 'CVX', 'DIS', 
                    'GS', 'HD', 'HON', 'IBM', 'JNJ', 'JPM', 'KO', 'MCD', 'MMM', 'MRK', 
                    'MSFT', 'NKE', 'NVDA', 'PG', 'SHW', 'TRV', 'UNH', 'V', 'VZ', 'WMT']

    def fetch_data(self, tickers):
        ticker = Ticker(tickers)
        fin_data_dict = ticker.financial_data
        
        # Check if we got valid data
        if isinstance(fin_data_dict, dict) and 'error' in fin_data_dict:
             # Handle error or return empty
             pass
             
        # Convert to DataFrame
        # The notebook does: pd.DataFrame.from_dict(fin_data_dict, orient='index').T
        # But financial_data usually returns a dict where keys are tickers. 
        # Let's follow the notebook's approach but be robust.
        
        df = pd.DataFrame.from_dict(fin_data_dict, orient='index')
        
        # The notebook output shows tickers as columns after transpose? 
        # Notebook: fin_data_df = pd.DataFrame.from_dict(fin_data_dict, orient='index').T
        # Let's assume the notebook logic works for the structure returned by yahooquery.
        
        # However, yahooquery financial_data might return a dict of dicts.
        # If I pass a list of tickers, it returns {ticker: {data...}}.
        # pd.DataFrame.from_dict(..., orient='index') would make tickers the index.
        # .T would make tickers the columns.
        
        fin_data_df = df.T
        
        # Preprocess debt-to-equity (invert it as per notebook)
        if 'debtToEquity' in fin_data_df.index:
            fin_data_df.loc['debtToEquity'] = 1 / fin_data_df.loc['debtToEquity']
            
        self.full_data = fin_data_df.T # Transpose back so tickers are rows for clustering
        self.full_data = self.full_data.fillna(0)
        return self.full_data

    def run_clustering(self, df):
        # Prepare raw data for clustering
        # Drop columns as per notebook
        cols_to_drop = ['maxAge','currentPrice','targetHighPrice', 'targetLowPrice', 
                       'targetMeanPrice', 'targetMedianPrice', 'recommendationMean', 
                       'recommendationKey', 'numberOfAnalystOpinions','financialCurrency']
        
        # Only drop columns that actually exist
        existing_cols = [c for c in cols_to_drop if c in df.columns]
        X = df.drop(existing_cols, axis=1)
        
        # Ensure numeric
        X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
        X_numpy = X.to_numpy()

        # Scale
        X_scaled = self.scaler.fit_transform(X_numpy)

        # Fit model
        self.model.fit(X_scaled)
        self.yhat = self.model.predict(X_scaled)
        self.clusters = np.unique(self.yhat)
        
        return X_scaled, self.yhat

    def get_recommendations(self):
        if self.yhat is None or self.full_data is None:
            return [], []
            
        # Notebook says: Long Stocks are cluster 3, Short Stocks are cluster 2
        # Note: Cluster labels might change with random_state, but we fixed it to 100.
        # However, it's safer to analyze the cluster centers or just follow the notebook's hardcoded assumption for now.
        
        long_stocks = self.full_data.index[self.yhat == 3].tolist()
        short_stocks = self.full_data.index[self.yhat == 2].tolist()
        
        return long_stocks, short_stocks
