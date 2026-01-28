import numpy as np
import polars as pl
import yfinance as yf
import requests


def get_safe_asset_rate():
    """Fetches the current risk-free rate from Banco de México API."""
    url = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/SF60633/datos/oportuno"
    headers = {"Bmx-Token": "62b01d6c49274ec8e4390ddba4b60d86a6ee19307542ada8e124825d66470cf2"}
    response = requests.get(url, headers=headers)
    data = response.json()
    tasa = data["bmx"]["series"][0]["datos"][0]["dato"]
    return float(tasa)


def market_data(start_date, end_date):
    """Fetches S&P 500 market data and calculates daily returns."""
    market_df = pl.DataFrame(yf.Ticker("^GSPC").history(start=start_date, end=end_date)["Close"].reset_index())
    market_df = market_df.with_columns(pl.col("Date").cast(pl.Date))
    market_df = market_df.with_columns([(pl.col("Close") / pl.col("Close").shift(1) - 1).alias("Market_Return")])
    return market_df

def get_stock_data(ticker, start_date, end_date):
    """Fetches stock data for a given ticker and calculates daily returns."""
    raw_data = yf.Ticker(ticker).history(start=start_date, end=end_date).reset_index()
    stock_df = pl.DataFrame(raw_data)
    stock_df = stock_df.select(["Date", "Open", "High", "Low", "Close", "Volume"])
    stock_df = stock_df.with_columns(pl.col("Date").cast(pl.Date))
    stock_df = stock_df.with_columns([(pl.col("Close") / pl.col("Close").shift(1) - 1).alias("Daily_Return")])
    return stock_df

def calculate_analytics(ticker, start_date, end_date):
    """Calculates Sharpe Ratio, Beta, and Volatility for a given stock ticker.
    Args:
        ticker (str): Stock ticker symbol.
        start_date (str): Start date in 'YYYY-MM-DD' format.
        end_date (str): End date in 'YYYY-MM-DD' format.
    Returns:
        tuple: Sharpe Ratio, Beta, Volatility
    """
    rf = get_safe_asset_rate()
    rf_daily = (rf / 100) / 365

    stock_df = get_stock_data(ticker, start_date, end_date)
    market_df = market_data(start_date, end_date)

    excess_return = stock_df["Daily_Return"].mean() - rf_daily
    volatility = stock_df["Daily_Return"].std()
    sharpe_ratio = excess_return / volatility * np.sqrt(252)

    combined = stock_df.join(market_df, on="Date", how="inner", suffix="_market")
    combined = combined.drop_nulls()
    stock_return = combined["Daily_Return"].to_numpy()
    market_return = combined["Market_Return"].to_numpy()

    cov_matrix = np.cov(stock_return, market_return)[0, 1]
    market_variance = np.var(market_return)
    beta = cov_matrix / market_variance
    return sharpe_ratio, beta, volatility

import polars as pl
import numpy as np

def prepare_model_data(df, n_lags=3):
    data = df.with_columns([
        # 1. Indicadores de Tendencia (Normalizados como distancia %)
        # En lugar de ver el precio, el modelo ve qué tan lejos está de su promedio
        (pl.col("Close") / pl.col("Close").rolling_mean(window_size=10) - 1).alias("Dist_SMA_10"),
        (pl.col("Close") / pl.col("Close").rolling_mean(window_size=50) - 1).alias("Dist_SMA_50"),
        
        # 2. Volatilidad y Riesgo
        (pl.col("Daily_Return").rolling_std(window_size=20) * np.sqrt(252)).alias("Rolling_Vol"),
        
        # 3. Rango Intradía Normalizado (Sustituye a tu 'Range')
        # Nos dice qué tan "ancha" fue la vela del día respecto al precio
        ((pl.col("High") - pl.col("Low")) / pl.col("Close")).alias("Intraday_Range"),

        # 4. Momentum y Fuerza
        pl.col("Daily_Return").rolling_sum(window_size=5).alias("Weekly_Momentum"),
        
        # 5. Overnight Gap (Sustituye a 'Open_Close_Diff')
        # ¿Cómo abrió hoy respecto al cierre de ayer? (en %)
        ((pl.col("Open") / pl.col("Close").shift(1)) - 1).alias("Overnight_Gap"),
        
        # 6. Calendario
        pl.col("Date").dt.weekday().alias("Day_of_Week"),

        # 7. Lags (Pasado inmediato)
        pl.col("Daily_Return").shift(1).alias("Lag_1"),
        pl.col("Daily_Return").shift(2).alias("Lag_2"),
        pl.col("Daily_Return").shift(3).alias("Lag_3"),

        # 8. TARGET (Lo que queremos predecir: Retorno de MAÑANA)
        pl.col("Daily_Return").shift(-1).alias("Target_Next_Return"),

    ]).drop_nulls() 

    # 9. Limpieza final: Eliminamos precios brutos y columnas de soporte
    # Un Random Forest no debe ver el "Close" bruto porque no sabe extrapolar a precios nuevos
    cols_to_drop = ["Date", "Open", "High", "Low", "Close", "Volume", "Daily_Return", "Cumulative_Stock_Return"]
    
    # Solo eliminamos si existen en el DF actual para evitar errores
    data = data.drop([c for c in cols_to_drop if c in data.columns])
    
    return data
    