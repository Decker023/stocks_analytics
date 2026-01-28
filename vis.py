import plotly.graph_objects as go
import analytics 
import polars as pl
import datetime

pl.Config.set_tbl_cols(-1)       # -1 significa "todas las columnas"
pl.Config.set_tbl_rows(10)       # Número de filas a mostrar
pl.Config.set_fmt_str_lengths(50) # Longitud máxima de caracteres por celda

#Fecha actual 
end_date =  datetime.date.today().strftime("%Y-%m-%d")
#Fecha hace 5 años
start_date = (datetime.date.today() - datetime.timedelta(days=5*365)).strftime("%Y-%m-%d")
#Ticker de la acción a analizar
stock="REP.MC"
data_market = analytics.market_data(start_date, end_date)
data_stock = analytics.get_stock_data(stock, start_date, end_date)

#Retorno acumulado del mercado
data_market = data_market.with_columns(
    [(1 + pl.col("Market_Return")).cum_prod().alias("Cumulative_Market_Return")]
)

#Retorno acumulado de la acción
data_stock = data_stock.with_columns(
    [(1 + pl.col("Daily_Return")).cum_prod().alias("Cumulative_Stock_Return")]
)

#VS mercado
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=data_market["Date"].to_list(),
        y=data_market["Cumulative_Market_Return"].to_list(),
        mode="lines",
        name="S&P 500 Cumulative Return",
    )
)
fig.add_trace(
    go.Scatter(
        x=data_stock["Date"].to_list(),
        y=data_stock["Cumulative_Stock_Return"].to_list(),
        mode="lines",       
        name=f"{stock} Cumulative Return",
    )
)
fig.update_layout(
    title=f"Cumulative Returns: {stock} vs S&P 500",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
)

#Drawdown de la acción
data_stock = data_stock.with_columns(
    [
        ((pl.col("Cumulative_Stock_Return") / pl.col("Cumulative_Stock_Return").cum_max()) - 1)
        .alias("Drawdown")
    ]
)
fig2 = go.Figure()
fig2.add_trace(
    go.Scatter(
        x=data_stock["Date"].to_list(),
        y=data_stock["Drawdown"].to_list(),
        mode="lines",
        name=f"{stock} Drawdown",
    )
)
fig2.update_layout(
    title=f"Drawdown: {stock}",
    xaxis_title="Date",
    yaxis_title="Drawdown",
)
sharpe_ratio, beta, volatility = analytics.calculate_analytics(stock, start_date, end_date)
print(f"Sharpe Ratio: {sharpe_ratio}")
print(f"Beta: {beta}")
print(f"Volatility: {volatility}")
data=analytics.prepare_model_data(data_stock, n_lags=5)
print(data.head())
#fig.show()
#fig2.show()