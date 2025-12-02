# app.py
from flask import Flask, request, render_template_string
import pandas as pd
import plotly.graph_objs as go
import plotly.io as pio
from statsmodels.tsa.arima.model import ARIMA
import sqlite3
import json
from datetime import datetime, timedelta
from twelvedata import TDClient

app = Flask(__name__)
TD_API_KEY = '589c2808cf204dbe96e90dce42ff3eba'

# ───── Database Init ─────
def init_db():
    conn = sqlite3.connect("stock_cache.db")
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS stock_cache (
            symbol TEXT,
            market TEXT,
            fetched_at TEXT,
            data_json TEXT,
            PRIMARY KEY (symbol, market)
        )
    ''')
    conn.commit()
    conn.close()

# ───── Stock Fetcher ─────
def get_stock_data(symbol, market):
    conn = sqlite3.connect("stock_cache.db")
    c = conn.cursor()
    c.execute("SELECT data_json, fetched_at FROM stock_cache WHERE symbol=? AND market=?", (symbol, market))
    row = c.fetchone()
    now = datetime.now()

    # --- CACHE LOGIC UPDATE ---
    # Check if cache is older than 5 minutes (since we want LIVE data)
    if row:
        data_json, fetched_at = row
        fetched_time = datetime.strptime(fetched_at, '%Y-%m-%dT%H:%M:%S')
        age_seconds = (now - fetched_time).total_seconds()
        
        # If data is less than 300 seconds (5 mins) old, use cache
        if age_seconds < 300:
            conn.close()
            return json.loads(data_json)
    
    # --- FETCH LIVE DATA ---
    try:
        td = TDClient(apikey=TD_API_KEY)
        # Fetch 5-minute intervals for live updates
        df = td.time_series(
            symbol=symbol,
            interval="5min",
            outputsize=100  # Get last 100 candles (approx 1-2 days of trading)
        ).as_pandas()

        df.index = pd.to_datetime(df.index)
        df = df.sort_index(ascending=True)
        df.reset_index(inplace=True)
        df = df[['datetime', 'close']]
        df.columns = ['Date', 'Close']
        
        # Format date to include time for the chart
        df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')
        records = df.to_dict(orient='records')

        c.execute("REPLACE INTO stock_cache (symbol, market, fetched_at, data_json) VALUES (?, ?, ?, ?)",
                  (symbol, market, now.strftime('%Y-%m-%dT%H:%M:%S'), json.dumps(records)))
        conn.commit()
        conn.close()
        return records
    except Exception as e:
        print(f"Error fetching data: {e}") # Helpful for debugging
        conn.close()
        return []

# ───── Prediction ─────
def predict_up_down(data):
    df = pd.DataFrame(data)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df.sort_index(inplace=True)

    if 'Close' not in df or len(df) < 50:
        return "Not enough data", None

    try:
        close_prices = df['Close'].astype(float)
        model = ARIMA(close_prices, order=(5, 1, 0))
        model_fit = model.fit()
        forecast = model_fit.forecast(steps=1)
        current_price = close_prices.iloc[-1]
        predicted_price = forecast.iloc[0]

        if predicted_price > current_price:
            return "UP", predicted_price
        elif predicted_price < current_price:
            return "DOWN", predicted_price
        else:
            return "STAY THE SAME", predicted_price
    except Exception as e:
        return f"Error: {str(e)}", None

# ───── HTML Template ─────
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Stock Forecast</title>
    <style>
        body { font-family: Arial; padding: 20px; background-color: #f5f5f5; }
        h2, h3 { color: #222; }
        form { margin-bottom: 20px; }
        input, button, select { padding: 8px; margin: 8px 5px; }
        hr { margin: 40px 0; border: 1px solid #ccc; }
        .comparison-block { background: #fff; padding: 20px; margin-bottom: 30px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
    </style>
</head>
<body>
    <h2>📈 Stock Forecast Web App</h2>

    <form method="POST">
        <h3>🔮 Predict Stock Direction</h3>
        <input type="text" name="symbol" placeholder="Symbol (e.g., AAPL)" required>
        <input type="text" name="market" placeholder="Market (e.g., NASDAQ)" required>
        <button type="submit" name="action" value="predict">Predict</button>

        <hr>

        <h3>📊 Compare With 3 Other Stocks</h3>
        {% for i in range(3) %}
            <select name="compare{{i}}">
                <option value="">-- Select Symbol --</option>
                {% for s in ['GOOGL', 'MSFT', 'TSLA', 'AMZN', 'NFLX', 'IBM'] %}
                    <option value="{{s}}" {% if compares[i] == s %}selected{% endif %}>{{s}}</option>
                {% endfor %}
            </select>
        {% endfor %}
        <button type="submit" name="action" value="update">Update Comparison</button>
    </form>

    {% if prediction %}
        <div class="comparison-block">
            <h3>Prediction: {{ prediction }}</h3>
            <h4>Predicted Close Price: ${{ predicted_price }}</h4>
            {{ plot_html|safe }}
        </div>
    {% endif %}

    {% for comp in comparisons %}
        <div class="comparison-block">
            <h4>{{ comp.symbol }} - Latest Close: ${{ comp.latest }}</h4>
            {{ comp.plot|safe }}
        </div>
    {% endfor %}
</body>
</html>
'''

# ───── Flask Route ─────
@app.route("/", methods=["GET", "POST"])
def home():
    prediction, predicted_price, plot_html = None, None, None
    comparisons = []
    compares = ["", "", ""]

    if request.method == "POST":
        action = request.form.get("action")
        symbol = request.form.get("symbol", "").upper()
        market = request.form.get("market", "").upper()
        compares = [request.form.get(f"compare{i}", "") for i in range(3)]

        if action == "predict" and symbol and market:
            data = get_stock_data(symbol, market)
            if data:
                prediction, predicted_price = predict_up_down(data)
                df = pd.DataFrame(data)
                df['Date'] = pd.to_datetime(df['Date'])
                fig = go.Figure(data=[go.Scatter(x=df['Date'], y=df['Close'], mode='lines+markers', name='Close Price')])
                fig.update_layout(title=f'{symbol} Close Price', xaxis_title='Date', yaxis_title='Close Price')
                plot_html = pio.to_html(fig, full_html=False)

        # Always render comparison (either predict or update)
        for comp_symbol in compares:
            if comp_symbol:
                comp_data = get_stock_data(comp_symbol, market)
                if comp_data and len(comp_data) >= 5:
                    comp_df = pd.DataFrame(comp_data)
                    comp_df['Date'] = pd.to_datetime(comp_df['Date'])
                    comp_df['Close'] = comp_df['Close'].astype(float)
                    latest_price = round(comp_df['Close'].iloc[-1], 2)
                    comp_df['Open'] = comp_df['Close'] + 1
                    comp_df['High'] = comp_df['Close'] + 2
                    comp_df['Low'] = comp_df['Close'] - 2

                    fig2 = go.Figure(data=[go.Candlestick(
                        x=comp_df['Date'],
                        open=comp_df['Open'],
                        high=comp_df['High'],
                        low=comp_df['Low'],
                        close=comp_df['Close'],
                        name=comp_symbol
                    )])
                    fig2.update_layout(title=f'{comp_symbol} Candlestick Chart', xaxis_title='Date', yaxis_title='Price')
                    comp_plot = pio.to_html(fig2, full_html=False)

                    comparisons.append({
                        "symbol": comp_symbol,
                        "latest": latest_price,
                        "plot": comp_plot
                    })
                else:
                    comparisons.append({"symbol": comp_symbol, "latest": "N/A", "plot": "<p>Data not available</p>"})

    return render_template_string(HTML_TEMPLATE,
                                  prediction=prediction,
                                  predicted_price=round(predicted_price, 2) if predicted_price else None,
                                  plot_html=plot_html,
                                  comparisons=comparisons,
                                  compares=compares)

# ───── Run App ─────
if __name__ == "__main__":
    init_db()
    app.run(debug=True)