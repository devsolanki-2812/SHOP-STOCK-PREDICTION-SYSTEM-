"""Shop Stock Prediction System. Run: python app.py"""
from http.server import BaseHTTPRequestHandler, HTTPServer
from math import ceil
from pathlib import Path
from urllib.parse import parse_qs

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

ITEMS = ["Bread", "Milk", "Rice", "Soap"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SAFETY = 1.2  # keep 20% extra stock


def features(df):
    # Turn item and day names into 0/1 columns
    out = df[["holiday", "discount"]].copy()
    for name in ITEMS:
        out[name] = (df["item"] == name).astype(int)
    for number, day in enumerate(DAYS):
        out[day] = (df["day_of_week"] == number).astype(int)
    return out


data = pd.read_csv(Path(__file__).with_name("sales_data.csv"))
X_train, X_test, y_train, y_test = train_test_split(
    features(data), data["units_sold"], test_size=0.2, random_state=42)

results = {}
for label, model in [("Linear Regression", LinearRegression()),
                     ("Random Forest", RandomForestRegressor(min_samples_leaf=5, random_state=42))]:
    error = mean_absolute_error(y_test, model.fit(X_train, y_train).predict(X_test))
    results[label] = (error, model)
BEST = min(results, key=lambda k: results[k][0])


def predict(item, day, holiday, discount, stock):
    row = pd.DataFrame([dict(item=item, day_of_week=day, holiday=holiday, discount=discount)])
    sales = max(0.0, float(results[BEST][1].predict(features(row))[0]))
    return round(sales), max(0, ceil(sales * SAFETY) - stock)


def options(choices, selected):
    return "".join(f"<option value='{v}'{' selected' if str(v) == selected else ''}>{t}</option>"
                   for v, t in choices)


def page(form):
    item = form.get("item", "Bread")
    day, holiday = form.get("day", "0"), form.get("holiday", "0")
    discount, stock = form.get("discount", "0"), form.get("stock", "10")
    message = ""
    if form:
        try:
            day_value = int(day)
            holiday_value = int(holiday)
            discount_value = int(discount)
            stock_value = int(stock)
            if (item not in ITEMS or day_value not in range(7)
                    or holiday_value not in (0, 1) or discount_value not in (0, 1)
                    or stock_value < 0):
                raise ValueError
            sales, order = predict(item, day_value, holiday_value,
                                   discount_value, stock_value)
            message = (f"<div class='result'>Expected sales of {item}: <b>{sales} units</b><br>"
                       f"Reorder: <b>{order} units</b></div>")
        except (TypeError, ValueError):
            message = "<div class='result'>Please check the values entered.</div>"
    stock = str(stock) if str(stock).isdigit() else "0"
    yes_no = [(0, "No"), (1, "Yes")]
    rows = "".join(f"<tr><td>{k}</td><td>{v[0]:.2f}</td></tr>" for k, v in results.items())
    return f"""<!doctype html><meta charset='utf-8'><title>Shop Stock Predictor</title>
<style>body{{font-family:sans-serif;max-width:560px;margin:24px auto;padding:0 16px}}
label{{display:block;margin:10px 0}}input,select{{display:block;width:100%;padding:8px;box-sizing:border-box}}
button{{padding:10px 20px}}.result{{background:#e8f1ff;padding:14px;margin:16px 0;font-size:18px}}
td,th{{border:1px solid #ccc;padding:6px 12px}}table{{border-collapse:collapse}}</style>
<h1>Shop Stock Predictor</h1><form method='post'>
<label>Item<select name='item'>{options([(i, i) for i in ITEMS], item)}</select></label>
<label>Day<select name='day'>{options(list(enumerate(DAYS)), day)}</select></label>
<label>Holiday?<select name='holiday'>{options(yes_no, holiday)}</select></label>
<label>Discount running?<select name='discount'>{options(yes_no, discount)}</select></label>
<label>Units in stock now<input type='number' name='stock' min='0' value='{stock}' required></label>
<button>Predict</button></form>{message}
<h3>Model comparison (test data)</h3><table><tr><th>Model</th><th>MAE (units)</th></tr>{rows}</table>
<p>Model in use: {BEST}</p>"""


class Handler(BaseHTTPRequestHandler):
    def send_page(self, form):
        body = page(form).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send_page({})

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        self.send_page({k: v[0] for k, v in parse_qs(raw, keep_blank_values=True).items()})


if __name__ == "__main__":
    print("Open http://localhost:8000 in your browser (Ctrl+C to stop)")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
