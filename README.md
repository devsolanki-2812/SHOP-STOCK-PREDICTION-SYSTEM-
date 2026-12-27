# Shop Stock Prediction System

A small web app that predicts how many units of an item a shop will sell in a day and suggests how many to reorder.

## Features

- Predicts daily sales for Bread, Milk, Rice and Soap
- Takes the day of the week, holidays and discounts into account
- Suggests a reorder quantity with a 20% safety margin
- Compares Linear Regression and Random Forest, and uses the one with the lower error
- Runs in your browser using Python's built-in `http.server`

## Getting started

You need Python 3 and pip.

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install -r requirements.txt
python app.py
```

Then open http://localhost:8000 in your browser. Press `Ctrl+C` to stop the server.

## Usage

Choose the item, day, holiday and discount settings, enter the units currently in stock, and click **Predict**.

| Item | Day | Holiday | Discount | In stock | Expected sales | Reorder |
|---|---|---|---|---|---|---|
| Bread | Wednesday | No | No | 10 | 28 | 25 |
| Milk | Saturday | Yes | Yes | 20 | 77 | 73 |

## How it works

1. Item and day are converted into 0/1 columns, alongside the holiday and discount flags.
2. The data is split 80/20 into training and test sets (`random_state=42`).
3. Both models are trained and compared using mean absolute error (MAE).
4. The reorder quantity is calculated from the predicted sales:

```
reorder = max(0, ceil(predicted_sales × 1.2) − current_stock)
```

The models are trained each time the app starts.

## Results

| Model | MAE (units) |
|---|---|
| Linear Regression | 4.69 |
| **Random Forest** | **4.47** |

Exact values may differ slightly with other library versions.

## Dataset

`sales_data.csv` contains 1,500 **synthetic** records generated for this project. It is not real shop data.

| Column | Description |
|---|---|
| `item` | Bread, Milk, Rice or Soap |
| `day_of_week` | 0 (Monday) to 6 (Sunday) |
| `holiday` | 1 if a holiday, otherwise 0 |
| `discount` | 1 if a discount is running, otherwise 0 |
| `units_sold` | Units sold that day (the value being predicted) |

## Project structure

```
├── app.py            # Model training and web interface
├── sales_data.csv    # Synthetic sales data
├── requirements.txt  # Python dependencies
└── README.md
```

## Limitations

- Results on synthetic data do not show real-world accuracy.
- Weather, price changes and seasons are not included.
- The server is meant for local use only.
