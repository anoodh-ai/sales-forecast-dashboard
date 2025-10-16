import pandas as pd
import matplotlib.pyplot as plt
import os

BASE = os.path.dirname(os.path.dirname(__file__))  # project root
DATA_IN = os.path.join(BASE, "dataset", "train.csv")
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

def load_and_clean(path):
    """Load and clean the dataset"""
    data = pd.read_csv(path)

    # Standardize column names (lowercase, underscores)
    data.columns = [c.strip().lower().replace(" ", "_") for c in data.columns]

    # Convert date columns to datetime (after renaming)
    data['order_date'] = pd.to_datetime(data['order_date'], errors='coerce')
    data['ship_date'] = pd.to_datetime(data['ship_date'], errors='coerce')

    # Ensure sales numeric
    data['sales'] = pd.to_numeric(data['sales'], errors='coerce')

    # Drop missing values in key columns
    data = data.dropna(subset=['order_date', 'sales'])
    return data

def aggregate_monthly(data):
    """Aggregate daily sales to monthly totals"""
    data['year_month'] = data['order_date'].dt.to_period('M').dt.to_timestamp()
    monthly_data = data.groupby('year_month')['sales'].sum().reset_index()
    monthly_data = monthly_data.sort_values('year_month')
    monthly_data = monthly_data.set_index('year_month')
    return monthly_data

def plot_series(series, out_path):
    """Plot monthly sales trend"""
    plt.figure(figsize=(12, 5))
    plt.plot(series.index, series['sales'], color='dodgerblue', linewidth=2)
    plt.title("Monthly Sales Trend", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


if __name__ == "__main__":
    df = load_and_clean(DATA_IN)
    monthly = aggregate_monthly(df)
    monthly.to_csv(os.path.join(OUT, "monthly_sales.csv"))
    plot_series(monthly, os.path.join(OUT, "monthly_sales.png"))
    print("✅ Saved monthly_sales.csv and monthly_sales.png in outputs/")