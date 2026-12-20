"""Intellipaat capstone | Walmart weekly sales and inventory planning

Run in VS Code on Windows
1. Open the folder containing this file and Walmart DataSet.csv.
2. Use Python: Select Interpreter to choose the project's .venv.
3. Click Run Python File, or run the following in the project terminal:
    .venv/Scripts/python.exe Walmart_Sales.py

On a new computer with uv installed, use: uv run Walmart_Sales.py
The script saves tables and charts in Walmart_Results. Rerunning replaces them.
"""

# 1. Load the data and check its quality
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save charts as PNG files without opening pop-up windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Use the script's folder even when VS Code starts in a different directory.
folder = Path(__file__).resolve().parent
csv_file = folder / "Walmart DataSet.csv"
if not csv_file.is_file():
    raise SystemExit(f"Missing file: {csv_file}\nPlace the CSV beside this Python script.")

output = folder / "Walmart_Results"
output.mkdir(exist_ok=True)

print("Reading", csv_file)
df = pd.read_csv(csv_file)
df.columns = df.columns.str.strip()
df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
print("Original shape:", df.shape)
print(df.head().to_string(index=False))
print("\nMissing values per column:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().sort_values(["Store", "Date"]).reset_index(drop=True)

# Sales and store identifiers are essential. Never invent a target for testing.
if df[["Store", "Date", "Weekly_Sales"]].isna().any().any():
    raise ValueError("Check missing store IDs, dates or sales before forecasting.")
if df.duplicated(["Store", "Date"]).any():
    raise ValueError("There are conflicting sales records for the same store and date.")

# If a measurement is missing, use the last known value for that store.
factors = ["Unemployment", "Temperature", "CPI", "Fuel_Price"]
df[factors] = df.groupby("Store")[factors].ffill()
if df.isna().any().any():
    raise ValueError("Review unresolved missing values, including holiday flags.")

# Each row is now a Friday and each column is a store.
sales = df.pivot(index="Date", columns="Store", values="Weekly_Sales").sort_index()
fridays = pd.date_range(sales.index.min(), sales.index.max(), freq="W-FRI")
if not sales.index.equals(fridays) or sales.isna().any().any():
    raise ValueError("Each store needs one observation for every Friday.")

print(f"\n{sales.shape[1]} stores, {len(sales)} weeks per store")
print("Period:", sales.index.min().date(), "to", sales.index.max().date())
columns = ["Weekly_Sales"] + factors
print("\nSummary statistics:\n", df[columns].describe().round(2).T)


def save_chart(filename):
    """Save a chart in the results folder and free its memory."""
    plt.tight_layout()
    plt.savefig(output / filename, dpi=150, bbox_inches="tight")
    plt.close()


# 2. Outliers and exploratory analysis
# Flag values beyond 1.5 times the interquartile range (IQR).
# Keep unusual observations because shopping peaks can be real demand.
q1 = df[columns].quantile(0.25)
q3 = df[columns].quantile(0.75)
iqr = q3 - q1
unusual = (df[columns] < q1 - 1.5 * iqr) | (df[columns] > q3 + 1.5 * iqr)
print("\nOutliers by column (retained):\n", unusual.sum())
print("Dates with the most unusual sales observations:")
print(df.loc[unusual["Weekly_Sales"], "Date"].value_counts().head())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(df["Weekly_Sales"] / 1e6, bins=35, color="steelblue")
axes[0].set(title="Weekly sales distribution", xlabel="Sales ($ millions)", ylabel="Store-weeks")
axes[1].boxplot([df.loc[df.Holiday_Flag == flag, "Weekly_Sales"] / 1e6 for flag in [0, 1]])
axes[1].set_xticks([1, 2], ["Regular", "Holiday"])
axes[1].set(title="Sales by week type", ylabel="Weekly sales ($ millions)")
save_chart("01_sales_distribution.png")

# 3. Business questions A, C and D: unemployment, temperature and CPI
# Pearson correlation ranges from -1 to +1. A negative value means the
# variables tend to move in opposite directions. It cannot prove causation.
print("\nOverall correlations with weekly sales:")
overall = df[factors + ["Holiday_Flag"]].corrwith(df["Weekly_Sales"])
print(overall.round(3))

relationships = pd.DataFrame(index=sales.columns)
for factor in factors:
    values = df.pivot(index="Date", columns="Store", values=factor)
    relationships[factor] = sales.corrwith(values)

# Compare each store with itself. High unemployment means the top quarter
# of that store's rates, including all weeks tied at the threshold.
cutoff = df.groupby("Store")["Unemployment"].transform("quantile", 0.75)
high = df["Unemployment"] >= cutoff
high_sales = df[high].groupby("Store")["Weekly_Sales"].mean()
other_sales = df[~high].groupby("Store")["Weekly_Sales"].mean()
relationships["High_Unemployment_Avg"] = high_sales
relationships["Other_Weeks_Avg"] = other_sales
relationships["Sales_Gap_USD"] = high_sales - other_sales
relationships["Sales_Gap_Pct"] = 100 * (high_sales - other_sales) / other_sales
relationships.to_csv(output / "store_relationships.csv", float_format="%.4f")

print("\nA. Strongest negative unemployment correlations:")
print(relationships["Unemployment"].nsmallest(5).round(3))
print("Largest dollar drops during high-unemployment weeks:")
print(relationships.nsmallest(5, "Sales_Gap_USD")[
    ["Unemployment", "Sales_Gap_USD", "Sales_Gap_Pct"]].round(3))
print("Correlation measures consistency of movement. The dollar gap measures size.")
print(f"Sales fell most on average at Store {relationships['Sales_Gap_USD'].idxmin()} "
      "when comparing high-unemployment weeks with other weeks.")

print("\nC and D. Temperature and consumer price index (CPI)")
for factor in ["Temperature", "CPI"]:
    r = relationships[factor]
    print(f"{factor}: overall correlation {overall[factor]:.3f}, "
          f"lowest at Store {r.idxmin()} ({r.min():.3f}), "
          f"highest at Store {r.idxmax()} ({r.max():.3f}).")
print("Both relationships are weak overall, but their direction varies by store.")
print("These associations can reflect seasonal patterns and trends over time.")

fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
for ax, factor in zip(axes, ["Unemployment", "Temperature", "CPI"]):
    r = relationships[factor]
    ax.bar(r.index, r, color=np.where(r < 0, "indianred", "steelblue"))
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(ylim=(-1, 1), ylabel="Correlation", title=f"{factor} and weekly sales")
axes[-1].set_xticks(sales.columns)
axes[-1].set_xlabel("Store number")
save_chart("02_store_correlations.png")

# 4. Question B: when do sales peak?
# Use averages because the first and last calendar years are incomplete.
monthly = df.groupby(df["Date"].dt.month)["Weekly_Sales"].mean()
weekly = df.groupby(df["Date"].dt.isocalendar().week)["Weekly_Sales"].mean()
holiday = df.groupby("Holiday_Flag")["Weekly_Sales"].mean()
print("\nB. Top months by average weekly sales:\n", monthly.nlargest(3).round(2))
print("Peak weeks of the year:\n", weekly.nlargest(3).round(2))
print(f"Flagged holiday weeks average {100 * (holiday[1] / holiday[0] - 1):+.1f}% "
      "versus regular weeks.")
print("The late-November and December peaks coincide with Black Friday and "
      "pre-Christmas shopping. The holiday flag alone misses some busy weeks.")

fig, axes = plt.subplots(2, 1, figsize=(11, 7))
axes[0].plot(sales.index, sales.sum(axis=1) / 1e6, color="steelblue")
axes[0].set(title="Weekly sales across all stores", ylabel="Total ($ millions)")
axes[1].bar(monthly.index, monthly / 1e6, color="teal")
axes[1].set_xticks(range(1, 13), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
axes[1].set(title="Seasonality", ylabel="Average per store-week ($ millions)")
save_chart("03_seasonality.png")

# 5. Questions E and F: rank stores and measure the gap
ranking = df.groupby("Store")["Weekly_Sales"].agg(["sum", "mean"])
ranking.columns = ["Total_Sales", "Average_Weekly_Sales"]
ranking = ranking.sort_values("Total_Sales", ascending=False)
ranking.insert(0, "Rank", range(1, len(ranking) + 1))
ranking.to_csv(output / "store_ranking.csv", float_format="%.2f")
best, worst = ranking.index[0], ranking.index[-1]
gap = ranking.loc[best, "Total_Sales"] - ranking.loc[worst, "Total_Sales"]
percent = 100 * gap / ranking.loc[worst, "Total_Sales"]
print("\nE. Top five stores:\n", ranking.head().round(2))
print(f"F. Store {best} sold ${gap:,.2f} more than Store {worst}, the lowest "
      f"performer ({percent:.1f}% more, or ${gap / len(sales):,.2f} per week).")
print(f"Store {best} outsold Store {worst} in "
      f"{(sales[best] > sales[worst]).sum()} of {len(sales)} weeks.")

plt.figure(figsize=(13, 4))
(ranking["Total_Sales"] / 1e6).plot.bar(color="steelblue")
plt.title("Historical sales by store, highest to lowest")
plt.ylabel("Total sales ($ millions)")
save_chart("04_store_ranking.png")

# 6. Forecasting methods
# A 12-week forecast must use only information available at the start.
# We avoid guessing future weather, unemployment, fuel prices or CPI.
weeks = 12


def forecast(history, method):
    """Return 12 future Fridays (rows) for all stores (columns)."""
    dates = pd.date_range(history.index[-1] + pd.Timedelta(weeks=1),
                          periods=weeks, freq="W-FRI")
    predictions = pd.DataFrame(index=dates, columns=history.columns, dtype=float)

    if method == "Seasonal baseline":
        # Repeat sales from 52 weeks earlier, preserving annual shopping peaks.
        predictions.iloc[:, :] = history.iloc[-52:-52 + weeks].to_numpy()

    elif method == "Holt-Winters":
        # Fit one model per store with a trend and an annual seasonal pattern.
        for store in history.columns:
            series = history[store].asfreq("W-FRI")
            model = ExponentialSmoothing(
                series, trend="add", damped_trend=True, seasonal="add",
                seasonal_periods=52, initialization_method="heuristic"
            )
            predictions[store] = model.fit().forecast(weeks)

    elif method == "Random Forest":
        # Append empty future rows before making features. Even for week 12,
        # a lag of 12 weeks points to a known sale. No test sales are used.
        rows = []
        for store in history.columns:
            values = pd.concat([history[store], predictions[store]])
            data = pd.DataFrame({"Sales": values})
            data["Store"] = store
            data["Date"] = data.index
            data["Week"] = data.index.isocalendar().week.astype(int)
            data["Last_Year"] = values.shift(52)
            data["Lag_12"] = values.shift(weeks)
            data["Four_Week_Avg"] = values.shift(weeks).rolling(4).mean()
            rows.append(data)

        features = ["Week", "Last_Year", "Lag_12", "Four_Week_Avg"]
        table = pd.concat(rows, ignore_index=True).dropna(subset=features)
        train = table[table["Sales"].notna()]
        future = table[table["Sales"].isna()].copy()
        # Past sales capture store size without treating store IDs as quantities.
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42)
        model.fit(train[features], train["Sales"])
        future["Prediction"] = model.predict(future[features])
        predictions = future.pivot(index="Date", columns="Store", values="Prediction")

    if not predictions.index.equals(dates) or not predictions.columns.equals(history.columns):
        raise ValueError(f"Unexpected dates or stores for {method}")
    if not np.isfinite(predictions.to_numpy()).all():
        raise ValueError(f"Missing or invalid predictions for {method}")
    return predictions.clip(lower=0)


def evaluate(actual, predicted):
    """Calculate three error measures per store. Lower values are better."""
    error = actual - predicted
    scores = pd.DataFrame(index=actual.columns)
    scores["MAE_USD"] = error.abs().mean()
    scores["RMSE_USD"] = np.sqrt((error ** 2).mean())
    scores["MAPE_Pct"] = 100 * (error / actual.replace(0, np.nan)).abs().mean()
    return scores


# 7. Compare models in time order and test the winner on unseen weeks
# First 119 weeks: training. Next 12: choose a method. Last 12: final test.
# Mean absolute percentage error (MAPE) gives each store equal weight.
training = sales.iloc[:-2 * weeks]
validation = sales.iloc[-2 * weeks:-weeks]
test = sales.iloc[-weeks:]
results = {}
for method in ["Seasonal baseline", "Holt-Winters", "Random Forest"]:
    print("Validating", method, "...", flush=True)
    predicted = forecast(training, method)
    results[method] = evaluate(validation, predicted).mean()

comparison = pd.DataFrame(results).T.sort_values("MAPE_Pct")
comparison.index.name = "Model"
comparison.to_csv(output / "model_comparison.csv", float_format="%.4f")
winner = comparison.index[0]
print("\nValidation errors averaged across stores:\n", comparison.round(2))
print("Selected model:", winner)

# Refit with the validation weeks included, then predict the full test period.
test_prediction = forecast(sales.iloc[:-weeks], winner)
test_scores = evaluate(test, test_prediction)
test_scores.to_csv(output / "test_errors_by_store.csv", float_format="%.4f")
print("\nFinal 12-week test errors averaged across stores:\n", test_scores.mean().round(2))
print("The test period ends in October, so it does not measure Christmas accuracy.")

# 8. Use all available history to forecast the next 12 weeks
print("\nForecasting the next 12 weeks for all stores...", flush=True)
future_sales = forecast(sales, winner)
forecast_table = future_sales.rename_axis("Date").reset_index().melt(
    id_vars="Date", var_name="Store", value_name="Forecast_Weekly_Sales"
)
forecast_table = forecast_table.sort_values(["Store", "Date"])
forecast_table["Model"] = winner
forecast_table.to_csv(output / "forecast_12_weeks.csv", index=False, float_format="%.2f")
totals = future_sales.sum().sort_values(ascending=False)
totals.to_csv(output / "forecast_by_store.csv", header=["Forecast_Total_USD"], float_format="%.2f")
print(f"\n{len(forecast_table)} forecasts from {future_sales.index[0].date()} "
      f"to {future_sales.index[-1].date()}")
print("Highest forecast sales over the next 12 weeks:\n", totals.head().round(2))
print("Use the forecast to prioritize store replenishment. Product quantities "
      "also require item-level demand, prices and stock on hand.")

fig, axes = plt.subplots(2, 1, figsize=(11, 7))
axes[0].plot(test.index, test.sum(axis=1) / 1e6, "o-", label="Actual")
axes[0].plot(test.index, test_prediction.sum(axis=1) / 1e6, "o--", label="Predicted")
axes[0].set(title=f"12-week test across all stores | {winner}", ylabel="Sales ($ millions)")
axes[0].legend()
for store in totals.head(5).index:
    axes[1].plot(future_sales.index, future_sales[store] / 1e6, "o-", label=f"Store {store}")
axes[1].set(title="Five stores with the highest forecast totals", ylabel="Sales ($ millions)")
axes[1].legend(ncol=5, fontsize=9)
save_chart("05_forecast.png")
print("\nAnalysis complete. Results saved in:", output)
print("Open forecast_12_weeks.csv for the weekly predictions.")