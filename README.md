# Walmart sales analysis and 12-week forecast

Which stores need the most replenishment ahead of the holiday season, and where should planners double-check the forecast? I used **Python** to compare three forecasting methods across 45 stores and built a **Power BI** report to explore store performance, seasonal demand and forecast errors.

[Download the Power BI report](./Walmart_Dashboard.pbix) · [View the Python analysis](./Walmart_Sales.py) · [Explore all 540 forecasts](./Walmart_Results/forecast_12_weeks.csv)

![Power BI sales overview with weekly sales, leading stores, monthly seasonality and holiday comparisons](./Dashboard_Screenshots/01_sales_overview.png)

| Historical sales | 12-week forecast | Change from 52 weeks earlier | Mean test error (MAPE) |
| ---: | ---: | ---: | ---: |
| $6.74 billion | $638.08 million | +1.72% | 4.06% |

The forecast covers **November 2, 2012 through January 18, 2013**, the 12 Fridays immediately after the dataset ends. All amounts are in US dollars.

## What the analysis showed

- **Plan for the week before Christmas.** The highest sales weeks in both 2010 and 2011 fell just before Christmas. The model projects a peak of **$81.99 million** for the week ending December 21, 2012. Across the full history, flagged holiday weeks averaged 7.84% more sales per store than regular weeks.
- **Prioritize stores by demand.** Store 20 generated $301.40 million in historical sales, compared with $37.16 million at Store 33. Store 20 also leads the [12-week store forecast](./Walmart_Results/forecast_by_store.csv) at $29.67 million.
- **Look at local conditions.** Store 4 averaged $152,588 less in weeks when local unemployment was in its highest quartile. Temperature and consumer price index correlations also varied by store. The [store comparisons](./Walmart_Results/store_relationships.csv) describe associations and cannot establish cause.
- **Review the largest misses.** Store 35 had the highest percentage error at 16.52%. Store 14 had the largest average dollar error at $239,622 per week. Those stores warrant a closer look before allocating inventory.

## Explore the Power BI report

Download the [PBIX file](./Walmart_Dashboard.pbix) and open it in Power BI Desktop. The report contains a snapshot of the data, so it opens independently of the Python environment. Select a store on each page to explore its results. The model comparison on the accuracy page always covers all stores.

<details>
<summary><strong>Store performance</strong> · Compare sales, economic indicators and weekly sales gaps</summary>

![Store performance report with store-level sales, correlations and sales gaps during high unemployment](./Dashboard_Screenshots/02_store_performance.png)

</details>

<details>
<summary><strong>Demand forecast</strong> · Compare each forecast Friday with sales 52 weeks earlier</summary>

![Demand forecast report comparing projected revenue with prior-year sales and ranking stores by forecast sales](./Dashboard_Screenshots/03_demand_forecast.png)

</details>

<details>
<summary><strong>Forecast accuracy</strong> · Find the stores with the largest prediction errors</summary>

![Forecast accuracy report with actual and predicted sales, individual store errors and model validation results](./Dashboard_Screenshots/04_forecast_accuracy.png)

</details>

### How the model works

The Power BI model uses six tables, four relationships and 32 DAX measures. A shared `Stores` table filters sales, forecasts and backtest results. The `Weeks` table organizes historical sales by year, quarter, month and Friday. The separate `Validation` table keeps the three candidate models comparable when a viewer selects a store.

For example, this DAX measure calculates each store-week's absolute percentage error before averaging. A large overprediction at one store cannot cancel out an underprediction at another.

```dax
MAPE =
AVERAGEX(
    'Backtest',
    DIVIDE(
        ABS('Backtest'[Estimate] - 'Backtest'[Observed]),
        'Backtest'[Observed]
    )
)
```

## Forecasting and evaluation

The Intellipaat dataset contains 6,435 weekly observations across 45 stores from February 5, 2010 through October 26, 2012. Each store has 143 consecutive Fridays. I checked for missing values, duplicate store-week records and outliers. I retained unusually high sales because holiday peaks matter for inventory planning.

I kept the observations in time order. Each model trained on the first 119 weeks and predicted the next 12 weeks without using sales from those weeks. I selected the method with the lowest mean absolute percentage error (MAPE) across stores.

| Validation results · May 18 – August 3, 2012 | MAE | RMSE | MAPE |
| --- | ---: | ---: | ---: |
| **Holt-Winters** | **$39,935** | **$49,058** | **3.84%** |
| Random Forest | $49,092 | $59,528 | 4.56% |
| Seasonal baseline | $55,019 | $65,829 | 5.63% |

The baseline repeats sales from 52 weeks earlier. Random Forest uses week of year, lagged sales and a rolling average. Holt-Winters fits a damped trend and a 52-week seasonal pattern separately for each store.

I refit Holt-Winters on 131 weeks and tested it on **August 10 – October 26, 2012**. Across stores, mean absolute error (MAE) averaged **$41,516**, root mean squared error (RMSE) averaged **$50,944**, and MAPE averaged **4.06%**. I then refit the model on all 143 weeks to produce the final forecast.

**Limitations.** The test period excludes the November and December shopping peaks. A holiday backtest would help assess the peak-season forecast. Converting revenue projections into order quantities also requires item prices, product mix and inventory on hand.

[Model comparison](./Walmart_Results/model_comparison.csv) · [Test errors by store](./Walmart_Results/test_errors_by_store.csv) · [Historical rankings](./Walmart_Results/store_ranking.csv)

## Reproduce the analysis

Use Python 3.11 and place the Intellipaat file `Walmart DataSet.csv` beside `Walmart_Sales.py`. Open the repository folder in VS Code, then run these commands in a Windows PowerShell terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\Walmart_Sales.py
```

The script writes six CSV tables and five PNG charts to [Walmart_Results](./Walmart_Results/). Rerunning it replaces those outputs. The Power BI report and [screenshots](./Dashboard_Screenshots/) are separate snapshots and do not update automatically.

## Data source

This portfolio project uses the Walmart weekly sales dataset supplied by Intellipaat for its retail capstone. The forecasts are estimates from the historical data. Actual sales after October 26, 2012 were unavailable for comparison.
