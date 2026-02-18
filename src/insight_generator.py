def generate_insights(best_model, rmse, stock_gap):

    insights = f"""
    Sales Forecasting Summary Report
    ---------------------------------
    Best Performing Model: {best_model}
    RMSE Achieved: {round(rmse, 2)}

    Inventory Planning Insight:
    Total Stock Adjustment Required: {round(stock_gap, 2)}

    Business Recommendation:
    - Use forecast-driven procurement planning
    - Maintain safety stock to avoid stockouts
    - Review promotions for demand spikes
    """

    with open("outputs/business_insights.txt", "w") as f:
        f.write(insights)

    print("Business insights generated.")
