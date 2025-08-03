# [D-Mart Grocery Sales Analytics & Forecasting](https://ltqapcfmatgt2.mocha.app/)  -  [Potfolio](https://vimalsrinivasan.netlify.app/) - 



## Overview

This project offers a deep dive into D-Mart's historical grocery sales data (2013-2018), providing key business insights and developing a highly accurate machine learning model for future sales forecasting. It showcases an end-to-end data science lifecycle, from meticulous data preparation to advanced predictive modeling.

## Project Goal

The primary goal was to address D-Mart's need for deeper operational visibility and a reliable method to forecast future sales. This aimed to optimize various aspects of the business, including inventory management, staffing levels, and targeted marketing strategies, by moving beyond historical reporting to proactive future planning.

## Key Features & Technologies

* **Comprehensive Data Analysis:** In-depth exploration of sales trends, profitability, and geographical performance.
* **Advanced Feature Engineering:** Creation of highly predictive features from raw data.
* **High-Accuracy Sales Forecasting Model:** Development of a robust machine learning model capable of explaining a significant portion of sales variance.
* **Actionable Business Insights:** Identification of specific opportunities for profit optimization and strategic growth.
* **Tech Stack:**
    * **Programming Language:** Python
    * **Data Manipulation:** Pandas, NumPy
    * **Data Visualization:** Matplotlib, Seaborn
    * **Machine Learning:** scikit-learn (GradientBoostingRegressor, RandomForestRegressor, sklearn.metrics for evaluation)
    * **Development Environment:** Jupyter Notebook/Python scripts

## Project Stages & Methodology

The project followed a structured data science methodology to ensure robust results and actionable insights.

### Stage 1: Data Preprocessing & Cleaning

* **Objective:** Prepare raw data for analysis by ensuring quality and consistency.
* **Key Activities:** Loading the dataset, converting `Order Date` to datetime format, checking for and handling any missing values or duplicate records.
* **Outcome:** A clean and correctly formatted dataset, ready for in-depth analysis.
* **Challenges & Learnings:** Ensured date type consistency which is vital for time-series analysis. Fortunately, the dataset was largely clean, minimizing complex imputation needs.

### Stage 2: Exploratory Data Analysis (EDA)

* **Objective:** Understand data characteristics, distributions, and relationships to uncover initial business insights.
* **Key Activities:** Calculating descriptive statistics, performing univariate analysis (histograms for numerical, bar charts for categorical data), and conducting bivariate/multivariate analysis (scatter plots, box plots, aggregated bar charts, time series line plots).
* **Outcome:** Identified top-performing products/regions, observed sales growth and seasonality, and flagged initial anomalies (e.g., Kanyakumari's profit margin).

### Stage 3: Feature Engineering

* **Objective:** Enhance the dataset with new, informative variables and optimize it for machine learning models.
* **Key Activities:**
    * Extracting `Order Year`, `Order Month`, `Order DayofWeek`, `Order Quarter`.
    * Calculating `Profit Margin` and `Discounted Sales`.
    * Creating cyclical features (`Month_sin`, `Month_cos`, `DayofWeek_sin`, `DayofWeek_cos`).
    * Adding advanced time-series features: `y_lag_1`, `y_lag_7`, `y_lag_14`, `y_lag_30`, `y_lag_90` (lagged sales), and `rolling_mean_7`, `rolling_mean_14`, `rolling_mean_30` (rolling averages).
    * Incorporating daily aggregated business metrics: `Average_Profit_Margin_Daily`, `Average_Discounted_Sales_Daily`, `Total_Orders_Daily`.
    * Dropping irrelevant/redundant columns (`Order ID`, `Customer Name`, `State`, original `Order Date`).
* **Outcome:** A significantly enriched and streamlined dataset, perfectly tailored for predictive modeling.

### Stage 4: Insight Generation & Statistical Analysis

* **Objective:** Derive concrete business insights and validate observations statistically.
* **Key Activities:**
    * Overall business performance metrics calculation.
    * Product performance analysis by category and sub-category.
    * Geographical performance analysis by region and city.
    * Discount impact analysis.
    * **Hypothesis Testing:** Statistically confirmed that Kanyakumari's average profit margin was significantly lower than Perambalur's.
* **Outcome:** Actionable insights including profit optimization opportunities in specific cities/product categories and refined understanding of discount effectiveness.

### Stage 5: Predictive Modeling

* **Objective:** Build and refine a machine learning model for daily sales forecasting.
* **Key Activities:**
    * Aggregating data to a daily time series format.
    * Performing a strict chronological train-test split (e.g., 2013-2017 for training, 2018 for testing).
    * Training and evaluating initial models (RandomForestRegressor).
    * **Model Selection & Improvement:** Despite environmental limitations (Prophet, LightGBM, XGBoost unavailable), successfully leveraged `GradientBoostingRegressor` with the comprehensive engineered features.
* **Outcome:** Achieved a highly accurate sales forecasting model (`GradientBoostingRegressor`) with impressive performance metrics on unseen historical data.

### Stage 6: Final Validation & Deployment Plan (Conceptual)

* **Objective:** Generate future sales forecasts and outline the process for real-world validation and deployment.
* **Key Activities:**
    * Trained the final `GradientBoostingRegressor` model on the entire historical dataset (up to December 30, 2018).
    * Generated a 90-day sales forecast for the period immediately following the dataset's end (e.g., January 1, 2019 - March 31, 2019), demonstrating iterative prediction for lagged features.
    * Provided a clear framework for actual future data collection, merging, evaluation, and interpretation to assess real-world generalization.
* **Outcome:** A functional forecasting model ready for conceptual deployment and a clear roadmap for post-deployment validation and monitoring.

---

## Key Insights & Business Value

This project provides D-Mart with critical insights and a powerful tool to drive strategic decisions:

* **Profit Optimization:** Identified `Kanyakumari` as a high-sales but lower-profit city, statistically confirming a need for targeted intervention (e.g., product mix adjustments, discount strategy review).
* **Product Strategy:** Pinpointed top revenue/profit-driving categories (`Snacks`, `Eggs, Meat & Fish`) and highlighted high-margin niche sub-categories (`Fish`, `Noodles`) for potential increased focus.
* **Discount Effectiveness:** Revealed that discounts in the **25-30% range surprisingly yielded the highest average profit margin**, suggesting an optimal zone for promotional campaigns.
* **Enhanced Forecasting:** Developed a model explaining over 97% of daily sales variance, enabling D-Mart to:
    * **Optimize inventory** and reduce waste.
    * **Efficiently manage staffing** based on predicted demand.
    * **Proactively plan marketing** and promotional activities.

---

## Model Performance

The final `GradientBoostingRegressor` model, trained with a rich set of engineered features, exhibited outstanding performance:

| Metric                   | Value     |
| :----------------------- | :-------- |
| **Mean Absolute Error (MAE)** | ~$546.46 |
| **Root Mean Squared Error (RMSE)** | ~$1,636.23 |
| **R-squared (R2 Score)** | **0.9755** |

This R2 score signifies that the model explains approximately **97.55% of the variability** in daily sales on unseen historical data, demonstrating high accuracy and strong predictive power.

---

## How to Run the Project

To replicate the analysis and model training:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```
2.  **Download the dataset:**
    Place the `DMart_Grocery_Sales_-_Retail_Analytics_Dataset.csv` file in the root directory of the cloned repository.
3.  **Install dependencies:**
    Ensure you have Python (3.8+) installed. Install required libraries:
    ```bash
    pip install pandas numpy matplotlib seaborn scikit-learn
    ```
4.  **Execute the Jupyter Notebooks/Scripts:**
    The project flow is documented across several stages. You can run the Python scripts or Jupyter Notebooks sequentially:
    * `01_Data_Preprocessing.ipynb` (or similar script)
    * `02_Exploratory_Data_Analysis.ipynb` (or similar script)
    * `03_Feature_Engineering.ipynb` (or similar script)
    * `04_Insight_Generation.ipynb` (or similar script)
    * `05_Statistical_Analysis_and_Modeling.ipynb` (or similar script)
    * The final prediction logic is also within the modeling script.

---

## Future Enhancements

* **External Data Integration:** Incorporate external factors like public holiday calendars, competitor promotional data, local economic indicators, or weather patterns for potentially higher accuracy and robustness.
* **Advanced Time Series Models:** Explore dedicated time series forecasting libraries like Prophet, ARIMA/SARIMA, or more advanced deep learning models (LSTMs) if environmental constraints allow.
* **Hyperparameter Tuning:** Systematically tune the hyperparameters of the chosen model (GradientBoostingRegressor) for optimal performance.
* **Geospatial Analysis:** If store location data were available, integrate advanced geospatial analysis to understand localized sales dynamics more deeply.
* **Automated Retraining Pipeline:** Implement an MLOps pipeline for automated data ingestion, model retraining, and deployment to handle data drift and ensure continuous accuracy.

---

## Challenges & Learnings

* **Environmental Constraints:** Faced limitations with certain advanced ML libraries (Prophet, LightGBM, XGBoost) being unavailable.
    * **Solution:** Successfully adapted by leveraging the robust capabilities of `scikit-learn`'s `GradientBoostingRegressor`, proving the ability to achieve high performance even with platform limitations.
* **Feature Importance:** Understanding that feature engineering, particularly lagged sales and rolling averages, was critical for transforming a poorly performing model into a highly accurate one.
* **Time Series Nuances:** Reinforced the importance of strict chronological train-test splits and proper handling of lagged features to prevent data leakage in time series forecasting.
* **Iterative Improvement:** The project highlighted the value of an iterative approach in data science: starting with a basic model, identifying weaknesses, engineering better features, and trying alternative models based on observed performance.

---

## License

This project is open-sourced under the MIT License.

---

