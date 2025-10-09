import pandas as pd
import numpy as np
import re
import plotly.graph_objects as go

from src.helper_functions.small_functions import read_pickle
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

# ======================================================
# 1. WEATHER DATA CLEANING
# ======================================================

def clean_weather_data(raw_weather):
    raw_weather['date'] = pd.to_datetime(raw_weather['datetime']).dt.date
    raw_weather['station'] = raw_weather['station'].apply(lambda x: re.sub(r'\W+', '_', x).lower())

    df = (
        raw_weather.groupby(['date', 'station'])
        .agg(
            max_temp=('temp', 'max'),
            min_temp=('temp', 'min'),
            mean_temp=('temp', 'mean'),
            mean_wind=('wspd', 'mean')
        )
        .reset_index()
    )

    df_pivot = df.pivot(index='date', columns='station')
    df_pivot.columns = [f"{station}_{metric}" for metric, station in df_pivot.columns]
    df_pivot = df_pivot.reset_index()
    return df_pivot


# ======================================================
# 2. TRAINING DATA CONSTRUCTION
# ======================================================

def build_train_data(demand_df, weather_df):
    merged = demand_df.merge(weather_df, how='inner', on='date')

    merged['day_of_week'] = pd.to_datetime(merged['date']).dt.weekday
    merged['day_of_week'] = merged['day_of_week'].apply(lambda x: 'weekend' if x >= 5 else 'weekday')
    merged['day_of_week'] = merged['day_of_week'].astype('category')

    merged['month'] = pd.to_datetime(merged['date']).dt.month.astype('category')
    merged['day_of_year'] = pd.to_datetime(merged['date']).dt.dayofyear
    return merged


def load_data():
    historic_demand = read_pickle(r'../data/data_files/nts_actual_demand.pkl')
    historic_demand = historic_demand[['applicableFor', 'value']].rename(columns={'applicableFor': 'date',
                                                                                  'value': 'demand'})
    historic_demand['date'] = historic_demand['date'].dt.date

    hourly_weather = read_pickle(r'../data/data_files/meteostats_gb_weather_raw.pkl')
    day_weather = clean_weather_data(hourly_weather)
    return historic_demand, day_weather


# ======================================================
# 3. STAGE 1: RAW WEATHER MODEL (NO LAGS)
# ======================================================

def create_raw_model(train):
    X = train.drop(columns=['demand', 'date'], errors='ignore')
    y = train['demand']

    for col in X.select_dtypes(['category']).columns:
        X[col] = X[col].cat.codes

    split_idx = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"RAW MODEL  |  MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.2f}")

    results = pd.DataFrame({
        'date': train['date'].iloc[split_idx:],
        'actual_demand': y_test,
        'predicted_demand': y_pred,
        'residuals': residuals
    }).reset_index(drop=True)
    return model, results


# ======================================================
# 4. STAGE 2: RESIDUAL MODEL (AUTOCORRELATION)
# ======================================================

def create_residual_model(residuals):
    df = pd.DataFrame({'resid': residuals})
    df['lag1'] = df['resid'].shift(1)
    df['lag7'] = df['resid'].shift(7)
    df = df.dropna()

    X = df[['lag1', 'lag7']]
    y = df['resid']

    model = LinearRegression()
    model.fit(X, y)
    return model


# ======================================================
# 5. FORECAST COMBINATION
# ======================================================

def combined_forecast(raw_model, resid_model, train):
    # Encode categoricals
    X = train.drop(columns=['demand', 'date'], errors='ignore')
    for col in X.select_dtypes(['category']).columns:
        X[col] = X[col].cat.codes

    base_pred = raw_model.predict(X)
    base_df = pd.DataFrame({'date': train['date'], 'base_pred': base_pred})

    # Estimate residuals using lag model
    residuals = pd.Series(train['demand'] - base_pred)
    df_res = pd.DataFrame({'resid': residuals})
    df_res['lag1'] = df_res['resid'].shift(1)
    df_res['lag7'] = df_res['resid'].shift(7)
    df_res = df_res.fillna(0)
    df_res['resid_forecast'] = resid_model.predict(df_res[['lag1', 'lag7']])

    combined = base_df.copy()
    combined['resid_forecast'] = df_res['resid_forecast']
    combined['combined_forecast'] = combined['base_pred'] + combined['resid_forecast']
    return combined


# ======================================================
# 6. VISUALIZATION
# ======================================================

def plot_combined_results(train, combined):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=train['date'],
        y=train['demand'],
        name='Actual Demand',
        mode='lines',
        line=dict(color='blue')
    ))

    fig.add_trace(go.Scatter(
        x=combined['date'],
        y=combined['combined_forecast'],
        name='Combined Forecast',
        mode='lines',
        line=dict(color='red')
    ))

    fig.update_layout(
        title='GB Gas Demand Forecast: Raw + Residual Model Combination',
        xaxis=dict(title='Date'),
        yaxis=dict(title='Demand'),
        template='plotly_white',
        width=1600,
        height=800
    )
    fig.show()


# ======================================================
# 7. MAIN EXECUTION
# ======================================================

def run():
    # Load and prepare
    historic_demand, day_weather = load_data()
    train = build_train_data(historic_demand, day_weather)

    # Stage 1: Raw Model
    raw_model, raw_results = create_raw_model(train)

    # Stage 2: Residual Model
    resid_model = create_residual_model(raw_results['residuals'])

    # Combine
    combined = combined_forecast(raw_model, resid_model, train)

    # Evaluate combined performance
    mae = mean_absolute_error(train['demand'], combined['combined_forecast'])
    rmse = np.sqrt(mean_squared_error(train['demand'], combined['combined_forecast']))
    r2 = r2_score(train['demand'], combined['combined_forecast'])
    print(f"COMBINED MODEL  |  MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.2f}")

    plot_combined_results(train, combined)
    combined.to_csv(r'../data/data_files/gb_demand_forecast_combined.csv', index=False)
    print("Forecast saved: ../data/data_files/gb_demand_forecast_combined.csv")


if __name__ == '__main__':
    run()
