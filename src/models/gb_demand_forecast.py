import pandas as pd
import numpy as np
import re
import plotly.graph_objects as go

from src.helper_functions.small_functions import read_pickle
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt


# ======================================================
# 1. WEATHER DATA CLEANING
# ======================================================

def clean_weather_data(raw_weather, base_temp=15.0):
    """
    Cleans and aggregates hourly weather data into daily, national-level stats,
    including heating and cooling degree days.
    """

    # Normalize and convert
    raw_weather['date'] = pd.to_datetime(raw_weather['datetime']).dt.date
    raw_weather['station'] = raw_weather['station'].apply(lambda x: re.sub(r'\W+', '_', x).lower())

    # Aggregate per station per day
    daily_station = (
        raw_weather.groupby(['date', 'station'])
        .agg(
            mean_temp=('temp', 'mean')
        )
        .reset_index()
    )

    # --- Collapse across stations ---
    # Take the national average (or weighted average if weights available)
    national = (
        daily_station.groupby('date')
        .agg(
            mean_temp=('mean_temp', 'mean'),
        )
        .reset_index()
    )

    # --- Degree Day Features ---
    # Heating Degree Days (HDD): energy needed for heating below base_temp
    national['hdd'] = np.maximum(0, base_temp - national['mean_temp'])
    national['hdd_7dma'] = national['hdd'].rolling(7).mean()

    return national


# ======================================================
# 2. TRAINING DATA CONSTRUCTION
# ======================================================

def build_train_data(demand_df, weather_df):
    merged = demand_df.merge(weather_df, how='inner', on='date')

    merged['temp_demand_ratio'] = (
        (merged['demand'] / merged['mean_temp'])
        .shift(1)  # ensure only past days are used
        .rolling(window=7, min_periods=1)
        .mean()
    )

    merged['day_of_week'] = pd.to_datetime(merged['date']).dt.weekday
    merged['day_of_week'] = merged['day_of_week'].apply(lambda x: 'weekend' if x >= 5 else 'weekday')
    merged['day_of_week'] = merged['day_of_week'].astype('category')
    # merged['day_of_week'] = pd.to_datetime(merged['date']).dt.day_name().astype('category')
    merged['month'] = pd.to_datetime(merged['date']).dt.month.astype('category')
    merged['day_of_year'] = pd.to_datetime(merged['date']).dt.dayofyear
    merged['sin_doy'] = np.sin(2 * np.pi * merged['day_of_year'] / 365)
    merged['cos_doy'] = np.cos(2 * np.pi * merged['day_of_year'] / 365)

    return merged.drop(columns=['day_of_year'])
    # return merged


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
        max_depth=4,
        min_child_weight=10,
        gamma=3.0,  # discourage tiny gains
        reg_lambda=2.0,  # L2
        learning_rate=0.05,
        n_estimators=1200,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    residuals_train = y_train - y_pred_train
    residuals_test = y_test - y_pred_test

    print(f"RAW MODEL  |  MAE: {mean_absolute_error(y_test, y_pred_test):.2f}, "
          f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.2f}, "
          f"R2: {r2_score(y_test, y_pred_test):.2f}")

    results_test = pd.DataFrame({
        'date': train['date'].iloc[split_idx:],
        'actual_demand': y_test,
        'predicted_demand': y_pred_test,
        'residuals': residuals_test
    }).reset_index(drop=True)

    return model, residuals_train, residuals_test, X_train, X_test, y_train, y_test, results_test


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


def export_test_predictions_csv(train, X_test, y_test, raw_results, combined, path):
    """
    Exports the test set with:
      - date
      - actual_demand
      - raw_pred (XGB)
      - resid_forecast (from residual model)
      - combined_forecast (raw + residual)
      - raw_residual and combined_residual
      - all model input features as feat_<col> (categoricals are encoded)
      - human-readable day_of_week/month from original test_data
    """
    # The test rows in the original train frame
    test_len = len(y_test)
    test_data = train.iloc[-test_len:].copy()

    # Base table
    out = pd.DataFrame({
        'date': test_data['date'].values,
        'actual_demand': y_test.values,
        # Friendly labels for inspection
        'day_of_week_label': test_data['day_of_week'].astype(str).values,
        'month_label': test_data['month'].astype(str).values,
    })

    # Add raw model predictions from results_test
    # (results_test has columns: date, actual_demand, predicted_demand, residuals)
    tmp_raw = raw_results[['date', 'predicted_demand']].rename(columns={'predicted_demand': 'raw_pred'})
    out = out.merge(tmp_raw, on='date', how='left')

    # Add combined model pieces (if provided)
    if combined is not None:
        out = out.merge(
            combined[['date', 'resid_forecast', 'combined_forecast']],
            on='date', how='left'
        )

    # Residuals for quick QA
    out['raw_residual'] = out['actual_demand'] - out.get('raw_pred')
    if 'combined_forecast' in out.columns:
        out['combined_residual'] = out['actual_demand'] - out['combined_forecast']

    # Append the exact features fed to the model (encoded categoricals)
    feat_df = X_test.reset_index(drop=True).copy()
    feat_df.columns = [f'feat_{c}' for c in feat_df.columns]  # avoid name clashes
    out = pd.concat([out.reset_index(drop=True), feat_df], axis=1)

    # Save
    out.to_csv(path, index=False)
    print(f"Exported test set with predictions and features to: {path}")


# ======================================================
# 6. VISUALIZATION
# ======================================================

def plot_combined_results(train, combined):
    fig = go.Figure()

    # Actual demand
    fig.add_trace(go.Scatter(
        x=train['date'],
        y=train['demand'],
        name='Actual Demand',
        mode='lines',
        line=dict(color='blue')
    ))

    # Combined forecast
    fig.add_trace(go.Scatter(
        x=combined['date'],
        y=combined['combined_forecast'],
        name='Combined Forecast',
        mode='lines',
        line=dict(color='red')
    ))

    # Mean temperature (secondary y-axis)
    fig.add_trace(go.Scatter(
        x=train['date'],
        y=train['mean_temp'],
        name='Mean Temperature (°C)',
        mode='lines',
        line=dict(color='orange', dash='dot'),
        yaxis='y2'
    ))

    # Layout with secondary y-axis
    fig.update_layout(
        title='GB Gas Demand Forecast: Raw + Residual Model Combination with Temperature',
        xaxis=dict(title='Date'),
        yaxis=dict(title='Demand (units)', side='left'),
        yaxis2=dict(
            title='Mean Temperature (°C)',
            overlaying='y',
            side='right',
            showgrid=False
        ),
        template='plotly_white',
        # width=800,
        # height=800,
        legend=dict(x=0.01, y=0.99)
    )

    fig.show()


def analyze_feature_importance(model, X):
    booster = model.get_booster()
    importance_dict = booster.get_score(importance_type='gain')

    # Handle both 'f0' style and named feature style
    features = []
    for k in importance_dict.keys():
        if k.startswith('f') and k[1:].isdigit():
            features.append(X.columns[int(k[1:])])
        else:
            features.append(k)

    importance_df = pd.DataFrame({
        'feature': features,
        'gain': list(importance_dict.values())
    }).sort_values('gain', ascending=False)

    importance_df['gain_norm'] = importance_df['gain'] / importance_df['gain'].sum()

    # Plot
    plt.figure(figsize=(8, 5))
    plt.barh(importance_df['feature'], importance_df['gain_norm'])
    plt.gca().invert_yaxis()
    plt.title('Feature Importance (by Gain)')
    plt.xlabel('Normalized Gain')
    plt.tight_layout()
    plt.show()

    return importance_df


from sklearn.model_selection import TimeSeriesSplit


def cross_validate_raw_model(train, n_splits=5):
    X = train.drop(columns=['demand', 'date'], errors='ignore').copy()
    y = train['demand'].copy()

    # Encode categoricals
    for col in X.select_dtypes(['category']).columns:
        X[col] = X[col].cat.codes

    tscv = TimeSeriesSplit(n_splits=n_splits)
    results = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = XGBRegressor(
            max_depth=6,
            learning_rate=0.1,
            n_estimators=800,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results.append((fold, mae, rmse, r2))

        print(f"Fold {fold} | MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.2f}")

    results_df = pd.DataFrame(results, columns=['Fold', 'MAE', 'RMSE', 'R2'])
    print("\nAverage Performance:")
    print(results_df.mean(numeric_only=True))

    return results_df


def run():
    historic_demand, day_weather = load_data()
    train = build_train_data(historic_demand, day_weather)

    # Ensure chronological order before splitting (good practice)
    train = train.sort_values('date').reset_index(drop=True)  # NEW

    # Stage 1
    raw_model, resid_train, resid_test, X_train, X_test, y_train, y_test, raw_results = create_raw_model(train)

    analyze_feature_importance(raw_model, train)

    # Stage 2: fit residual model only on TRAIN residuals
    resid_model = create_residual_model(resid_train)

    # Combine forecast only on TEST set
    test_data = train.iloc[int(0.8 * len(train)):]
    combined = combined_forecast(raw_model, resid_model, test_data)

    # Export the test window with predictions + features  ------------------ NEW
    export_path = r'../data/data_files/gb_demand_forecast_test_export.csv'
    export_test_predictions_csv(train, X_test, y_test, raw_results, combined, export_path)

    # (Optional) Your CV + metrics + plot remain as-is
    results_df = cross_validate_raw_model(train, n_splits=5)

    mae = mean_absolute_error(y_test, combined['combined_forecast'])
    rmse = np.sqrt(mean_squared_error(y_test, combined['combined_forecast']))
    r2 = r2_score(y_test, combined['combined_forecast'])
    print(f"COMBINED MODEL  |  MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.2f}")

    plot_combined_results(test_data, combined)


if __name__ == '__main__':
    run()

