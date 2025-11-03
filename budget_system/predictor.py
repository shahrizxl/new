import pandas as pd
import numpy as np
from datetime import timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- TIME SERIES FEATURE ENGINEERING ---

def aggregate_expenses(df):
    """
    Aggregates transactions into daily total expenses and creates time-based features.
    """
    # ... (rest of aggregate_expenses remains the same)
    if df.empty:
        start_date = pd.to_datetime('today').normalize()
        date_range = pd.to_datetime(pd.date_range(start=start_date, periods=30, freq='D')).normalize()
        series_df = pd.DataFrame({'date': date_range, 'amount': 0.0})
        series_df.set_index('date', inplace=True)
        return series_df.drop(columns=['amount']), "No data."

    # 1. Prepare Daily Series
    df = df[df['type'] == 'expense'].copy()
    if df.empty:
        start_date = pd.to_datetime(df['date'].min()).normalize() if 'date' in df.columns and not df['date'].empty else pd.to_datetime('today').normalize()
        end_date = pd.to_datetime(df['date'].max()).normalize() if 'date' in df.columns and not df['date'].empty else pd.to_datetime('today').normalize()
        date_range = pd.to_datetime(pd.date_range(start=start_date, end=end_date, freq='D')).normalize()
        daily = pd.DataFrame({'date': date_range, 'amount': 0.0})
    else:
        df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.normalize()
        df.dropna(subset=['date', 'amount'], inplace=True)
        daily = df.groupby('date')['amount'].sum().reset_index()

    # Create a continuous date range for the series
    min_date = daily['date'].min()
    max_date = daily['date'].max() + timedelta(days=1)
    full_range = pd.date_range(start=min_date, end=max_date, freq='D')
    series_df = pd.DataFrame({'date': full_range})
    series_df = pd.merge(series_df, daily, on='date', how='left').fillna(0)
    series_df.set_index('date', inplace=True)
    series_df.rename(columns={'amount': 'daily_expense'}, inplace=True)
    
    # 2. Feature Engineering
    
    # Temporal Features
    series_df['day_of_week'] = series_df.index.dayofweek # 0=Monday, 6=Sunday
    series_df['is_weekend'] = series_df['day_of_week'].isin([5, 6]).astype(int)
    series_df['month'] = series_df.index.month
    series_df['day'] = series_df.index.day
    
    # Lag Features (Past Day's Expense)
    series_df['lag_1'] = series_df['daily_expense'].shift(1)
    series_df['lag_2'] = series_df['daily_expense'].shift(2)
    series_df['lag_3'] = series_df['daily_expense'].shift(3)
    
    # Rolling Window Features (Short-term trend)
    series_df['rolling_mean_3'] = series_df['daily_expense'].rolling(window=3).mean().shift(1)
    series_df['rolling_std_3'] = series_df['daily_expense'].rolling(window=3).std().shift(1)

    # Rolling Window Features (Weekly trend)
    series_df['rolling_mean_7'] = series_df['daily_expense'].rolling(window=7).mean().shift(1)
    series_df['rolling_std_7'] = series_df['daily_expense'].rolling(window=7).std().shift(1)
    
    # Cumulative Features (Total expense over the last 7 days)
    series_df['cumsum_7'] = series_df['daily_expense'].rolling(window=7).sum().shift(1)

    # Drop rows with NaN values created by shifts/rolling windows
    series_df.dropna(inplace=True)
    
    if len(series_df) < 10:
        return pd.DataFrame(columns=['daily_expense']), "No data."

    return series_df, None


# --- MODEL TRAINING AND PREDICTION ---

def train_random_forest(series_df):
    # ... (train_random_forest remains the same)
    
    features = [col for col in series_df.columns if col != 'daily_expense']
    X = series_df[features]
    y = series_df['daily_expense']
    
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X, y)
    
    model_features = features
    
    return model, model_features


def calculate_accuracy_metrics(model, X_test, y_test):
    # ... (calculate_accuracy_metrics remains the same)
    
    if X_test.empty:
        return None, "Fallback average."

    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    fallback_mae = mean_absolute_error(y_test, np.full_like(y_test, y_test.mean()))
    
    if mae > fallback_mae:
        return None, "Fallback average."
    
    return {
        'mae': round(mae, 2),
        'mse': round(mse, 2),
        'rmse': round(rmse, 2),
        'r2': round(r2, 2)
    }, None


def predict_next_days(model, model_features, series_df, steps=30):
    # ... (predict_next_days remains the same)

    if series_df.empty:
        return pd.DataFrame(), None, "No data."
        
    last_date = series_df.index[-1].normalize()
    new_index = pd.date_range(start=last_date + timedelta(days=1), periods=steps, freq='D')
    
    preds = []
    temp_df = series_df.copy()

    for i in range(steps):
        new_date = new_index[i]
        
        row = {'day_of_week': new_date.dayofweek, 'is_weekend': int(new_date.dayofweek in [5, 6]), 
               'month': new_date.month, 'day': new_date.day}

        # Calculate lag and rolling features from the temp_df
        temp_df_tail = temp_df['daily_expense'].tail(7)
        row['lag_1'] = temp_df_tail.iloc[-1] if len(temp_df_tail) >= 1 else 0
        row['lag_2'] = temp_df_tail.iloc[-2] if len(temp_df_tail) >= 2 else 0
        row['lag_3'] = temp_df_tail.iloc[-3] if len(temp_df_tail) >= 3 else 0
        
        row['rolling_mean_3'] = temp_df['daily_expense'].tail(3).mean()
        row['rolling_std_3'] = temp_df['daily_expense'].tail(3).std()
        
        row['rolling_mean_7'] = temp_df['daily_expense'].tail(7).mean()
        row['rolling_std_7'] = temp_df['daily_expense'].tail(7).std()

        row['cumsum_7'] = temp_df['daily_expense'].tail(7).sum()
        
        X_pred = pd.DataFrame([row])[model_features]
        
        pred_amount = model.predict(X_pred)[0]
        pred_amount = max(0, pred_amount) 
        
        preds.append(pred_amount)
        
        new_entry = pd.DataFrame({'daily_expense': [pred_amount]}, index=[new_date])
        temp_df = pd.concat([temp_df, new_entry])

    predictions_df = pd.DataFrame({'daily_expense_pred': preds}, index=new_index)
    
    # Backtesting
    n_test = min(7, len(series_df))
    if n_test > 0:
        test_df = series_df.tail(n_test)
        X_test = test_df[model_features]
        y_test = test_df['daily_expense']
        metrics, msg = calculate_accuracy_metrics(model, X_test, y_test)
        
        return predictions_df, metrics, f"Random Forest backtested on {n_test} days"
    
    return predictions_df, None, "No backtest data."


def predict_all_horizons(transactions_df, last_n_days=30):
    """
    Predict upcoming expenses using ML (Random Forest) with smart fallbacks.
    Returns:
        message: explanation of what was used (model / fallback)
        next_day, next_week, next_month: predicted values
        metrics: dict (MAE, RMSE, R²) if ML used, else None
    """

    # === 1. Filter and validate data ===
    expense_df = transactions_df[transactions_df['type'].eq('expense')]
    if expense_df.empty or expense_df['amount'].sum() == 0:
        return "No sufficient expense data to train a model.", 0, 0, 0, None

    expense_df['date'] = pd.to_datetime(expense_df['date']).dt.normalize()
    daily_expense_sums = (
        expense_df.groupby('date')['amount']
        .sum()
        .sort_index()
    )

    # === 2. Compute fallback realistic averages ===
    last_day_expense = round(daily_expense_sums.iloc[-1], 2) if len(daily_expense_sums) >= 1 else 0
    week_avg = daily_expense_sums.tail(7).mean() if len(daily_expense_sums) >= 7 else daily_expense_sums.mean()
    month_avg = daily_expense_sums.tail(30).mean() if len(daily_expense_sums) >= 30 else daily_expense_sums.mean()

    fallback_day = round(last_day_expense, 2)
    fallback_week = round(week_avg * 7, 2)
    fallback_month = round(month_avg * 30, 2)

    # === 3. Aggregate and feature-engineer for ML model ===
    series_df, error_msg = aggregate_expenses(transactions_df)
    if error_msg == "No data.":
        return "Insufficient data. Using recent averages.", fallback_day, fallback_week, fallback_month, None
    if error_msg:
        return error_msg, 0, 0, 0, None

    # === 4. Train Random Forest and predict ===
    model, model_features = train_random_forest(series_df)
    predictions_df, metrics, prediction_message = predict_next_days(model, model_features, series_df, steps=30)

    # === 5. Handle model or prediction failure ===
    if predictions_df.empty or prediction_message == "Fallback average.":
        return "Model underperformed. Using recent averages.", fallback_day, fallback_week, fallback_month, None

    # === 6. Compute predictions for different horizons ===
    next_day = round(predictions_df.iloc[0]['daily_expense_pred'], 2)
    next_week = round(predictions_df.head(7)['daily_expense_pred'].sum(), 2)
    next_month = round(predictions_df.head(30)['daily_expense_pred'].sum(), 2)

    # === 7. Evaluate accuracy and return ===
    if metrics and metrics.get('MAE', None) is not None:
        msg = "Machine Learning model used. Predictions based on past patterns."
        return msg, next_day, next_week, next_month, metrics
    else:
        return "Prediction complete using fallback averages.", fallback_day, fallback_week, fallback_month, None
