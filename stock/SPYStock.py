import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Import the functions from the main module
# Assuming you've saved the previous code as spy_trading_simulation.py
from spy_trading_simulation import (
    fetch_spy_data, 
    preprocess_data, 
    create_model_features, 
    calculate_rsi,
    real_time_trading_simulation,
    generate_trading_report
)

def train_initial_models():
    """
    Train and return the models from the original codebase
    to use in the real-time trading simulation
    """
    print("Training models for SPY trading simulation...")
    
    # Get data - limited to 60 days for 30-min data due to Yahoo API limitations
    df = fetch_spy_data(period="60d", interval="30m")
    
    if df.empty:
        print("Error: Could not fetch training data.")
        return None
    
    # Preprocess data
    data = preprocess_data(df)
    
    if data.empty:
        print("Error: Could not preprocess data.")
        return None
    
    # Create features
    X, y = create_model_features(data)
    
    if X.empty or len(y) == 0:
        print("Error: Could not create features.")
        return None
    
    # Dictionary to store trained models
    trained_models = {}
    
    # Train Random Forest model
    print("\nTraining Random Forest model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf_scaler = StandardScaler()
    X_train_scaled = rf_scaler.fit_transform(X_train)
    
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_scaled, y_train)
    
    trained_models['rf_model'] = rf_model
    trained_models['rf_scaler'] = rf_scaler
    
    # Train Gradient Boosting model
    print("\nTraining Gradient Boosting model...")
    gb_scaler = StandardScaler()
    X_train_scaled = gb_scaler.fit_transform(X_train)
    
    gb_model = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
    gb_model.fit(X_train_scaled, y_train)
    
    trained_models['gb_model'] = gb_model
    trained_models['gb_scaler'] = gb_scaler
    
    # Train Advanced Ensemble model
    print("\nTraining Advanced Ensemble model...")
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    
    ensemble_scaler = StandardScaler()
    X_train_scaled = ensemble_scaler.fit_transform(X_train)
    
    # Define base models
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
        ('gb', GradientBoostingRegressor(n_estimators=200, max_depth=5, random_state=42)),
        ('ridge', Ridge(alpha=1.0))
    ]
    
    # Create voting ensemble
    ensemble_model = VotingRegressor(
        estimators=base_models,
        weights=[1, 1.5, 0.5]  # Give more weight to gradient boosting
    )
    
    # Train the ensemble
    ensemble_model.fit(X_train_scaled, y_train)
    
    trained_models['ensemble_model'] = ensemble_model
    trained_models['ensemble_scaler'] = ensemble_scaler
    
    # Train High Accuracy model
    print("\nTraining High Accuracy model (for return prediction)...")
    
    # Special preprocessing for high accuracy model
    high_acc_data = df.copy()
    
    # Calculate returns
    high_acc_data['return_next'] = high_acc_data['Close'].pct_change(-1)  # Next period's return
    high_acc_data['return'] = high_acc_data['Close'].pct_change()  # Current period's return
    
    # Add momentum features
    for i in [1, 2, 3, 5]:
        high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
        high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
    
    # Add technical indicators
    high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
    high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
    high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
    
    # Volatility features
    high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
    high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
    
    # Time features
    if hasattr(high_acc_data.index, 'hour'):
        high_acc_data['Hour'] = high_acc_data.index.hour
        high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
    
    # Drop NaN values
    high_acc_data = high_acc_data.dropna()
    
    if not high_acc_data.empty:
        # Define features and target
        high_acc_features = [col for col in high_acc_data.columns 
                             if col not in ['return_next', 'return_bin', 'Next_Close']]
        
        # Target is the next return
        X_high_acc = high_acc_data[high_acc_features]
        y_high_acc = high_acc_data['return_next']
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X_high_acc, y_high_acc, test_size=0.2, random_state=42)
        
        # Standardize features
        high_acc_scaler = StandardScaler()
        X_train_scaled = high_acc_scaler.fit_transform(X_train)
        
        # Train model for return prediction
        high_acc_model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
        high_acc_model.fit(X_train_scaled, y_train)
        
        trained_models['high_acc_model'] = high_acc_model
        trained_models['high_acc_scaler'] = high_acc_scaler
        trained_models['high_acc_features'] = high_acc_features
    
    print("Model training complete!")
    return trained_models

def main():
    """
    Main function to run the trading simulation
    """
    print("\n===== SPY Real-Time Trading Simulation Demo =====")
    
    # Ask for initial capital
    try:
        initial_capital = float(input("Enter initial capital (default: $10,000): ") or 10000.0)
    except ValueError:
        initial_capital = 10000.0
        print(f"Invalid input. Using default value of ${initial_capital}")
    
    # Ask for prediction interval
    try:
        prediction_interval = int(input("Enter prediction interval in seconds (default: 60): ") or 60)
    except ValueError:
        prediction_interval = 60
        print(f"Invalid input. Using default interval of {prediction_interval} seconds")
    
    # Train models
    trained_models = train_initial_models()
    
    if trained_models is None:
        print("Error: Failed to train models. Exiting.")
        return
    


    print("\nStarting real-time trading simulation...")
    print(f"Initial capital: ${initial_capital:.2f}")
    print(f"Prediction interval: {prediction_interval} seconds")
    print("The simulation will run until market close or until stopped with Ctrl+C")
    print("=" * 50)
    
    # Run simulation
    results = real_time_trading_simulation(
        trained_models=trained_models,
        interval=prediction_interval,
        initial_capital=initial_capital
    )
    
    # Generate report
    if results:
        report = generate_trading_report(results, plot=True)
        print("\nFinal Trading Report:")
        print(report)

if __name__ == "__main__":
    main()









































































































import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def fetch_spy_data(period="60d", interval="30m"):
    """
    Fetch SPY stock data using Yahoo Finance API with proper error handling
    
    Args:
        period: Time period to fetch data for (default: 60d to comply with Yahoo limitations)
        interval: Time interval for the data points
        
    Returns:
        DataFrame containing historical SPY data
    """
    try:
        # Yahoo only allows intraday data for the last 60 days
        spy = yf.Ticker("SPY")
        df = spy.history(period=period, interval=interval)
        
        if df.empty:
            print(f"No data retrieved. Trying alternative approach...")
            # Alternative: Get data for the last 60 days with explicit dates
            end_date = datetime.now()
            start_date = end_date - timedelta(days=60)
            df = spy.history(start=start_date, end=end_date, interval=interval)
        
        print(f"Retrieved {len(df)} rows of SPY data")
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        # If 30m fails, try with 1h data as fallback
        try:
            print("Attempting to fetch hourly data instead...")
            df = spy.history(period="60d", interval="1h")
            print(f"Retrieved {len(df)} rows of hourly SPY data")
            return df
        except Exception as e2:
            print(f"Error fetching hourly data: {e2}")
            # Last resort: use daily data
            print("Attempting to fetch daily data...")
            df = spy.history(period="2y", interval="1d")
            print(f"Retrieved {len(df)} rows of daily SPY data")
            return df

def preprocess_data(df):
    """
    Preprocess the stock data for model training
    
    Args:
        df: DataFrame containing stock data
        
    Returns:
        Processed DataFrame with additional features
    """
    # Create a copy to avoid modifying the original
    data = df.copy()
    
    if data.empty:
        print("Error: Empty dataframe provided to preprocess_data")
        return pd.DataFrame()
    
    # Calculate returns
    data['returns'] = data['Close'].pct_change()
    
    # Add technical indicators
    # Moving averages
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    
    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    std = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + 2 * std
    data['BB_lower'] = data['BB_middle'] - 2 * std
    
    # MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    # Volume features
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
    
    # Volatility
    data['Volatility'] = data['returns'].rolling(window=10).std()
    
    # Target: next period close price
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Add time-based features
    data['Hour'] = data.index.hour
    data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def create_model_features(data):
    """
    Create features and target variables for model training
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        X: Features for model
        y: Target variable (next close price)
    """
    # Check if dataframe is empty
    if data.empty:
        print("Error: Empty dataframe provided to create_model_features")
        return pd.DataFrame(), pd.Series()
    
    # Features - ensure we only use columns that actually exist in the dataframe
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in data.columns]
    
    X = data[features]
    y = data['Next_Close']
    
    print(f"Created features dataset with {X.shape[0]} rows and {X.shape[1]} columns")
    
    return X, y

def simulate_trading(y_test, y_pred, initial_capital=10000):
    """
    Simulate trading based on model predictions
    
    Args:
        y_test: Actual prices
        y_pred: Predicted prices
        initial_capital: Starting capital
        
    Returns:
        final_capital: Ending capital
        returns: Percentage return
    """
    capital = initial_capital
    position = 0  # 0 = no position, 1 = long
    
    # Convert to series if numpy array
    if isinstance(y_test, np.ndarray):
        y_test = pd.Series(y_test)
    
    # Create signals based on predicted price movement
    signals = np.zeros(len(y_test))
    
    # Generate buy/sell signals
    for i in range(1, len(y_pred)):
        # Buy signal (predicted price will go up)
        if y_pred[i] > y_test.iloc[i-1] and position == 0:
            signals[i] = 1
            position = 1
        # Sell signal (predicted price will go down)
        elif y_pred[i] < y_test.iloc[i-1] and position == 1:
            signals[i] = -1
            position = 0
    
    # Calculate returns from signals
    prices = y_test.values
    cash = initial_capital
    holdings = 0
    
    for i in range(len(signals)):
        if signals[i] == 1:  # Buy
            shares = cash / prices[i]
            holdings = shares * prices[i]
            cash = 0
        elif signals[i] == -1:  # Sell
            cash = holdings * (prices[i] / prices[i-1])
            holdings = 0
    
    # Calculate final capital
    final_capital = cash + holdings
    returns = ((final_capital - initial_capital) / initial_capital) * 100
    
    return final_capital, returns

def train_model(X, y):
    """
    Train a Random Forest model for price prediction
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Trained model and scaler
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to train_model")
        return None, None, None, None, None
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
    if min_len > 0:
        try:
            direction_actual = direction_actual.iloc[:min_len]
            test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
            direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
            
            if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                direction_correct = (direction_actual.values == direction_pred).mean()
                print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
            else:
                print("Warning: Could not calculate direction accuracy due to length mismatch")
        except Exception as e:
            print(f"Error calculating direction accuracy: {e}")
            print(f"direction_actual shape: {direction_actual.shape if hasattr(direction_actual, 'shape') else 'N/A'}")
            print(f"y_pred shape: {y_pred.shape if hasattr(y_pred, 'shape') else len(y_pred)}")
    else:
        print("Warning: Not enough data to calculate direction accuracy")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return model, scaler, X_test, y_test, y_pred

def enhance_model(X, y):
    """
    Enhanced version of the model with better features and hyperparameters
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to enhance_model")
        return None, None, None, None, None
    
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Add time-based features if they don't exist
    X_enhanced = X.copy()
    
    if 'Hour' not in X_enhanced.columns and hasattr(X_enhanced.index, 'hour'):
        X_enhanced['Hour'] = X_enhanced.index.hour
    
    if 'DayOfWeek' not in X_enhanced.columns and hasattr(X_enhanced.index, 'dayofweek'):
        X_enhanced['DayOfWeek'] = X_enhanced.index.dayofweek
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_enhanced, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use optimized hyperparameters
    gb = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    
    gb.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = gb.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Enhanced Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
    if min_len > 0:
        try:
            direction_actual = direction_actual.iloc[:min_len]
            test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
            direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
            
            if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                direction_correct = (direction_actual.values == direction_pred).mean()
                print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
            else:
                print("Warning: Could not calculate direction accuracy due to length mismatch")
        except Exception as e:
            print(f"Error calculating direction accuracy: {e}")
    else:
        print("Warning: Not enough data to calculate direction accuracy")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return gb, scaler, X_test, y_test, y_pred

def advanced_ensemble_prediction(X, y):
    """
    Advanced ensemble approach combining multiple models
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to advanced_ensemble_prediction")
        return None, None, None, None, None
        
    # For more stable models, first handle any extreme outliers
    from scipy import stats
    
    # Create a copy to avoid modifying the original
    X_ensemble = X.copy()
    
    # Apply clipping to features to handle extreme values
    for col in X_ensemble.columns:
        if X_ensemble[col].dtype in [np.float64, np.int64]:
            # Remove extreme outliers (beyond 3 std deviations)
            z_scores = stats.zscore(X_ensemble[col], nan_policy='omit')
            abs_z_scores = np.abs(z_scores)
            X_ensemble[col] = X_ensemble[col].mask(abs_z_scores > 3, X_ensemble[col].median())
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_ensemble, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define base models
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
        ('gb', RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('ridge', Ridge(alpha=1.0))
    ]
    
    # Create voting ensemble (simpler than stacking)
    voting_ensemble = VotingRegressor(
        estimators=base_models,
        weights=[1, 1, 0.5, 0.5]  # Give more weight to tree-based models
    )
    
    # Train the ensemble
    voting_ensemble.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = voting_ensemble.predict(X_test_scaled)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Advanced Ensemble Model Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1)
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
        
        if len(direction_actual) > 0:
            direction_correct = (direction_actual == direction_pred).mean()
            print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within different thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return voting_ensemble, scaler, X_test, y_test, y_pred

def predict_next_half_hour(model, scaler, latest_data=None):
    """
    Predict the SPY price for the next 30 minutes
    
    Args:
        model: Trained model
        scaler: Feature scaler
        latest_data: Optional latest data to use for prediction
        
    Returns:
        Predicted price for the next 30 minutes
    """
    if model is None or scaler is None:
        print("Error: Model or scaler is None")
        return None
    
    if latest_data is None:
        # Fetch the latest data
        df = fetch_spy_data(period="5d", interval="30m")
        latest_data = preprocess_data(df)
    
    if latest_data.empty:
        print("Error: No data available for prediction")
        return None
    
    # We need the latest data point that has all features calculated
    latest_point = latest_data.iloc[-1:].copy()
    
    # Extract features for prediction
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in latest_point.columns]
    
    # Scale the features
    latest_features = latest_point[features]
    latest_scaled = scaler.transform(latest_features)
    
    # Make prediction
    predicted_price = model.predict(latest_scaled)[0]
    current_price = latest_point['Close'].values[0]
    
    # Calculate price change and percentage
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current SPY Price: ${current_price:.2f}")
    print(f"Predicted SPY Price (30 min): ${predicted_price:.2f}")
    print(f"Predicted Change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    return predicted_price

def sliding_window_backtest(data, window_size=20, test_size=5):
    """
    Perform sliding window backtest to evaluate model consistency
    
    Args:
        data: Preprocessed DataFrame
        window_size: Number of periods for training
        test_size: Number of periods for testing
        
    Returns:
        Mean direction accuracy, mean price accuracy
    """
    if data.empty:
        print("Error: Empty dataframe provided to sliding_window_backtest")
        return 0, 0
    
    # Make a copy to avoid modifying the original
    data_copy = data.copy()
    
    n_samples = len(data_copy)
    n_windows = (n_samples - window_size - test_size) // test_size
    
    if n_windows <= 0:
        print("Error: Not enough data for sliding window test")
        return 0, 0
        
    print(f"Performing {n_windows} sliding window tests")
    
    direction_accuracies = []
    price_accuracies = []
    
    for i in range(n_windows):
        start_idx = i * test_size
        train_end_idx = start_idx + window_size
        test_end_idx = train_end_idx + test_size
        
        # Get train/test data
        train_data = data_copy.iloc[start_idx:train_end_idx]
        test_data = data_copy.iloc[train_end_idx:test_end_idx]
        
        # Features and target
        X_train, y_train = create_model_features(train_data)
        X_test, y_test = create_model_features(test_data)
        
        if X_train.empty or X_test.empty:
            continue
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
    # Direction accuracy
    if len(y_test) > 1:
        y_test_shifted = y_test.shift(1)
        direction_actual = (y_test > y_test_shifted).dropna()
        
        # Ensure arrays have the same length for comparison
        min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
        if min_len > 0:
            try:
                direction_actual = direction_actual.iloc[:min_len]
                test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
                direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
                
                if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                    direction_accuracy = (direction_actual.values == direction_pred).mean()
                    direction_accuracies.append(direction_accuracy)
                else:
                    print("Warning: Could not calculate direction accuracy due to length mismatch")
            except Exception as e:
                print(f"Error calculating direction accuracy: {e}")
        else:
            print("Warning: Not enough data to calculate direction accuracy")
        
        # Price accuracy (within 0.1%)
        threshold = 0.001
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        price_accuracies.append(price_accuracy)
    
    # Calculate mean metrics
    mean_direction_accuracy = np.mean(direction_accuracies) if direction_accuracies else 0
    mean_price_accuracy = np.mean(price_accuracies) if price_accuracies else 0
    
    print(f"Sliding Window Backtest Results:")
    print(f"Mean Direction Accuracy: {mean_direction_accuracy:.4f}")
    print(f"Mean Price Accuracy (within 0.1%): {mean_price_accuracy:.4f}")
    
    return mean_direction_accuracy, mean_price_accuracy

def majority_vote_ensemble(data):
    """
    Ensemble that uses majority voting for direction prediction
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        Ensemble model and metrics
    """
    if data.empty:
        print("Error: Empty dataframe provided to majority_vote_ensemble")
        return None, None, None, None
    
    # Create features
    X, y = create_model_features(data)
    
    if X.empty or len(y) == 0:
        return None, None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocess
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = [
        RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        RandomForestRegressor(n_estimators=100, max_depth=5, random_state=43),
        RandomForestRegressor(n_estimators=200, max_depth=8, random_state=44),
        RandomForestRegressor(n_estimators=50, max_depth=12, random_state=45),
        RandomForestRegressor(n_estimators=150, max_depth=7, random_state=46)
    ]
    
    for i, model in enumerate(models):
        model.fit(X_train_scaled, y_train)
        print(f"Model {i+1} trained")
    
    # Make predictions
    y_preds = [model.predict(X_test_scaled) for model in models]
    
    # Convert to direction predictions
    y_test_shifted = y_test.shift(1)
    direction_preds = []
    
    # Determine minimum length to avoid index errors
    min_test_len = len(y_test_shifted.dropna())
    
    for y_pred in y_preds:
        # For each model, predict if price will go up or down
        if len(y_test) > 1 and len(y_pred) > 1:
            pred_len = min(min_test_len, len(y_pred)-1)
            if pred_len > 0:
                direction_pred = (y_pred[1:pred_len+1] > y_test_shifted.dropna().iloc[:pred_len].values)
                direction_preds.append(direction_pred)
    
    if not direction_preds:
        print("Error: No valid direction predictions")
        return None, None, None, None
    
    # Take majority vote for direction
    direction_votes = np.array(direction_preds)
    majority_direction = np.mean(direction_votes, axis=0) >= 0.5
    
    # Calculate accuracy
    try:
        direction_actual = (y_test > y_test_shifted).dropna()
        
        # Ensure arrays have the same length for comparison
        min_len = min(len(direction_actual), len(majority_direction))
        if min_len > 0:
            direction_actual = direction_actual.iloc[:min_len]
            majority_direction_trimmed = majority_direction[:min_len]
            
            if len(direction_actual) > 0 and len(majority_direction_trimmed) == len(direction_actual):
                direction_accuracy = (direction_actual.values == majority_direction_trimmed).mean()
                print(f"Majority Vote Direction Accuracy: {direction_accuracy:.4f}")
    except Exception as e:
        print(f"Error calculating majority vote accuracy: {e}")
    
    # Use average prediction for price
    ensemble_y_pred = np.mean(y_preds, axis=0)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_y_pred))
    mae = mean_absolute_error(y_test, ensemble_y_pred)
    
    print(f"Ensemble RMSE: ${rmse:.2f}")
    print(f"Ensemble MAE: ${mae:.2f}")
    
    # Calculate price accuracy thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(ensemble_y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Create a wrapper class to handle the ensemble
    class EnsembleModel:
        def __init__(self, models, scaler):
            self.models = models
            self.scaler = scaler
        
        def predict(self, X):
            # Scale if not already scaled
            if not isinstance(X, np.ndarray):
                X = self.scaler.transform(X)
            
            # Get predictions from all models
            preds = [model.predict(X) for model in self.models]
            
            # Return average prediction
            return np.mean(preds, axis=0)
    
    ensemble = EnsembleModel(models, scaler)
    
    return ensemble, scaler, X_test, y_test

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index"""
    deltas = np.diff(prices)
    seed = deltas[:window+1]
    up = seed[seed>=0].sum()/window
    down = -seed[seed<0].sum()/window
    rs = up/down
    rsi = np.zeros_like(prices)
    rsi[:window] = 100. - 100./(1.+rs)

    for i in range(window, len(prices)):
        delta = deltas[i-1]
        if delta > 0:
            upval = delta
            downval = 0.
        else:
            upval = 0.
            downval = -delta

        up = (up*(window-1) + upval)/window
        down = (down*(window-1) + downval)/window
        rs = up/down
        rsi[i] = 100. - 100./(1.+rs)
        
    return pd.Series(data=rsi, index=prices.index)

def high_accuracy_prediction(df):
    """
    Specialized model that attempts to reach high accuracy by focusing on price range prediction
    with narrow ranges rather than exact predictions
    """
    print("\nHigh Accuracy Range Prediction Model")
    print("=" * 30)
    
    if df.empty:
        print("Error: Empty dataframe provided")
        return None, None, None
    
    # Make a copy to avoid modifying the original
    df_copy = df.copy()
    
    # Use clean data with specialized preprocessing
    data = df_copy.copy()
    
    # Calculate returns instead of trying to predict exact prices
    data['return_next'] = data['Close'].pct_change(-1)  # Next period's return
    data['return'] = data['Close'].pct_change()  # Current period's return
    
    # Very small price movement bins - this is key to high accuracy
    # Instead of predicting exact price, predict tiny ranges
    bin_width = 0.0005  # 0.05% bins
    
    # Instead of using classifier with bins, use a regressor and evaluate within thresholds
    # Remove the binning step that was causing issues with the classifier
    
    # Add momentum features
    for i in [1, 2, 3, 5]:
        data[f'return_lag{i}'] = data['return'].shift(i)
        data[f'close_ratio{i}'] = data['Close'] / data['Close'].shift(i)
    
    # Add some technical indicators
    data['RSI'] = calculate_rsi(data['Close'], 14)
    data['MA_ratio_fast'] = data['Close'] / data['Close'].rolling(5).mean()
    data['MA_ratio_slow'] = data['Close'] / data['Close'].rolling(20).mean()
    
    # Volatility features
    data['volatility'] = data['return'].rolling(10).std()
    data['volatility_ratio'] = data['volatility'] / data['volatility'].rolling(20).mean()
    
    # Time features
    if hasattr(data.index, 'hour'):
        data['Hour'] = data.index.hour
        data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    if data.empty:
        print("Error: No data left after preprocessing")
        return None, None, None
    
    # Define features and target
    features = [col for col in data.columns if col not in ['return_next', 'return_bin']]
    X = data[features] 
    
    # Target is the next return (continuous value)
    y = data['return_next']
    
    # Split the data - use chronological split
    split_idx = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use a regressor instead of classifier
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Calculate accuracy at various thresholds for return prediction
    thresholds = [bin_width, bin_width*2, bin_width*4, bin_width*8, 0.001, 0.002]
    for threshold in thresholds:
        within_threshold = np.abs(y_pred - y_test) <= threshold
        threshold_accuracy = within_threshold.mean()
        print(f"Return Prediction Accuracy (within {threshold*100:.3f}%): {threshold_accuracy:.4f}")
    
    # Convert return prediction to direction prediction
    # Handle direction prediction safely
    try:
        pred_direction = np.sign(y_pred)
        actual_direction = np.sign(y_test.values)
        
        # Ensure equal lengths
        min_len = min(len(pred_direction), len(actual_direction))
        pred_direction = pred_direction[:min_len]
        actual_direction = actual_direction[:min_len]
        
        direction_accuracy = (pred_direction == actual_direction).mean()
        print(f"Direction Accuracy: {direction_accuracy:.4f}")
        
        # Evaluate precision of up predictions and down predictions separately
        from sklearn.metrics import precision_score, recall_score
        
        # Replace 0 with 1 (treat "no change" as "up" for simplicity)
        pred_binary = np.where(pred_direction >= 0, 1, -1)
        actual_binary = np.where(actual_direction >= 0, 1, -1)
        
        # Calculate precision only if we have both positive and negative classes
        if 1 in pred_binary and -1 in pred_binary and 1 in actual_binary and -1 in actual_binary:
            up_precision = precision_score(actual_binary, pred_binary, pos_label=1)
            down_precision = precision_score(actual_binary, pred_binary, pos_label=-1)
            
            print(f"Up Direction Precision: {up_precision:.4f}")
            print(f"Down Direction Precision: {down_precision:.4f}")
        else:
            print("Warning: Cannot calculate precision. Not enough samples of both classes.")
    except Exception as e:
        print(f"Error calculating direction metrics: {e}")
    
    # Feature importance
    feature_importances = pd.Series(model.feature_importances_, index=features)
    top_features = feature_importances.sort_values(ascending=False).head(10)
    
    print("\nTop 10 Features:")
    for feature, importance in top_features.items():
        print(f"{feature}: {importance:.4f}")
    
    # Predict next return
    latest_data = data.iloc[-1:].copy()
    latest_scaled = scaler.transform(latest_data[features])
    next_return = model.predict(latest_scaled)[0]
    
    current_price = latest_data['Close'].values[0]
    predicted_price = current_price * (1 + next_return)
    
    print(f"\nPredicted Next Return: {next_return:.6f}")
    print(f"Current Price: ${current_price:.2f}")
    print(f"Predicted Price: ${predicted_price:.2f}")
    
    return model, scaler, features

def evaluate_on_time_period(trained_models, start_date, end_date):
    """
    Evaluate trained models on a specific historical time period
    
    Args:
        trained_models: Dictionary of trained models and their scalers
        start_date: Start date for evaluation period (format: YYYY-MM-DD)
        end_date: End date for evaluation period (format: YYYY-MM-DD)
        
    Returns:
        Dictionary of evaluation metrics for each model
    """
    print(f"\nEvaluating models on period: {start_date} to {end_date}")
    print("=" * 40)
    
    # Extract models from the dictionary
    rf_model = trained_models.get('rf_model')
    rf_scaler = trained_models.get('rf_scaler')
    
    gb_model = trained_models.get('gb_model')
    gb_scaler = trained_models.get('gb_scaler')
    
    ensemble_model = trained_models.get('ensemble_model')
    ensemble_scaler = trained_models.get('ensemble_scaler')
    
    high_acc_model = trained_models.get('high_acc_model')
    high_acc_scaler = trained_models.get('high_acc_scaler')
    high_acc_features = trained_models.get('high_acc_features')
    
    # Fetch SPY data for the specified period
    try:
        # Convert string dates to datetime
        start_datetime = pd.to_datetime(start_date)
        end_datetime = pd.to_datetime(end_date)
        
        # Fetch data using yfinance with explicit start and end dates
        print("Fetching historical data for the specified period...")
        spy = yf.Ticker("SPY")
        
        # For periods longer than 60 days, we need to use daily data
        # For shorter periods, we can try to use intraday data
        period_days = (end_datetime - start_datetime).days
        
        if period_days <= 60:
            df = spy.history(start=start_date, end=end_date, interval="30m")
            if df.empty or len(df) < 10:  # Not enough intraday data
                print("Not enough intraday data, falling back to daily data.")
                df = spy.history(start=start_date, end=end_date, interval="1d")
        else:
            df = spy.history(start=start_date, end=end_date, interval="1d")
        
        if df.empty:
            print("Error: No data available for the specified period.")
            return None
        
        print(f"Retrieved {len(df)} data points for the specified period.")
        
        # Preprocess data for standard models
        data = preprocess_data(df)
        
        if data.empty:
            print("Error: Failed to preprocess data.")
            return None
        
        # Create features and target for evaluation
        X, y = create_model_features(data)
        
        if X.empty or len(y) == 0:
            print("Error: Failed to create features.")
            return None
        
        # Results dictionary
        results = {
            'period': f"{start_date} to {end_date}",
            'data_points': len(df),
            'models': {}
        }
        
        # Evaluate Random Forest model
        if rf_model is not None and rf_scaler is not None:
            print("\nRandom Forest Model Evaluation:")
            print("-" * 30)
            
            # Scale features
            X_scaled = rf_scaler.transform(X)
            
            # Predict
            y_pred = rf_model.predict(X_scaled)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            
            print(f"RMSE: ${rmse:.2f}")
            print(f"MAE: ${mae:.2f}")
            print(f"R² Score: {r2:.4f}")
            
            # Calculate direction accuracy
            try:
                y_shifted = y.shift(1)
                direction_actual = (y > y_shifted).dropna()
                
                # Ensure arrays have the same length for comparison
                min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
                if min_len > 0:
                    direction_actual = direction_actual.iloc[:min_len]
                    test_shifted_vals = y_shifted.dropna().iloc[:min_len].values
                    direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
                    
                    if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                        direction_accuracy = (direction_actual.values == direction_pred).mean()
                        print(f"Direction Accuracy: {direction_accuracy:.4f}")
                    else:
                        direction_accuracy = None
                        print("Warning: Could not calculate direction accuracy due to length mismatch")
                else:
                    direction_accuracy = None
                    print("Warning: Not enough data to calculate direction accuracy")
            except Exception as e:
                direction_accuracy = None
                print(f"Error calculating direction accuracy: {e}")
            
            # Simulate trading
            final_capital, returns = simulate_trading(y, y_pred)
            print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
            
            # Store results
            results['models']['random_forest'] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'direction_accuracy': direction_accuracy,
                'trading_return': returns
            }
        
        # Evaluate Gradient Boosting model
        if gb_model is not None and gb_scaler is not None:
            print("\nGradient Boosting Model Evaluation:")
            print("-" * 30)
            
            # Scale features
            X_scaled = gb_scaler.transform(X)
            
            # Predict
            y_pred = gb_model.predict(X_scaled)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            
            print(f"RMSE: ${rmse:.2f}")
            print(f"MAE: ${mae:.2f}")
            print(f"R² Score: {r2:.4f}")
            
            # Calculate direction accuracy
            try:
                y_shifted = y.shift(1)
                direction_actual = (y > y_shifted).dropna()
                
                # Ensure arrays have the same length for comparison
                min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
                if min_len > 0:
                    direction_actual = direction_actual.iloc[:min_len]
                    test_shifted_vals = y_shifted.dropna().iloc[:min_len].values
                    direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
                    
                    if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                        direction_accuracy = (direction_actual.values == direction_pred).mean()
                        print(f"Direction Accuracy: {direction_accuracy:.4f}")
                    else:
                        direction_accuracy = None
                        print("Warning: Could not calculate direction accuracy due to length mismatch")
                else:
                    direction_accuracy = None
                    print("Warning: Not enough data to calculate direction accuracy")
            except Exception as e:
                direction_accuracy = None
                print(f"Error calculating direction accuracy: {e}")
            
            # Simulate trading
            final_capital, returns = simulate_trading(y, y_pred)
            print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
            
            # Store results
            results['models']['gradient_boosting'] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'direction_accuracy': direction_accuracy,
                'trading_return': returns
            }
        
        # Evaluate Ensemble model
        if ensemble_model is not None and ensemble_scaler is not None:
            print("\nEnsemble Model Evaluation:")
            print("-" * 30)
            
            # Scale features
            X_scaled = ensemble_scaler.transform(X)
            
            # Predict
            y_pred = ensemble_model.predict(X_scaled)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            mae = mean_absolute_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            
            print(f"RMSE: ${rmse:.2f}")
            print(f"MAE: ${mae:.2f}")
            print(f"R² Score: {r2:.4f}")
            
            # Calculate direction accuracy
            try:
                y_shifted = y.shift(1)
                direction_actual = (y > y_shifted).dropna()
                
                # Ensure arrays have the same length for comparison
                min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
                if min_len > 0:
                    direction_actual = direction_actual.iloc[:min_len]
                    test_shifted_vals = y_shifted.dropna().iloc[:min_len].values
                    direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
                    
                    if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                        direction_accuracy = (direction_actual.values == direction_pred).mean()
                        print(f"Direction Accuracy: {direction_accuracy:.4f}")
                    else:
                        direction_accuracy = None
                        print("Warning: Could not calculate direction accuracy due to length mismatch")
                else:
                    direction_accuracy = None
                    print("Warning: Not enough data to calculate direction accuracy")
            except Exception as e:
                direction_accuracy = None
                print(f"Error calculating direction accuracy: {e}")
            
            # Calculate accuracy at different thresholds
            thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
            threshold_accuracies = {}
            
            for threshold in thresholds:
                price_accuracy = ((np.abs(y_pred - y) / y) < threshold).mean()
                print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
                threshold_accuracies[f'{threshold*100}%'] = price_accuracy
            
            # Simulate trading
            final_capital, returns = simulate_trading(y, y_pred)
            print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
            
            # Store results
            results['models']['ensemble'] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'direction_accuracy': direction_accuracy,
                'threshold_accuracies': threshold_accuracies,
                'trading_return': returns
            }
        
        # Evaluate High Accuracy model
        if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None:
            print("\nHigh Accuracy Model Evaluation:")
            print("-" * 30)
            
            # This model requires special preprocessing
            high_acc_data = df.copy()
            
            # Calculate returns
            high_acc_data['return_next'] = high_acc_data['Close'].pct_change(-1)
            high_acc_data['return'] = high_acc_data['Close'].pct_change()
            
            # Add momentum features
            for i in [1, 2, 3, 5]:
                high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
                high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
            
            # Add technical indicators
            high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
            high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
            high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
            
            # Volatility features
            high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
            high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
            
            # Time features
            if hasattr(high_acc_data.index, 'hour'):
                high_acc_data['Hour'] = high_acc_data.index.hour
                high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
            
            # Drop NaN values
            high_acc_data = high_acc_data.dropna()
            
            if high_acc_data.empty:
                print("Error: No data available after high accuracy preprocessing.")
                results['models']['high_accuracy'] = {
                    'error': 'No data available after preprocessing'
                }
            else:
                # Make sure we have all required features
                missing_features = [f for f in high_acc_features if f not in high_acc_data.columns]
                for feature in missing_features:
                    high_acc_data[feature] = 0  # Default value for missing features
                
                # Extract features and target
                X_high_acc = high_acc_data[high_acc_features]
                y_high_acc = high_acc_data['return_next']
                
                # Scale features
                X_high_acc_scaled = high_acc_scaler.transform(X_high_acc)
                
                # Predict returns
                y_pred_return = high_acc_model.predict(X_high_acc_scaled)
                
                # Convert return predictions to price predictions for evaluation
                close_prices = high_acc_data['Close'].values
                y_pred_prices = np.zeros_like(y_pred_return)
                
                for i in range(len(y_pred_return)):
                    if i < len(close_prices) - 1:
                        y_pred_prices[i] = close_prices[i] * (1 + y_pred_return[i])
                
                # Calculate metrics comparing predicted vs actual returns
                rmse_return = np.sqrt(mean_squared_error(y_high_acc, y_pred_return))
                mae_return = mean_absolute_error(y_high_acc, y_pred_return)
                r2_return = r2_score(y_high_acc, y_pred_return)
                
                print(f"Return RMSE: {rmse_return:.6f}")
                print(f"Return MAE: {mae_return:.6f}")
                print(f"Return R² Score: {r2_return:.4f}")
                
                # Direction accuracy
                try:
                    direction_actual = np.sign(y_high_acc)
                    direction_pred = np.sign(y_pred_return)
                    
                    # Ensure equal lengths
                    min_len = min(len(direction_actual), len(direction_pred))
                    direction_actual = direction_actual[:min_len]
                    direction_pred = direction_pred[:min_len]
                    
                    if len(direction_actual) > 0 and len(direction_pred) > 0:
                        direction_accuracy = (direction_actual == direction_pred).mean()
                        print(f"Direction Accuracy: {direction_accuracy:.4f}")
                    else:
                        direction_accuracy = None
                        print("Warning: Could not calculate direction accuracy")
                except Exception as e:
                    direction_accuracy = None
                    print(f"Error calculating direction accuracy: {e}")
                
                # Calculate accuracy at different thresholds for return prediction
                bin_width = 0.0005  # 0.05% bins
                thresholds = [bin_width, bin_width*2, bin_width*4, bin_width*8, 0.001, 0.002]
                threshold_accuracies = {}
                
                for threshold in thresholds:
                    within_threshold = np.abs(y_pred_return - y_high_acc) <= threshold
                    threshold_accuracy = within_threshold.mean()
                    print(f"Return Prediction Accuracy (within {threshold*100:.3f}%): {threshold_accuracy:.4f}")
                    threshold_accuracies[f'{threshold*100:.3f}%'] = threshold_accuracy
                
                # Simulate trading based on direction prediction
                signals = np.zeros(len(high_acc_data))
                position = 0
                
                for i in range(1, len(y_pred_return)):
                    # Buy signal (predicted return is positive)
                    if y_pred_return[i-1] > 0 and position == 0:
                        signals[i] = 1
                        position = 1
                    # Sell signal (predicted return is negative)
                    elif y_pred_return[i-1] < 0 and position == 1:
                        signals[i] = -1
                        position = 0
                
                # Calculate trading returns
                prices = high_acc_data['Close'].values
                cash = 10000  # Initial capital
                holdings = 0
                
                for i in range(len(signals)):
                    if signals[i] == 1:  # Buy
                        shares = cash / prices[i]
                        holdings = shares * prices[i]
                        cash = 0
                    elif signals[i] == -1:  # Sell
                        cash = holdings * (prices[i] / prices[i-1])
                        holdings = 0
                
                # Calculate final capital and returns
                final_capital = cash + holdings
                if i < len(prices):
                    final_capital += holdings * (prices[-1] / prices[i])
                    
                returns = ((final_capital - 10000) / 10000) * 100
                print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
                
                # Store results
                results['models']['high_accuracy'] = {
                    'rmse_return': rmse_return,
                    'mae_return': mae_return,
                    'r2_return': r2_return,
                    'direction_accuracy': direction_accuracy,
                    'threshold_accuracies': threshold_accuracies,
                    'trading_return': returns
                }
        
        # Compare models
        print("\nModel Comparison:")
        print("-" * 30)
        
        # Compare direction accuracy
        direction_accuracies = {}
        for model_name, model_results in results['models'].items():
            if 'direction_accuracy' in model_results and model_results['direction_accuracy'] is not None:
                direction_accuracies[model_name] = model_results['direction_accuracy']
        
        if direction_accuracies:
            best_direction_model = max(direction_accuracies.items(), key=lambda x: x[1])
            print(f"Best Direction Accuracy: {best_direction_model[0]} ({best_direction_model[1]:.4f})")
        
        # Compare trading returns
        trading_returns = {}
        for model_name, model_results in results['models'].items():
            if 'trading_return' in model_results:
                trading_returns[model_name] = model_results['trading_return']
        
        if trading_returns:
            best_trading_model = max(trading_returns.items(), key=lambda x: x[1])
            print(f"Best Trading Return: {best_trading_model[0]} ({best_trading_model[1]:.2f}%)")
        
        return results
        
    except Exception as e:
        print(f"Error in evaluation on time period: {e}")
        return None
    import time
    from datetime import datetime, timedelta
    
    print("\nStarting Real-Time Prediction Mode")
    print("=" * 40)
    print(f"Interval: {interval} seconds")
    print("Press Ctrl+C to stop")
    print("=" * 40)
    
    # Extract models from the dictionary
    rf_model = trained_models.get('rf_model')
    rf_scaler = trained_models.get('rf_scaler')
    
    gb_model = trained_models.get('gb_model')
    gb_scaler = trained_models.get('gb_scaler')
    
    ensemble_model = trained_models.get('ensemble_model')
    ensemble_scaler = trained_models.get('ensemble_scaler')
    
    high_acc_model = trained_models.get('high_acc_model')
    high_acc_scaler = trained_models.get('high_acc_scaler')
    high_acc_features = trained_models.get('high_acc_features')
    
    try:
        while True:
            # Get current time
            current_time = datetime.now()
            print(f"\nTime: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check if market is open (9:30 AM to 4:00 PM Eastern Time, Monday to Friday)
            # This is a simplified check - add more detailed logic if needed
            market_open = True
            if current_time.weekday() >= 5:  # Saturday or Sunday
                market_open = False
            
            if current_time.hour < 9 or (current_time.hour == 9 and current_time.minute < 30) or current_time.hour >= 16:
                market_open = False
                
            if not market_open:
                print("Market is currently closed. Running in simulation mode.")
            
            # Fetch latest data
            try:
                # For real-time, we fetch 5-day data with 1-minute intervals 
                # (or 5-minute intervals depending on what's available)
                df = fetch_spy_data(period="5d", interval="1m")
                if df.empty:
                    print("Warning: No data retrieved. Trying 5m interval...")
                    df = fetch_spy_data(period="5d", interval="5m")
                
                if df.empty:
                    print("Error: Could not fetch recent data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Process data for standard models
                data = preprocess_data(df)
                if data.empty:
                    print("Error: Could not preprocess data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Get latest prices for display
                latest_price = df['Close'].iloc[-1]
                price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                pct_change = (price_change / df['Close'].iloc[-2]) * 100
                
                print(f"Current SPY Price: ${latest_price:.2f} ({pct_change:+.2f}%)")
                
                # Make predictions with different models
                print("\nModel Predictions (30-minute horizon):")
                print("-" * 40)
                
                # Common features for standard models
                X_latest = create_model_features(data.iloc[-1:])
                
                if not X_latest[0].empty:
                    # Random Forest prediction
                    if rf_model is not None and rf_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = rf_scaler.transform(latest_features)
                        rf_pred = rf_model.predict(latest_scaled)[0]
                        rf_change = rf_pred - latest_price
                        rf_pct = (rf_change / latest_price) * 100
                        print(f"Random Forest: ${rf_pred:.2f} ({rf_pct:+.2f}%)")
                    
                    # Gradient Boosting prediction
                    if gb_model is not None and gb_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = gb_scaler.transform(latest_features)
                        gb_pred = gb_model.predict(latest_scaled)[0]
                        gb_change = gb_pred - latest_price
                        gb_pct = (gb_change / latest_price) * 100
                        print(f"Gradient Boosting: ${gb_pred:.2f} ({gb_pct:+.2f}%)")
                    
                    # Ensemble prediction
                    if ensemble_model is not None and ensemble_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = ensemble_scaler.transform(latest_features)
                        ensemble_pred = ensemble_model.predict(latest_scaled)[0]
                        ensemble_change = ensemble_pred - latest_price
                        ensemble_pct = (ensemble_change / latest_price) * 100
                        print(f"Ensemble Model: ${ensemble_pred:.2f} ({ensemble_pct:+.2f}%)")
                
                # High Accuracy model prediction
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None:
                    # Special preprocessing for high accuracy model
                    high_acc_data = df.copy()
                    
                    # Calculate returns
                    high_acc_data['return'] = high_acc_data['Close'].pct_change()
                    
                    # Add momentum features
                    for i in [1, 2, 3, 5]:
                        high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
                        high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
                    
                    # Add technical indicators
                    high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
                    high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
                    high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
                    
                    # Volatility features
                    high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
                    high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
                    
                    # Time features
                    if hasattr(high_acc_data.index, 'hour'):
                        high_acc_data['Hour'] = high_acc_data.index.hour
                        high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
                    
                    high_acc_data = high_acc_data.dropna()
                    
                    if not high_acc_data.empty:
                        # Get latest features for high accuracy model
                        latest_high_acc = high_acc_data.iloc[-1:].copy()
                        
                        # Make sure we have all required features
                        missing_features = [f for f in high_acc_features if f not in latest_high_acc.columns]
                        if missing_features:
                            for feature in missing_features:
                                latest_high_acc[feature] = 0  # Default value for missing features
                        
                        # Extract only the features we need
                        latest_features = latest_high_acc[high_acc_features]
                        
                        # Scale and predict
                        latest_scaled = high_acc_scaler.transform(latest_features)
                        high_acc_return = high_acc_model.predict(latest_scaled)[0]
                        high_acc_pred = latest_price * (1 + high_acc_return)
                        high_acc_change = high_acc_pred - latest_price
                        high_acc_pct = (high_acc_change / latest_price) * 100
                        
                        print(f"High Accuracy Model: ${high_acc_pred:.2f} ({high_acc_pct:+.2f}%)")
                
                # Consensus prediction (average of all valid predictions)
                valid_predictions = []
                
                if rf_model is not None and rf_scaler is not None:
                    valid_predictions.append(rf_pred)
                
                if gb_model is not None and gb_scaler is not None:
                    valid_predictions.append(gb_pred)
                
                if ensemble_model is not None and ensemble_scaler is not None:
                    valid_predictions.append(ensemble_pred)
                
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None and 'high_acc_pred' in locals():
                    valid_predictions.append(high_acc_pred)
                
                if valid_predictions:
                    consensus_pred = sum(valid_predictions) / len(valid_predictions)
                    consensus_change = consensus_pred - latest_price
                    consensus_pct = (consensus_change / latest_price) * 100
                    
                    print(f"Consensus Prediction: ${consensus_pred:.2f} ({consensus_pct:+.2f}%)")
                    
                    # Trading signal
                    if consensus_pct > 0.1:
                        signal = "BUY"
                    elif consensus_pct < -0.1:
                        signal = "SELL"
                    else:
                        signal = "HOLD"
                    
                    print(f"Trading Signal: {signal}")
                
            except Exception as e:
                print(f"Error in prediction cycle: {e}")
            
            # Wait for next interval
            print(f"\nWaiting {interval} seconds for next update...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nReal-time prediction stopped by user.")
    except Exception as e:
        print(f"\nError in real-time prediction: {e}")


def real_time_prediction(trained_models, interval=60):
    """
    Get real-time predictions every specified interval
    
    Args:
        trained_models: Dictionary of trained models and their scalers
        interval: Time interval in seconds between predictions (default: 60 seconds)
    """
    import time
    from datetime import datetime, timedelta
    
    print("\nStarting Real-Time Prediction Mode")
    print("=" * 40)
    print(f"Interval: {interval} seconds")
    print("Press Ctrl+C to stop")
    print("=" * 40)
    
    # Extract models from the dictionary
    rf_model = trained_models.get('rf_model')
    rf_scaler = trained_models.get('rf_scaler')
    
    gb_model = trained_models.get('gb_model')
    gb_scaler = trained_models.get('gb_scaler')
    
    ensemble_model = trained_models.get('ensemble_model')
    ensemble_scaler = trained_models.get('ensemble_scaler')
    
    high_acc_model = trained_models.get('high_acc_model')
    high_acc_scaler = trained_models.get('high_acc_scaler')
    high_acc_features = trained_models.get('high_acc_features')
    
    try:
        while True:
            # Get current time
            current_time = datetime.now()
            print(f"\nTime: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check if market is open (9:30 AM to 4:00 PM Eastern Time, Monday to Friday)
            # This is a simplified check - add more detailed logic if needed
            market_open = True
            if current_time.weekday() >= 5:  # Saturday or Sunday
                market_open = False
            
            if current_time.hour < 9 or (current_time.hour == 9 and current_time.minute < 30) or current_time.hour >= 16:
                market_open = False
                
            if not market_open:
                print("Market is currently closed. Running in simulation mode.")
            
            # Fetch latest data
            try:
                # For real-time, we fetch 5-day data with 1-minute intervals 
                # (or 5-minute intervals depending on what's available)
                df = fetch_spy_data(period="5d", interval="1m")
                if df.empty:
                    print("Warning: No data retrieved. Trying 5m interval...")
                    df = fetch_spy_data(period="5d", interval="5m")
                
                if df.empty:
                    print("Error: Could not fetch recent data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Process data for standard models
                data = preprocess_data(df)
                if data.empty:
                    print("Error: Could not preprocess data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Get latest prices for display
                latest_price = df['Close'].iloc[-1]
                price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                pct_change = (price_change / df['Close'].iloc[-2]) * 100
                
                print(f"Current SPY Price: ${latest_price:.2f} ({pct_change:+.2f}%)")
                
                # Make predictions with different models
                print("\nModel Predictions (30-minute horizon):")
                print("-" * 40)
                
                # Common features for standard models
                X_latest = create_model_features(data.iloc[-1:])
                
                if not X_latest[0].empty:
                    # Random Forest prediction
                    if rf_model is not None and rf_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = rf_scaler.transform(latest_features)
                        rf_pred = rf_model.predict(latest_scaled)[0]
                        rf_change = rf_pred - latest_price
                        rf_pct = (rf_change / latest_price) * 100
                        print(f"Random Forest: ${rf_pred:.2f} ({rf_pct:+.2f}%)")
                    
                    # Gradient Boosting prediction
                    if gb_model is not None and gb_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = gb_scaler.transform(latest_features)
                        gb_pred = gb_model.predict(latest_scaled)[0]
                        gb_change = gb_pred - latest_price
                        gb_pct = (gb_change / latest_price) * 100
                        print(f"Gradient Boosting: ${gb_pred:.2f} ({gb_pct:+.2f}%)")
                    
                    # Ensemble prediction
                    if ensemble_model is not None and ensemble_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = ensemble_scaler.transform(latest_features)
                        ensemble_pred = ensemble_model.predict(latest_scaled)[0]
                        ensemble_change = ensemble_pred - latest_price
                        ensemble_pct = (ensemble_change / latest_price) * 100
                        print(f"Ensemble Model: ${ensemble_pred:.2f} ({ensemble_pct:+.2f}%)")
                
                # High Accuracy model prediction
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None:
                    # Special preprocessing for high accuracy model
                    high_acc_data = df.copy()
                    
                    # Calculate returns
                    high_acc_data['return'] = high_acc_data['Close'].pct_change()
                    
                    # Add momentum features
                    for i in [1, 2, 3, 5]:
                        high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
                        high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
                    
                    # Add technical indicators
                    high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
                    high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
                    high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
                    
                    # Volatility features
                    high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
                    high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
                    
                    # Time features
                    if hasattr(high_acc_data.index, 'hour'):
                        high_acc_data['Hour'] = high_acc_data.index.hour
                        high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
                    
                    high_acc_data = high_acc_data.dropna()
                    
                    if not high_acc_data.empty:
                        # Get latest features for high accuracy model
                        latest_high_acc = high_acc_data.iloc[-1:].copy()
                        
                        # Make sure we have all required features
                        missing_features = [f for f in high_acc_features if f not in latest_high_acc.columns]
                        if missing_features:
                            for feature in missing_features:
                                latest_high_acc[feature] = 0  # Default value for missing features
                        
                        # Extract only the features we need
                        latest_features = latest_high_acc[high_acc_features]
                        
                        # Scale and predict
                        latest_scaled = high_acc_scaler.transform(latest_features)
                        high_acc_return = high_acc_model.predict(latest_scaled)[0]
                        high_acc_pred = latest_price * (1 + high_acc_return)
                        high_acc_change = high_acc_pred - latest_price
                        high_acc_pct = (high_acc_change / latest_price) * 100
                        
                        print(f"High Accuracy Model: ${high_acc_pred:.2f} ({high_acc_pct:+.2f}%)")
                
                # Consensus prediction (average of all valid predictions)
                valid_predictions = []
                
                if rf_model is not None and rf_scaler is not None:
                    valid_predictions.append(rf_pred)
                
                if gb_model is not None and gb_scaler is not None:
                    valid_predictions.append(gb_pred)
                
                if ensemble_model is not None and ensemble_scaler is not None:
                    valid_predictions.append(ensemble_pred)
                
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None and 'high_acc_pred' in locals():
                    valid_predictions.append(high_acc_pred)
                
                if valid_predictions:
                    consensus_pred = sum(valid_predictions) / len(valid_predictions)
                    consensus_change = consensus_pred - latest_price
                    consensus_pct = (consensus_change / latest_price) * 100
                    
                    print(f"Consensus Prediction: ${consensus_pred:.2f} ({consensus_pct:+.2f}%)")
                    
                    # Trading signal
                    if consensus_pct > 0.1:
                        signal = "BUY"
                    elif consensus_pct < -0.1:
                        signal = "SELL"
                    else:
                        signal = "HOLD"
                    
                    print(f"Trading Signal: {signal}")
                
            except Exception as e:
                print(f"Error in prediction cycle: {e}")
            
            # Wait for next interval
            print(f"\nWaiting {interval} seconds for next update...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nReal-time prediction stopped by user.")
    except Exception as e:
        print(f"\nError in real-time prediction: {e}")




if __name__ == "__main__":
    print("SPY 30-Minute Price Prediction")
    print("=" * 30)
    
    # Get data - limited to 60 days for 30-min data due to Yahoo API limitations
    df = fetch_spy_data(period="60d", interval="30m")
    
    if not df.empty:
        # Make a copy of the original data
        df_orig = df.copy()
        
        # Preprocess data
        data = preprocess_data(df)
        
        if not data.empty:
            # Create features
            X, y = create_model_features(data)
            
            # Dictionary to store trained models
            trained_models = {}
            
            if not X.empty and len(y) > 0:
                print("\nBasic Random Forest Model")
                print("=" * 30)
                rf_model, rf_scaler, rf_X_test, rf_y_test, rf_y_pred = train_model(X, y)
                trained_models['rf_model'] = rf_model
                trained_models['rf_scaler'] = rf_scaler
                
                print("\nEnhanced Gradient Boosting Model")
                print("=" * 30)
                gb_model, gb_scaler, gb_X_test, gb_y_test, gb_y_pred = enhance_model(X, y)
                trained_models['gb_model'] = gb_model
                trained_models['gb_scaler'] = gb_scaler
                
                print("\nAdvanced Ensemble Model")
                print("=" * 30)
                ensemble_model, ensemble_scaler, ensemble_X_test, ensemble_y_test, ensemble_y_pred = advanced_ensemble_prediction(X, y)
                trained_models['ensemble_model'] = ensemble_model
                trained_models['ensemble_scaler'] = ensemble_scaler
                
                print("\nSliding Window Backtest")
                print("=" * 30)
                sliding_window_backtest(data)
                
                print("\nMajority Vote Ensemble")
                print("=" * 30)
                majority_model, majority_scaler, majority_X_test, majority_y_test = majority_vote_ensemble(data)
                
                # Special high-accuracy model focusing on range prediction
                high_acc_model, high_acc_scaler, high_acc_features = high_accuracy_prediction(df_orig)
                trained_models['high_acc_model'] = high_acc_model
                trained_models['high_acc_scaler'] = high_acc_scaler
                trained_models['high_acc_features'] = high_acc_features
                
                print("\nPrediction for next 30 minutes")
                print("=" * 30)
                if gb_model is not None and gb_scaler is not None:
                    next_price = predict_next_half_hour(gb_model, gb_scaler, data)
                else:
                    print("Cannot make prediction due to model training failure")
                
                # Evaluate on specific time period if requested
                while True:
                    run_evaluation = input("\nWould you like to evaluate models on a specific time period? (y/n): ")
                    if run_evaluation.lower() != 'y':
                        break
                    
                    start_date = input("Enter start date (YYYY-MM-DD): ")
                    end_date = input("Enter end date (YYYY-MM-DD): ")
                    
                    try:
                        # Validate dates
                        pd.to_datetime(start_date)
                        pd.to_datetime(end_date)
                        
                        # Run evaluation
                        evaluation_results = evaluate_on_time_period(trained_models, start_date, end_date)
                        
                    except ValueError as e:
                        print(f"Invalid date format: {e}")
                        continue
                
                # Ask if user wants real-time predictions
                run_realtime = input("\nWould you like to run real-time predictions? (y/n): ")
                if run_realtime.lower() == 'y':
                    real_time_prediction(trained_models, interval=60)  # Update every 60 seconds
            else:
                print("Error: Failed to create features")
        else:
            print("Error: Failed to preprocess data")
    else:
        print("Error: Failed to fetch SPY data")

exit(0)

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def fetch_spy_data(period="60d", interval="30m"):
    """
    Fetch SPY stock data using Yahoo Finance API with proper error handling
    
    Args:
        period: Time period to fetch data for (default: 60d to comply with Yahoo limitations)
        interval: Time interval for the data points
        
    Returns:
        DataFrame containing historical SPY data
    """
    try:
        # Yahoo only allows intraday data for the last 60 days
        spy = yf.Ticker("SPY")
        df = spy.history(period=period, interval=interval)
        
        if df.empty:
            print(f"No data retrieved. Trying alternative approach...")
            # Alternative: Get data for the last 60 days with explicit dates
            end_date = datetime.now()
            start_date = end_date - timedelta(days=60)
            df = spy.history(start=start_date, end=end_date, interval=interval)
        
        print(f"Retrieved {len(df)} rows of SPY data")
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        # If 30m fails, try with 1h data as fallback
        try:
            print("Attempting to fetch hourly data instead...")
            df = spy.history(period="60d", interval="1h")
            print(f"Retrieved {len(df)} rows of hourly SPY data")
            return df
        except Exception as e2:
            print(f"Error fetching hourly data: {e2}")
            # Last resort: use daily data
            print("Attempting to fetch daily data...")
            df = spy.history(period="2y", interval="1d")
            print(f"Retrieved {len(df)} rows of daily SPY data")
            return df

def preprocess_data(df):
    """
    Preprocess the stock data for model training
    
    Args:
        df: DataFrame containing stock data
        
    Returns:
        Processed DataFrame with additional features
    """
    # Create a copy to avoid modifying the original
    data = df.copy()
    
    if data.empty:
        print("Error: Empty dataframe provided to preprocess_data")
        return pd.DataFrame()
    
    # Calculate returns
    data['returns'] = data['Close'].pct_change()
    
    # Add technical indicators
    # Moving averages
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    
    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    std = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + 2 * std
    data['BB_lower'] = data['BB_middle'] - 2 * std
    
    # MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    # Volume features
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
    
    # Volatility
    data['Volatility'] = data['returns'].rolling(window=10).std()
    
    # Target: next period close price
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Add time-based features
    data['Hour'] = data.index.hour
    data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def create_model_features(data):
    """
    Create features and target variables for model training
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        X: Features for model
        y: Target variable (next close price)
    """
    # Check if dataframe is empty
    if data.empty:
        print("Error: Empty dataframe provided to create_model_features")
        return pd.DataFrame(), pd.Series()
    
    # Features - ensure we only use columns that actually exist in the dataframe
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in data.columns]
    
    X = data[features]
    y = data['Next_Close']
    
    print(f"Created features dataset with {X.shape[0]} rows and {X.shape[1]} columns")
    
    return X, y

def simulate_trading(y_test, y_pred, initial_capital=10000):
    """
    Simulate trading based on model predictions
    
    Args:
        y_test: Actual prices
        y_pred: Predicted prices
        initial_capital: Starting capital
        
    Returns:
        final_capital: Ending capital
        returns: Percentage return
    """
    capital = initial_capital
    position = 0  # 0 = no position, 1 = long
    
    # Convert to series if numpy array
    if isinstance(y_test, np.ndarray):
        y_test = pd.Series(y_test)
    
    # Create signals based on predicted price movement
    signals = np.zeros(len(y_test))
    
    # Generate buy/sell signals
    for i in range(1, len(y_pred)):
        # Buy signal (predicted price will go up)
        if y_pred[i] > y_test.iloc[i-1] and position == 0:
            signals[i] = 1
            position = 1
        # Sell signal (predicted price will go down)
        elif y_pred[i] < y_test.iloc[i-1] and position == 1:
            signals[i] = -1
            position = 0
    
    # Calculate returns from signals
    prices = y_test.values
    cash = initial_capital
    holdings = 0
    
    for i in range(len(signals)):
        if signals[i] == 1:  # Buy
            shares = cash / prices[i]
            holdings = shares * prices[i]
            cash = 0
        elif signals[i] == -1:  # Sell
            cash = holdings * (prices[i] / prices[i-1])
            holdings = 0
    
    # Calculate final capital
    final_capital = cash + holdings
    returns = ((final_capital - initial_capital) / initial_capital) * 100
    
    return final_capital, returns

def train_model(X, y):
    """
    Train a Random Forest model for price prediction
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Trained model and scaler
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to train_model")
        return None, None, None, None, None
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
    if min_len > 0:
        try:
            direction_actual = direction_actual.iloc[:min_len]
            test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
            direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
            
            if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                direction_correct = (direction_actual.values == direction_pred).mean()
                print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
            else:
                print("Warning: Could not calculate direction accuracy due to length mismatch")
        except Exception as e:
            print(f"Error calculating direction accuracy: {e}")
            print(f"direction_actual shape: {direction_actual.shape if hasattr(direction_actual, 'shape') else 'N/A'}")
            print(f"y_pred shape: {y_pred.shape if hasattr(y_pred, 'shape') else len(y_pred)}")
    else:
        print("Warning: Not enough data to calculate direction accuracy")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return model, scaler, X_test, y_test, y_pred

def enhance_model(X, y):
    """
    Enhanced version of the model with better features and hyperparameters
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to enhance_model")
        return None, None, None, None, None
    
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Add time-based features if they don't exist
    X_enhanced = X.copy()
    
    if 'Hour' not in X_enhanced.columns and hasattr(X_enhanced.index, 'hour'):
        X_enhanced['Hour'] = X_enhanced.index.hour
    
    if 'DayOfWeek' not in X_enhanced.columns and hasattr(X_enhanced.index, 'dayofweek'):
        X_enhanced['DayOfWeek'] = X_enhanced.index.dayofweek
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_enhanced, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use optimized hyperparameters
    gb = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    
    gb.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = gb.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Enhanced Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
    if min_len > 0:
        try:
            direction_actual = direction_actual.iloc[:min_len]
            test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
            direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
            
            if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                direction_correct = (direction_actual.values == direction_pred).mean()
                print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
            else:
                print("Warning: Could not calculate direction accuracy due to length mismatch")
        except Exception as e:
            print(f"Error calculating direction accuracy: {e}")
    else:
        print("Warning: Not enough data to calculate direction accuracy")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return gb, scaler, X_test, y_test, y_pred

def advanced_ensemble_prediction(X, y):
    """
    Advanced ensemble approach combining multiple models
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to advanced_ensemble_prediction")
        return None, None, None, None, None
        
    # For more stable models, first handle any extreme outliers
    from scipy import stats
    
    # Create a copy to avoid modifying the original
    X_ensemble = X.copy()
    
    # Apply clipping to features to handle extreme values
    for col in X_ensemble.columns:
        if X_ensemble[col].dtype in [np.float64, np.int64]:
            # Remove extreme outliers (beyond 3 std deviations)
            z_scores = stats.zscore(X_ensemble[col], nan_policy='omit')
            abs_z_scores = np.abs(z_scores)
            X_ensemble[col] = X_ensemble[col].mask(abs_z_scores > 3, X_ensemble[col].median())
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_ensemble, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define base models
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
        ('gb', RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('ridge', Ridge(alpha=1.0))
    ]
    
    # Create voting ensemble (simpler than stacking)
    voting_ensemble = VotingRegressor(
        estimators=base_models,
        weights=[1, 1, 0.5, 0.5]  # Give more weight to tree-based models
    )
    
    # Train the ensemble
    voting_ensemble.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = voting_ensemble.predict(X_test_scaled)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Advanced Ensemble Model Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1)
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
        
        if len(direction_actual) > 0:
            direction_correct = (direction_actual == direction_pred).mean()
            print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within different thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return voting_ensemble, scaler, X_test, y_test, y_pred

def predict_next_half_hour(model, scaler, latest_data=None):
    """
    Predict the SPY price for the next 30 minutes
    
    Args:
        model: Trained model
        scaler: Feature scaler
        latest_data: Optional latest data to use for prediction
        
    Returns:
        Predicted price for the next 30 minutes
    """
    if model is None or scaler is None:
        print("Error: Model or scaler is None")
        return None
    
    if latest_data is None:
        # Fetch the latest data
        df = fetch_spy_data(period="5d", interval="30m")
        latest_data = preprocess_data(df)
    
    if latest_data.empty:
        print("Error: No data available for prediction")
        return None
    
    # We need the latest data point that has all features calculated
    latest_point = latest_data.iloc[-1:].copy()
    
    # Extract features for prediction
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in latest_point.columns]
    
    # Scale the features
    latest_features = latest_point[features]
    latest_scaled = scaler.transform(latest_features)
    
    # Make prediction
    predicted_price = model.predict(latest_scaled)[0]
    current_price = latest_point['Close'].values[0]
    
    # Calculate price change and percentage
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current SPY Price: ${current_price:.2f}")
    print(f"Predicted SPY Price (30 min): ${predicted_price:.2f}")
    print(f"Predicted Change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    return predicted_price

def sliding_window_backtest(data, window_size=20, test_size=5):
    """
    Perform sliding window backtest to evaluate model consistency
    
    Args:
        data: Preprocessed DataFrame
        window_size: Number of periods for training
        test_size: Number of periods for testing
        
    Returns:
        Mean direction accuracy, mean price accuracy
    """
    if data.empty:
        print("Error: Empty dataframe provided to sliding_window_backtest")
        return 0, 0
    
    # Make a copy to avoid modifying the original
    data_copy = data.copy()
    
    n_samples = len(data_copy)
    n_windows = (n_samples - window_size - test_size) // test_size
    
    if n_windows <= 0:
        print("Error: Not enough data for sliding window test")
        return 0, 0
        
    print(f"Performing {n_windows} sliding window tests")
    
    direction_accuracies = []
    price_accuracies = []
    
    for i in range(n_windows):
        start_idx = i * test_size
        train_end_idx = start_idx + window_size
        test_end_idx = train_end_idx + test_size
        
        # Get train/test data
        train_data = data_copy.iloc[start_idx:train_end_idx]
        test_data = data_copy.iloc[train_end_idx:test_end_idx]
        
        # Features and target
        X_train, y_train = create_model_features(train_data)
        X_test, y_test = create_model_features(test_data)
        
        if X_train.empty or X_test.empty:
            continue
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
    # Direction accuracy
    if len(y_test) > 1:
        y_test_shifted = y_test.shift(1)
        direction_actual = (y_test > y_test_shifted).dropna()
        
        # Ensure arrays have the same length for comparison
        min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
        if min_len > 0:
            try:
                direction_actual = direction_actual.iloc[:min_len]
                test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
                direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
                
                if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                    direction_accuracy = (direction_actual.values == direction_pred).mean()
                    direction_accuracies.append(direction_accuracy)
                else:
                    print("Warning: Could not calculate direction accuracy due to length mismatch")
            except Exception as e:
                print(f"Error calculating direction accuracy: {e}")
        else:
            print("Warning: Not enough data to calculate direction accuracy")
        
        # Price accuracy (within 0.1%)
        threshold = 0.001
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        price_accuracies.append(price_accuracy)
    
    # Calculate mean metrics
    mean_direction_accuracy = np.mean(direction_accuracies) if direction_accuracies else 0
    mean_price_accuracy = np.mean(price_accuracies) if price_accuracies else 0
    
    print(f"Sliding Window Backtest Results:")
    print(f"Mean Direction Accuracy: {mean_direction_accuracy:.4f}")
    print(f"Mean Price Accuracy (within 0.1%): {mean_price_accuracy:.4f}")
    
    return mean_direction_accuracy, mean_price_accuracy

def majority_vote_ensemble(data):
    """
    Ensemble that uses majority voting for direction prediction
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        Ensemble model and metrics
    """
    if data.empty:
        print("Error: Empty dataframe provided to majority_vote_ensemble")
        return None, None, None, None
    
    # Create features
    X, y = create_model_features(data)
    
    if X.empty or len(y) == 0:
        return None, None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocess
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = [
        RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        RandomForestRegressor(n_estimators=100, max_depth=5, random_state=43),
        RandomForestRegressor(n_estimators=200, max_depth=8, random_state=44),
        RandomForestRegressor(n_estimators=50, max_depth=12, random_state=45),
        RandomForestRegressor(n_estimators=150, max_depth=7, random_state=46)
    ]
    
    for i, model in enumerate(models):
        model.fit(X_train_scaled, y_train)
        print(f"Model {i+1} trained")
    
    # Make predictions
    y_preds = [model.predict(X_test_scaled) for model in models]
    
    # Convert to direction predictions
    y_test_shifted = y_test.shift(1)
    direction_preds = []
    
    # Determine minimum length to avoid index errors
    min_test_len = len(y_test_shifted.dropna())
    
    for y_pred in y_preds:
        # For each model, predict if price will go up or down
        if len(y_test) > 1 and len(y_pred) > 1:
            pred_len = min(min_test_len, len(y_pred)-1)
            if pred_len > 0:
                direction_pred = (y_pred[1:pred_len+1] > y_test_shifted.dropna().iloc[:pred_len].values)
                direction_preds.append(direction_pred)
    
    if not direction_preds:
        print("Error: No valid direction predictions")
        return None, None, None, None
    
    # Take majority vote for direction
    direction_votes = np.array(direction_preds)
    majority_direction = np.mean(direction_votes, axis=0) >= 0.5
    
    # Calculate accuracy
    try:
        direction_actual = (y_test > y_test_shifted).dropna()
        
        # Ensure arrays have the same length for comparison
        min_len = min(len(direction_actual), len(majority_direction))
        if min_len > 0:
            direction_actual = direction_actual.iloc[:min_len]
            majority_direction_trimmed = majority_direction[:min_len]
            
            if len(direction_actual) > 0 and len(majority_direction_trimmed) == len(direction_actual):
                direction_accuracy = (direction_actual.values == majority_direction_trimmed).mean()
                print(f"Majority Vote Direction Accuracy: {direction_accuracy:.4f}")
    except Exception as e:
        print(f"Error calculating majority vote accuracy: {e}")
    
    # Use average prediction for price
    ensemble_y_pred = np.mean(y_preds, axis=0)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_y_pred))
    mae = mean_absolute_error(y_test, ensemble_y_pred)
    
    print(f"Ensemble RMSE: ${rmse:.2f}")
    print(f"Ensemble MAE: ${mae:.2f}")
    
    # Calculate price accuracy thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(ensemble_y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Create a wrapper class to handle the ensemble
    class EnsembleModel:
        def __init__(self, models, scaler):
            self.models = models
            self.scaler = scaler
        
        def predict(self, X):
            # Scale if not already scaled
            if not isinstance(X, np.ndarray):
                X = self.scaler.transform(X)
            
            # Get predictions from all models
            preds = [model.predict(X) for model in self.models]
            
            # Return average prediction
            return np.mean(preds, axis=0)
    
    ensemble = EnsembleModel(models, scaler)
    
    return ensemble, scaler, X_test, y_test

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index"""
    deltas = np.diff(prices)
    seed = deltas[:window+1]
    up = seed[seed>=0].sum()/window
    down = -seed[seed<0].sum()/window
    rs = up/down
    rsi = np.zeros_like(prices)
    rsi[:window] = 100. - 100./(1.+rs)

    for i in range(window, len(prices)):
        delta = deltas[i-1]
        if delta > 0:
            upval = delta
            downval = 0.
        else:
            upval = 0.
            downval = -delta

        up = (up*(window-1) + upval)/window
        down = (down*(window-1) + downval)/window
        rs = up/down
        rsi[i] = 100. - 100./(1.+rs)
        
    return pd.Series(data=rsi, index=prices.index)

def high_accuracy_prediction(df):
    """
    Specialized model that attempts to reach high accuracy by focusing on price range prediction
    with narrow ranges rather than exact predictions
    """
    print("\nHigh Accuracy Range Prediction Model")
    print("=" * 30)
    
    if df.empty:
        print("Error: Empty dataframe provided")
        return None, None, None
    
    # Make a copy to avoid modifying the original
    df_copy = df.copy()
    
    # Use clean data with specialized preprocessing
    data = df_copy.copy()
    
    # Calculate returns instead of trying to predict exact prices
    data['return_next'] = data['Close'].pct_change(-1)  # Next period's return
    data['return'] = data['Close'].pct_change()  # Current period's return
    
    # Very small price movement bins - this is key to high accuracy
    # Instead of predicting exact price, predict tiny ranges
    bin_width = 0.0005  # 0.05% bins
    
    # Instead of using classifier with bins, use a regressor and evaluate within thresholds
    # Remove the binning step that was causing issues with the classifier
    
    # Add momentum features
    for i in [1, 2, 3, 5]:
        data[f'return_lag{i}'] = data['return'].shift(i)
        data[f'close_ratio{i}'] = data['Close'] / data['Close'].shift(i)
    
    # Add some technical indicators
    data['RSI'] = calculate_rsi(data['Close'], 14)
    data['MA_ratio_fast'] = data['Close'] / data['Close'].rolling(5).mean()
    data['MA_ratio_slow'] = data['Close'] / data['Close'].rolling(20).mean()
    
    # Volatility features
    data['volatility'] = data['return'].rolling(10).std()
    data['volatility_ratio'] = data['volatility'] / data['volatility'].rolling(20).mean()
    
    # Time features
    if hasattr(data.index, 'hour'):
        data['Hour'] = data.index.hour
        data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    if data.empty:
        print("Error: No data left after preprocessing")
        return None, None, None
    
    # Define features and target
    features = [col for col in data.columns if col not in ['return_next', 'return_bin']]
    X = data[features] 
    
    # Target is the next return (continuous value)
    y = data['return_next']
    
    # Split the data - use chronological split
    split_idx = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use a regressor instead of classifier
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Calculate accuracy at various thresholds for return prediction
    thresholds = [bin_width, bin_width*2, bin_width*4, bin_width*8, 0.001, 0.002]
    for threshold in thresholds:
        within_threshold = np.abs(y_pred - y_test) <= threshold
        threshold_accuracy = within_threshold.mean()
        print(f"Return Prediction Accuracy (within {threshold*100:.3f}%): {threshold_accuracy:.4f}")
    
    # Convert return prediction to direction prediction
    # Handle direction prediction safely
    try:
        pred_direction = np.sign(y_pred)
        actual_direction = np.sign(y_test.values)
        
        # Ensure equal lengths
        min_len = min(len(pred_direction), len(actual_direction))
        pred_direction = pred_direction[:min_len]
        actual_direction = actual_direction[:min_len]
        
        direction_accuracy = (pred_direction == actual_direction).mean()
        print(f"Direction Accuracy: {direction_accuracy:.4f}")
        
        # Evaluate precision of up predictions and down predictions separately
        from sklearn.metrics import precision_score, recall_score
        
        # Replace 0 with 1 (treat "no change" as "up" for simplicity)
        pred_binary = np.where(pred_direction >= 0, 1, -1)
        actual_binary = np.where(actual_direction >= 0, 1, -1)
        
        # Calculate precision only if we have both positive and negative classes
        if 1 in pred_binary and -1 in pred_binary and 1 in actual_binary and -1 in actual_binary:
            up_precision = precision_score(actual_binary, pred_binary, pos_label=1)
            down_precision = precision_score(actual_binary, pred_binary, pos_label=-1)
            
            print(f"Up Direction Precision: {up_precision:.4f}")
            print(f"Down Direction Precision: {down_precision:.4f}")
        else:
            print("Warning: Cannot calculate precision. Not enough samples of both classes.")
    except Exception as e:
        print(f"Error calculating direction metrics: {e}")
    
    # Feature importance
    feature_importances = pd.Series(model.feature_importances_, index=features)
    top_features = feature_importances.sort_values(ascending=False).head(10)
    
    print("\nTop 10 Features:")
    for feature, importance in top_features.items():
        print(f"{feature}: {importance:.4f}")
    
    # Predict next return
    latest_data = data.iloc[-1:].copy()
    latest_scaled = scaler.transform(latest_data[features])
    next_return = model.predict(latest_scaled)[0]
    
    current_price = latest_data['Close'].values[0]
    predicted_price = current_price * (1 + next_return)
    
    print(f"\nPredicted Next Return: {next_return:.6f}")
    print(f"Current Price: ${current_price:.2f}")
    print(f"Predicted Price: ${predicted_price:.2f}")
    
    return model, scaler, features

def real_time_prediction(trained_models, interval=60):
    """
    Get real-time predictions every specified interval
    
    Args:
        trained_models: Dictionary of trained models and their scalers
        interval: Time interval in seconds between predictions (default: 60 seconds)
    """
    import time
    from datetime import datetime, timedelta
    
    print("\nStarting Real-Time Prediction Mode")
    print("=" * 40)
    print(f"Interval: {interval} seconds")
    print("Press Ctrl+C to stop")
    print("=" * 40)
    
    # Extract models from the dictionary
    rf_model = trained_models.get('rf_model')
    rf_scaler = trained_models.get('rf_scaler')
    
    gb_model = trained_models.get('gb_model')
    gb_scaler = trained_models.get('gb_scaler')
    
    ensemble_model = trained_models.get('ensemble_model')
    ensemble_scaler = trained_models.get('ensemble_scaler')
    
    high_acc_model = trained_models.get('high_acc_model')
    high_acc_scaler = trained_models.get('high_acc_scaler')
    high_acc_features = trained_models.get('high_acc_features')
    
    try:
        while True:
            # Get current time
            current_time = datetime.now()
            print(f"\nTime: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check if market is open (9:30 AM to 4:00 PM Eastern Time, Monday to Friday)
            # This is a simplified check - add more detailed logic if needed
            market_open = True
            if current_time.weekday() >= 5:  # Saturday or Sunday
                market_open = False
            
            if current_time.hour < 9 or (current_time.hour == 9 and current_time.minute < 30) or current_time.hour >= 16:
                market_open = False
                
            if not market_open:
                print("Market is currently closed. Running in simulation mode.")
            
            # Fetch latest data
            try:
                # For real-time, we fetch 5-day data with 1-minute intervals 
                # (or 5-minute intervals depending on what's available)
                df = fetch_spy_data(period="5d", interval="1m")
                if df.empty:
                    print("Warning: No data retrieved. Trying 5m interval...")
                    df = fetch_spy_data(period="5d", interval="5m")
                
                if df.empty:
                    print("Error: Could not fetch recent data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Process data for standard models
                data = preprocess_data(df)
                if data.empty:
                    print("Error: Could not preprocess data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Get latest prices for display
                latest_price = df['Close'].iloc[-1]
                price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                pct_change = (price_change / df['Close'].iloc[-2]) * 100
                
                print(f"Current SPY Price: ${latest_price:.2f} ({pct_change:+.2f}%)")
                
                # Make predictions with different models
                print("\nModel Predictions (30-minute horizon):")
                print("-" * 40)
                
                # Common features for standard models
                X_latest = create_model_features(data.iloc[-1:])
                
                if not X_latest[0].empty:
                    # Random Forest prediction
                    if rf_model is not None and rf_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = rf_scaler.transform(latest_features)
                        rf_pred = rf_model.predict(latest_scaled)[0]
                        rf_change = rf_pred - latest_price
                        rf_pct = (rf_change / latest_price) * 100
                        print(f"Random Forest: ${rf_pred:.2f} ({rf_pct:+.2f}%)")
                    
                    # Gradient Boosting prediction
                    if gb_model is not None and gb_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = gb_scaler.transform(latest_features)
                        gb_pred = gb_model.predict(latest_scaled)[0]
                        gb_change = gb_pred - latest_price
                        gb_pct = (gb_change / latest_price) * 100
                        print(f"Gradient Boosting: ${gb_pred:.2f} ({gb_pct:+.2f}%)")
                    
                    # Ensemble prediction
                    if ensemble_model is not None and ensemble_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = ensemble_scaler.transform(latest_features)
                        ensemble_pred = ensemble_model.predict(latest_scaled)[0]
                        ensemble_change = ensemble_pred - latest_price
                        ensemble_pct = (ensemble_change / latest_price) * 100
                        print(f"Ensemble Model: ${ensemble_pred:.2f} ({ensemble_pct:+.2f}%)")
                
                # High Accuracy model prediction
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None:
                    # Special preprocessing for high accuracy model
                    high_acc_data = df.copy()
                    
                    # Calculate returns
                    high_acc_data['return'] = high_acc_data['Close'].pct_change()
                    
                    # Add momentum features
                    for i in [1, 2, 3, 5]:
                        high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
                        high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
                    
                    # Add technical indicators
                    high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
                    high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
                    high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
                    
                    # Volatility features
                    high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
                    high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
                    
                    # Time features
                    if hasattr(high_acc_data.index, 'hour'):
                        high_acc_data['Hour'] = high_acc_data.index.hour
                        high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
                    
                    high_acc_data = high_acc_data.dropna()
                    
                    if not high_acc_data.empty:
                        # Get latest features for high accuracy model
                        latest_high_acc = high_acc_data.iloc[-1:].copy()
                        
                        # Make sure we have all required features
                        missing_features = [f for f in high_acc_features if f not in latest_high_acc.columns]
                        if missing_features:
                            for feature in missing_features:
                                latest_high_acc[feature] = 0  # Default value for missing features
                        
                        # Extract only the features we need
                        latest_features = latest_high_acc[high_acc_features]
                        
                        # Scale and predict
                        latest_scaled = high_acc_scaler.transform(latest_features)
                        high_acc_return = high_acc_model.predict(latest_scaled)[0]
                        high_acc_pred = latest_price * (1 + high_acc_return)
                        high_acc_change = high_acc_pred - latest_price
                        high_acc_pct = (high_acc_change / latest_price) * 100
                        
                        print(f"High Accuracy Model: ${high_acc_pred:.2f} ({high_acc_pct:+.2f}%)")
                
                # Consensus prediction (average of all valid predictions)
                valid_predictions = []
                
                if rf_model is not None and rf_scaler is not None:
                    valid_predictions.append(rf_pred)
                
                if gb_model is not None and gb_scaler is not None:
                    valid_predictions.append(gb_pred)
                
                if ensemble_model is not None and ensemble_scaler is not None:
                    valid_predictions.append(ensemble_pred)
                
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None and 'high_acc_pred' in locals():
                    valid_predictions.append(high_acc_pred)
                
                if valid_predictions:
                    consensus_pred = sum(valid_predictions) / len(valid_predictions)
                    consensus_change = consensus_pred - latest_price
                    consensus_pct = (consensus_change / latest_price) * 100
                    
                    print(f"Consensus Prediction: ${consensus_pred:.2f} ({consensus_pct:+.2f}%)")
                    
                    # Trading signal
                    if consensus_pct > 0.1:
                        signal = "BUY"
                    elif consensus_pct < -0.1:
                        signal = "SELL"
                    else:
                        signal = "HOLD"
                    
                    print(f"Trading Signal: {signal}")
                
            except Exception as e:
                print(f"Error in prediction cycle: {e}")
            
            # Wait for next interval
            print(f"\nWaiting {interval} seconds for next update...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nReal-time prediction stopped by user.")
    except Exception as e:
        print(f"\nError in real-time prediction: {e}")



def real_time_prediction(trained_models, interval=60):
    """
    Get real-time predictions every specified interval
    
    Args:
        trained_models: Dictionary of trained models and their scalers
        interval: Time interval in seconds between predictions (default: 60 seconds)
    """
    import time
    from datetime import datetime, timedelta
    
    print("\nStarting Real-Time Prediction Mode")
    print("=" * 40)
    print(f"Interval: {interval} seconds")
    print("Press Ctrl+C to stop")
    print("=" * 40)
    
    # Extract models from the dictionary
    rf_model = trained_models.get('rf_model')
    rf_scaler = trained_models.get('rf_scaler')
    
    gb_model = trained_models.get('gb_model')
    gb_scaler = trained_models.get('gb_scaler')
    
    ensemble_model = trained_models.get('ensemble_model')
    ensemble_scaler = trained_models.get('ensemble_scaler')
    
    high_acc_model = trained_models.get('high_acc_model')
    high_acc_scaler = trained_models.get('high_acc_scaler')
    high_acc_features = trained_models.get('high_acc_features')
    
    try:
        while True:
            # Get current time
            current_time = datetime.now()
            print(f"\nTime: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check if market is open (9:30 AM to 4:00 PM Eastern Time, Monday to Friday)
            # This is a simplified check - add more detailed logic if needed
            market_open = True
            if current_time.weekday() >= 5:  # Saturday or Sunday
                market_open = False
            
            if current_time.hour < 9 or (current_time.hour == 9 and current_time.minute < 30) or current_time.hour >= 16:
                market_open = False
                
            if not market_open:
                print("Market is currently closed. Running in simulation mode.")
            
            # Fetch latest data
            try:
                # For real-time, we fetch 5-day data with 1-minute intervals 
                # (or 5-minute intervals depending on what's available)
                df = fetch_spy_data(period="5d", interval="1m")
                if df.empty:
                    print("Warning: No data retrieved. Trying 5m interval...")
                    df = fetch_spy_data(period="5d", interval="5m")
                
                if df.empty:
                    print("Error: Could not fetch recent data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Process data for standard models
                data = preprocess_data(df)
                if data.empty:
                    print("Error: Could not preprocess data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Get latest prices for display
                latest_price = df['Close'].iloc[-1]
                price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                pct_change = (price_change / df['Close'].iloc[-2]) * 100
                
                print(f"Current SPY Price: ${latest_price:.2f} ({pct_change:+.2f}%)")
                
                # Make predictions with different models
                print("\nModel Predictions (30-minute horizon):")
                print("-" * 40)
                
                # Common features for standard models
                X_latest = create_model_features(data.iloc[-1:])
                
                if not X_latest[0].empty:
                    # Random Forest prediction
                    if rf_model is not None and rf_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = rf_scaler.transform(latest_features)
                        rf_pred = rf_model.predict(latest_scaled)[0]
                        rf_change = rf_pred - latest_price
                        rf_pct = (rf_change / latest_price) * 100
                        print(f"Random Forest: ${rf_pred:.2f} ({rf_pct:+.2f}%)")
                    
                    # Gradient Boosting prediction
                    if gb_model is not None and gb_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = gb_scaler.transform(latest_features)
                        gb_pred = gb_model.predict(latest_scaled)[0]
                        gb_change = gb_pred - latest_price
                        gb_pct = (gb_change / latest_price) * 100
                        print(f"Gradient Boosting: ${gb_pred:.2f} ({gb_pct:+.2f}%)")
                    
                    # Ensemble prediction
                    if ensemble_model is not None and ensemble_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = ensemble_scaler.transform(latest_features)
                        ensemble_pred = ensemble_model.predict(latest_scaled)[0]
                        ensemble_change = ensemble_pred - latest_price
                        ensemble_pct = (ensemble_change / latest_price) * 100
                        print(f"Ensemble Model: ${ensemble_pred:.2f} ({ensemble_pct:+.2f}%)")
                
                # High Accuracy model prediction
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None:
                    # Special preprocessing for high accuracy model
                    high_acc_data = df.copy()
                    
                    # Calculate returns
                    high_acc_data['return'] = high_acc_data['Close'].pct_change()
                    
                    # Add momentum features
                    for i in [1, 2, 3, 5]:
                        high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
                        high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
                    
                    # Add technical indicators
                    high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
                    high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
                    high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
                    
                    # Volatility features
                    high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
                    high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
                    
                    # Time features
                    if hasattr(high_acc_data.index, 'hour'):
                        high_acc_data['Hour'] = high_acc_data.index.hour
                        high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
                    
                    high_acc_data = high_acc_data.dropna()
                    
                    if not high_acc_data.empty:
                        # Get latest features for high accuracy model
                        latest_high_acc = high_acc_data.iloc[-1:].copy()
                        
                        # Make sure we have all required features
                        missing_features = [f for f in high_acc_features if f not in latest_high_acc.columns]
                        if missing_features:
                            for feature in missing_features:
                                latest_high_acc[feature] = 0  # Default value for missing features
                        
                        # Extract only the features we need
                        latest_features = latest_high_acc[high_acc_features]
                        
                        # Scale and predict
                        latest_scaled = high_acc_scaler.transform(latest_features)
                        high_acc_return = high_acc_model.predict(latest_scaled)[0]
                        high_acc_pred = latest_price * (1 + high_acc_return)
                        high_acc_change = high_acc_pred - latest_price
                        high_acc_pct = (high_acc_change / latest_price) * 100
                        
                        print(f"High Accuracy Model: ${high_acc_pred:.2f} ({high_acc_pct:+.2f}%)")
                
                # Consensus prediction (average of all valid predictions)
                valid_predictions = []
                
                if rf_model is not None and rf_scaler is not None:
                    valid_predictions.append(rf_pred)
                
                if gb_model is not None and gb_scaler is not None:
                    valid_predictions.append(gb_pred)
                
                if ensemble_model is not None and ensemble_scaler is not None:
                    valid_predictions.append(ensemble_pred)
                
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None and 'high_acc_pred' in locals():
                    valid_predictions.append(high_acc_pred)
                
                if valid_predictions:
                    consensus_pred = sum(valid_predictions) / len(valid_predictions)
                    consensus_change = consensus_pred - latest_price
                    consensus_pct = (consensus_change / latest_price) * 100
                    
                    print(f"Consensus Prediction: ${consensus_pred:.2f} ({consensus_pct:+.2f}%)")
                    
                    # Trading signal
                    if consensus_pct > 0.1:
                        signal = "BUY"
                    elif consensus_pct < -0.1:
                        signal = "SELL"
                    else:
                        signal = "HOLD"
                    
                    print(f"Trading Signal: {signal}")
                
            except Exception as e:
                print(f"Error in prediction cycle: {e}")
            
            # Wait for next interval
            print(f"\nWaiting {interval} seconds for next update...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nReal-time prediction stopped by user.")
    except Exception as e:
        print(f"\nError in real-time prediction: {e}")



if __name__ == "__main__":
    print("SPY 30-Minute Price Prediction")
    print("=" * 30)
    
    # Get data - limited to 60 days for 30-min data due to Yahoo API limitations
    df = fetch_spy_data(period="60d", interval="30m")
    
    if not df.empty:
        # Make a copy of the original data
        df_orig = df.copy()
        
        # Preprocess data
        data = preprocess_data(df)
        
        if not data.empty:
            # Create features
            X, y = create_model_features(data)
            
            # Dictionary to store trained models
            trained_models = {}
            
            if not X.empty and len(y) > 0:
                print("\nBasic Random Forest Model")
                print("=" * 30)
                rf_model, rf_scaler, rf_X_test, rf_y_test, rf_y_pred = train_model(X, y)
                trained_models['rf_model'] = rf_model
                trained_models['rf_scaler'] = rf_scaler
                
                print("\nEnhanced Gradient Boosting Model")
                print("=" * 30)
                gb_model, gb_scaler, gb_X_test, gb_y_test, gb_y_pred = enhance_model(X, y)
                trained_models['gb_model'] = gb_model
                trained_models['gb_scaler'] = gb_scaler
                
                print("\nAdvanced Ensemble Model")
                print("=" * 30)
                ensemble_model, ensemble_scaler, ensemble_X_test, ensemble_y_test, ensemble_y_pred = advanced_ensemble_prediction(X, y)
                trained_models['ensemble_model'] = ensemble_model
                trained_models['ensemble_scaler'] = ensemble_scaler
                
                print("\nSliding Window Backtest")
                print("=" * 30)
                sliding_window_backtest(data)
                
                print("\nMajority Vote Ensemble")
                print("=" * 30)
                majority_model, majority_scaler, majority_X_test, majority_y_test = majority_vote_ensemble(data)
                
                # Special high-accuracy model focusing on range prediction
                high_acc_model, high_acc_scaler, high_acc_features = high_accuracy_prediction(df_orig)
                trained_models['high_acc_model'] = high_acc_model
                trained_models['high_acc_scaler'] = high_acc_scaler
                trained_models['high_acc_features'] = high_acc_features
                
                print("\nPrediction for next 30 minutes")
                print("=" * 30)
                if gb_model is not None and gb_scaler is not None:
                    next_price = predict_next_half_hour(gb_model, gb_scaler, data)
                else:
                    print("Cannot make prediction due to model training failure")
                
                # Start real-time prediction
                print("\nStarting real-time prediction mode...")
                real_time_prediction(trained_models, interval=60)  # Update every 60 seconds
            else:
                print("Error: Failed to create features")
        else:
            print("Error: Failed to preprocess data")
    else:
        print("Error: Failed to fetch SPY data")

exit(0)

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def fetch_spy_data(period="60d", interval="30m"):
    """
    Fetch SPY stock data using Yahoo Finance API with proper error handling
    
    Args:
        period: Time period to fetch data for (default: 60d to comply with Yahoo limitations)
        interval: Time interval for the data points
        
    Returns:
        DataFrame containing historical SPY data
    """
    try:
        # Yahoo only allows intraday data for the last 60 days
        spy = yf.Ticker("SPY")
        df = spy.history(period=period, interval=interval)
        
        if df.empty:
            print(f"No data retrieved. Trying alternative approach...")
            # Alternative: Get data for the last 60 days with explicit dates
            end_date = datetime.now()
            start_date = end_date - timedelta(days=60)
            df = spy.history(start=start_date, end=end_date, interval=interval)
        
        print(f"Retrieved {len(df)} rows of SPY data")
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        # If 30m fails, try with 1h data as fallback
        try:
            print("Attempting to fetch hourly data instead...")
            df = spy.history(period="60d", interval="1h")
            print(f"Retrieved {len(df)} rows of hourly SPY data")
            return df
        except Exception as e2:
            print(f"Error fetching hourly data: {e2}")
            # Last resort: use daily data
            print("Attempting to fetch daily data...")
            df = spy.history(period="2y", interval="1d")
            print(f"Retrieved {len(df)} rows of daily SPY data")
            return df

def preprocess_data(df):
    """
    Preprocess the stock data for model training
    
    Args:
        df: DataFrame containing stock data
        
    Returns:
        Processed DataFrame with additional features
    """
    # Create a copy to avoid modifying the original
    data = df.copy()
    
    if data.empty:
        print("Error: Empty dataframe provided to preprocess_data")
        return pd.DataFrame()
    
    # Calculate returns
    data['returns'] = data['Close'].pct_change()
    
    # Add technical indicators
    # Moving averages
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    
    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    std = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + 2 * std
    data['BB_lower'] = data['BB_middle'] - 2 * std
    
    # MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    # Volume features
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
    
    # Volatility
    data['Volatility'] = data['returns'].rolling(window=10).std()
    
    # Target: next period close price
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Add time-based features
    data['Hour'] = data.index.hour
    data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def create_model_features(data):
    """
    Create features and target variables for model training
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        X: Features for model
        y: Target variable (next close price)
    """
    # Check if dataframe is empty
    if data.empty:
        print("Error: Empty dataframe provided to create_model_features")
        return pd.DataFrame(), pd.Series()
    
    # Features - ensure we only use columns that actually exist in the dataframe
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in data.columns]
    
    X = data[features]
    y = data['Next_Close']
    
    print(f"Created features dataset with {X.shape[0]} rows and {X.shape[1]} columns")
    
    return X, y

def simulate_trading(y_test, y_pred, initial_capital=10000):
    """
    Simulate trading based on model predictions
    
    Args:
        y_test: Actual prices
        y_pred: Predicted prices
        initial_capital: Starting capital
        
    Returns:
        final_capital: Ending capital
        returns: Percentage return
    """
    capital = initial_capital
    position = 0  # 0 = no position, 1 = long
    
    # Convert to series if numpy array
    if isinstance(y_test, np.ndarray):
        y_test = pd.Series(y_test)
    
    # Create signals based on predicted price movement
    signals = np.zeros(len(y_test))
    
    # Generate buy/sell signals
    for i in range(1, len(y_pred)):
        # Buy signal (predicted price will go up)
        if y_pred[i] > y_test.iloc[i-1] and position == 0:
            signals[i] = 1
            position = 1
        # Sell signal (predicted price will go down)
        elif y_pred[i] < y_test.iloc[i-1] and position == 1:
            signals[i] = -1
            position = 0
    
    # Calculate returns from signals
    prices = y_test.values
    cash = initial_capital
    holdings = 0
    
    for i in range(len(signals)):
        if signals[i] == 1:  # Buy
            shares = cash / prices[i]
            holdings = shares * prices[i]
            cash = 0
        elif signals[i] == -1:  # Sell
            cash = holdings * (prices[i] / prices[i-1])
            holdings = 0
    
    # Calculate final capital
    final_capital = cash + holdings
    returns = ((final_capital - initial_capital) / initial_capital) * 100
    
    return final_capital, returns

def train_model(X, y):
    """
    Train a Random Forest model for price prediction
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Trained model and scaler
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to train_model")
        return None, None, None, None, None
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
    if min_len > 0:
        try:
            direction_actual = direction_actual.iloc[:min_len]
            test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
            direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
            
            if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                direction_correct = (direction_actual.values == direction_pred).mean()
                print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
            else:
                print("Warning: Could not calculate direction accuracy due to length mismatch")
        except Exception as e:
            print(f"Error calculating direction accuracy: {e}")
            print(f"direction_actual shape: {direction_actual.shape if hasattr(direction_actual, 'shape') else 'N/A'}")
            print(f"y_pred shape: {y_pred.shape if hasattr(y_pred, 'shape') else len(y_pred)}")
    else:
        print("Warning: Not enough data to calculate direction accuracy")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return model, scaler, X_test, y_test, y_pred

def enhance_model(X, y):
    """
    Enhanced version of the model with better features and hyperparameters
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to enhance_model")
        return None, None, None, None, None
    
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Add time-based features if they don't exist
    X_enhanced = X.copy()
    
    if 'Hour' not in X_enhanced.columns and hasattr(X_enhanced.index, 'hour'):
        X_enhanced['Hour'] = X_enhanced.index.hour
    
    if 'DayOfWeek' not in X_enhanced.columns and hasattr(X_enhanced.index, 'dayofweek'):
        X_enhanced['DayOfWeek'] = X_enhanced.index.dayofweek
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_enhanced, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use optimized hyperparameters
    gb = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    
    gb.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = gb.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Enhanced Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
    if min_len > 0:
        try:
            direction_actual = direction_actual.iloc[:min_len]
            test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
            direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
            
            if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                direction_correct = (direction_actual.values == direction_pred).mean()
                print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
            else:
                print("Warning: Could not calculate direction accuracy due to length mismatch")
        except Exception as e:
            print(f"Error calculating direction accuracy: {e}")
    else:
        print("Warning: Not enough data to calculate direction accuracy")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return gb, scaler, X_test, y_test, y_pred

def advanced_ensemble_prediction(X, y):
    """
    Advanced ensemble approach combining multiple models
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to advanced_ensemble_prediction")
        return None, None, None, None, None
        
    # For more stable models, first handle any extreme outliers
    from scipy import stats
    
    # Create a copy to avoid modifying the original
    X_ensemble = X.copy()
    
    # Apply clipping to features to handle extreme values
    for col in X_ensemble.columns:
        if X_ensemble[col].dtype in [np.float64, np.int64]:
            # Remove extreme outliers (beyond 3 std deviations)
            z_scores = stats.zscore(X_ensemble[col], nan_policy='omit')
            abs_z_scores = np.abs(z_scores)
            X_ensemble[col] = X_ensemble[col].mask(abs_z_scores > 3, X_ensemble[col].median())
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_ensemble, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define base models
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
        ('gb', RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('ridge', Ridge(alpha=1.0))
    ]
    
    # Create voting ensemble (simpler than stacking)
    voting_ensemble = VotingRegressor(
        estimators=base_models,
        weights=[1, 1, 0.5, 0.5]  # Give more weight to tree-based models
    )
    
    # Train the ensemble
    voting_ensemble.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = voting_ensemble.predict(X_test_scaled)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Advanced Ensemble Model Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1)
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
        
        if len(direction_actual) > 0:
            direction_correct = (direction_actual == direction_pred).mean()
            print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within different thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return voting_ensemble, scaler, X_test, y_test, y_pred

def predict_next_half_hour(model, scaler, latest_data=None):
    """
    Predict the SPY price for the next 30 minutes
    
    Args:
        model: Trained model
        scaler: Feature scaler
        latest_data: Optional latest data to use for prediction
        
    Returns:
        Predicted price for the next 30 minutes
    """
    if model is None or scaler is None:
        print("Error: Model or scaler is None")
        return None
    
    if latest_data is None:
        # Fetch the latest data
        df = fetch_spy_data(period="5d", interval="30m")
        latest_data = preprocess_data(df)
    
    if latest_data.empty:
        print("Error: No data available for prediction")
        return None
    
    # We need the latest data point that has all features calculated
    latest_point = latest_data.iloc[-1:].copy()
    
    # Extract features for prediction
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in latest_point.columns]
    
    # Scale the features
    latest_features = latest_point[features]
    latest_scaled = scaler.transform(latest_features)
    
    # Make prediction
    predicted_price = model.predict(latest_scaled)[0]
    current_price = latest_point['Close'].values[0]
    
    # Calculate price change and percentage
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current SPY Price: ${current_price:.2f}")
    print(f"Predicted SPY Price (30 min): ${predicted_price:.2f}")
    print(f"Predicted Change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    return predicted_price

def sliding_window_backtest(data, window_size=20, test_size=5):
    """
    Perform sliding window backtest to evaluate model consistency
    
    Args:
        data: Preprocessed DataFrame
        window_size: Number of periods for training
        test_size: Number of periods for testing
        
    Returns:
        Mean direction accuracy, mean price accuracy
    """
    if data.empty:
        print("Error: Empty dataframe provided to sliding_window_backtest")
        return 0, 0
    
    # Make a copy to avoid modifying the original
    data_copy = data.copy()
    
    n_samples = len(data_copy)
    n_windows = (n_samples - window_size - test_size) // test_size
    
    if n_windows <= 0:
        print("Error: Not enough data for sliding window test")
        return 0, 0
        
    print(f"Performing {n_windows} sliding window tests")
    
    direction_accuracies = []
    price_accuracies = []
    
    for i in range(n_windows):
        start_idx = i * test_size
        train_end_idx = start_idx + window_size
        test_end_idx = train_end_idx + test_size
        
        # Get train/test data
        train_data = data_copy.iloc[start_idx:train_end_idx]
        test_data = data_copy.iloc[train_end_idx:test_end_idx]
        
        # Features and target
        X_train, y_train = create_model_features(train_data)
        X_test, y_test = create_model_features(test_data)
        
        if X_train.empty or X_test.empty:
            continue
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
    # Direction accuracy
    if len(y_test) > 1:
        y_test_shifted = y_test.shift(1)
        direction_actual = (y_test > y_test_shifted).dropna()
        
        # Ensure arrays have the same length for comparison
        min_len = min(len(direction_actual), len(y_pred)-1) if len(y_pred) > 1 else 0
        if min_len > 0:
            try:
                direction_actual = direction_actual.iloc[:min_len]
                test_shifted_vals = y_test_shifted.dropna().iloc[:min_len].values
                direction_pred = np.array([y_pred[i+1] > test_shifted_vals[i] for i in range(min_len)])
                
                if len(direction_actual) > 0 and len(direction_pred) > 0 and len(direction_actual) == len(direction_pred):
                    direction_accuracy = (direction_actual.values == direction_pred).mean()
                    direction_accuracies.append(direction_accuracy)
                else:
                    print("Warning: Could not calculate direction accuracy due to length mismatch")
            except Exception as e:
                print(f"Error calculating direction accuracy: {e}")
        else:
            print("Warning: Not enough data to calculate direction accuracy")
        
        # Price accuracy (within 0.1%)
        threshold = 0.001
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        price_accuracies.append(price_accuracy)
    
    # Calculate mean metrics
    mean_direction_accuracy = np.mean(direction_accuracies) if direction_accuracies else 0
    mean_price_accuracy = np.mean(price_accuracies) if price_accuracies else 0
    
    print(f"Sliding Window Backtest Results:")
    print(f"Mean Direction Accuracy: {mean_direction_accuracy:.4f}")
    print(f"Mean Price Accuracy (within 0.1%): {mean_price_accuracy:.4f}")
    
    return mean_direction_accuracy, mean_price_accuracy

def majority_vote_ensemble(data):
    """
    Ensemble that uses majority voting for direction prediction
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        Ensemble model and metrics
    """
    if data.empty:
        print("Error: Empty dataframe provided to majority_vote_ensemble")
        return None, None, None, None
    
    # Create features
    X, y = create_model_features(data)
    
    if X.empty or len(y) == 0:
        return None, None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocess
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = [
        RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        RandomForestRegressor(n_estimators=100, max_depth=5, random_state=43),
        RandomForestRegressor(n_estimators=200, max_depth=8, random_state=44),
        RandomForestRegressor(n_estimators=50, max_depth=12, random_state=45),
        RandomForestRegressor(n_estimators=150, max_depth=7, random_state=46)
    ]
    
    for i, model in enumerate(models):
        model.fit(X_train_scaled, y_train)
        print(f"Model {i+1} trained")
    
    # Make predictions
    y_preds = [model.predict(X_test_scaled) for model in models]
    
    # Convert to direction predictions
    y_test_shifted = y_test.shift(1)
    direction_preds = []
    
    # Determine minimum length to avoid index errors
    min_test_len = len(y_test_shifted.dropna())
    
    for y_pred in y_preds:
        # For each model, predict if price will go up or down
        if len(y_test) > 1 and len(y_pred) > 1:
            pred_len = min(min_test_len, len(y_pred)-1)
            if pred_len > 0:
                direction_pred = (y_pred[1:pred_len+1] > y_test_shifted.dropna().iloc[:pred_len].values)
                direction_preds.append(direction_pred)
    
    if not direction_preds:
        print("Error: No valid direction predictions")
        return None, None, None, None
    
    # Take majority vote for direction
    direction_votes = np.array(direction_preds)
    majority_direction = np.mean(direction_votes, axis=0) >= 0.5
    
    # Calculate accuracy
    try:
        direction_actual = (y_test > y_test_shifted).dropna()
        
        # Ensure arrays have the same length for comparison
        min_len = min(len(direction_actual), len(majority_direction))
        if min_len > 0:
            direction_actual = direction_actual.iloc[:min_len]
            majority_direction_trimmed = majority_direction[:min_len]
            
            if len(direction_actual) > 0 and len(majority_direction_trimmed) == len(direction_actual):
                direction_accuracy = (direction_actual.values == majority_direction_trimmed).mean()
                print(f"Majority Vote Direction Accuracy: {direction_accuracy:.4f}")
    except Exception as e:
        print(f"Error calculating majority vote accuracy: {e}")
    
    # Use average prediction for price
    ensemble_y_pred = np.mean(y_preds, axis=0)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_y_pred))
    mae = mean_absolute_error(y_test, ensemble_y_pred)
    
    print(f"Ensemble RMSE: ${rmse:.2f}")
    print(f"Ensemble MAE: ${mae:.2f}")
    
    # Calculate price accuracy thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(ensemble_y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Create a wrapper class to handle the ensemble
    class EnsembleModel:
        def __init__(self, models, scaler):
            self.models = models
            self.scaler = scaler
        
        def predict(self, X):
            # Scale if not already scaled
            if not isinstance(X, np.ndarray):
                X = self.scaler.transform(X)
            
            # Get predictions from all models
            preds = [model.predict(X) for model in self.models]
            
            # Return average prediction
            return np.mean(preds, axis=0)
    
    ensemble = EnsembleModel(models, scaler)
    
    return ensemble, scaler, X_test, y_test

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index"""
    deltas = np.diff(prices)
    seed = deltas[:window+1]
    up = seed[seed>=0].sum()/window
    down = -seed[seed<0].sum()/window
    rs = up/down
    rsi = np.zeros_like(prices)
    rsi[:window] = 100. - 100./(1.+rs)

    for i in range(window, len(prices)):
        delta = deltas[i-1]
        if delta > 0:
            upval = delta
            downval = 0.
        else:
            upval = 0.
            downval = -delta

        up = (up*(window-1) + upval)/window
        down = (down*(window-1) + downval)/window
        rs = up/down
        rsi[i] = 100. - 100./(1.+rs)
        
    return pd.Series(data=rsi, index=prices.index)

def high_accuracy_prediction(df):
    """
    Specialized model that attempts to reach high accuracy by focusing on price range prediction
    with narrow ranges rather than exact predictions
    """
    print("\nHigh Accuracy Range Prediction Model")
    print("=" * 30)
    
    if df.empty:
        print("Error: Empty dataframe provided")
        return None, None, None
    
    # Make a copy to avoid modifying the original
    df_copy = df.copy()
    
    # Use clean data with specialized preprocessing
    data = df_copy.copy()
    
    # Calculate returns instead of trying to predict exact prices
    data['return_next'] = data['Close'].pct_change(-1)  # Next period's return
    data['return'] = data['Close'].pct_change()  # Current period's return
    
    # Very small price movement bins - this is key to high accuracy
    # Instead of predicting exact price, predict tiny ranges
    bin_width = 0.0005  # 0.05% bins
    
    # Instead of using classifier with bins, use a regressor and evaluate within thresholds
    # Remove the binning step that was causing issues with the classifier
    
    # Add momentum features
    for i in [1, 2, 3, 5]:
        data[f'return_lag{i}'] = data['return'].shift(i)
        data[f'close_ratio{i}'] = data['Close'] / data['Close'].shift(i)
    
    # Add some technical indicators
    data['RSI'] = calculate_rsi(data['Close'], 14)
    data['MA_ratio_fast'] = data['Close'] / data['Close'].rolling(5).mean()
    data['MA_ratio_slow'] = data['Close'] / data['Close'].rolling(20).mean()
    
    # Volatility features
    data['volatility'] = data['return'].rolling(10).std()
    data['volatility_ratio'] = data['volatility'] / data['volatility'].rolling(20).mean()
    
    # Time features
    if hasattr(data.index, 'hour'):
        data['Hour'] = data.index.hour
        data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    if data.empty:
        print("Error: No data left after preprocessing")
        return None, None, None
    
    # Define features and target
    features = [col for col in data.columns if col not in ['return_next', 'return_bin']]
    X = data[features] 
    
    # Target is the next return (continuous value)
    y = data['return_next']
    
    # Split the data - use chronological split
    split_idx = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use a regressor instead of classifier
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Calculate accuracy at various thresholds for return prediction
    thresholds = [bin_width, bin_width*2, bin_width*4, bin_width*8, 0.001, 0.002]
    for threshold in thresholds:
        within_threshold = np.abs(y_pred - y_test) <= threshold
        threshold_accuracy = within_threshold.mean()
        print(f"Return Prediction Accuracy (within {threshold*100:.3f}%): {threshold_accuracy:.4f}")
    
    # Convert return prediction to direction prediction
    # Handle direction prediction safely
    try:
        pred_direction = np.sign(y_pred)
        actual_direction = np.sign(y_test.values)
        
        # Ensure equal lengths
        min_len = min(len(pred_direction), len(actual_direction))
        pred_direction = pred_direction[:min_len]
        actual_direction = actual_direction[:min_len]
        
        direction_accuracy = (pred_direction == actual_direction).mean()
        print(f"Direction Accuracy: {direction_accuracy:.4f}")
        
        # Evaluate precision of up predictions and down predictions separately
        from sklearn.metrics import precision_score, recall_score
        
        # Replace 0 with 1 (treat "no change" as "up" for simplicity)
        pred_binary = np.where(pred_direction >= 0, 1, -1)
        actual_binary = np.where(actual_direction >= 0, 1, -1)
        
        # Calculate precision only if we have both positive and negative classes
        if 1 in pred_binary and -1 in pred_binary and 1 in actual_binary and -1 in actual_binary:
            up_precision = precision_score(actual_binary, pred_binary, pos_label=1)
            down_precision = precision_score(actual_binary, pred_binary, pos_label=-1)
            
            print(f"Up Direction Precision: {up_precision:.4f}")
            print(f"Down Direction Precision: {down_precision:.4f}")
        else:
            print("Warning: Cannot calculate precision. Not enough samples of both classes.")
    except Exception as e:
        print(f"Error calculating direction metrics: {e}")
    
    # Feature importance
    feature_importances = pd.Series(model.feature_importances_, index=features)
    top_features = feature_importances.sort_values(ascending=False).head(10)
    
    print("\nTop 10 Features:")
    for feature, importance in top_features.items():
        print(f"{feature}: {importance:.4f}")
    
    # Predict next return
    latest_data = data.iloc[-1:].copy()
    latest_scaled = scaler.transform(latest_data[features])
    next_return = model.predict(latest_scaled)[0]
    
    current_price = latest_data['Close'].values[0]
    predicted_price = current_price * (1 + next_return)
    
    print(f"\nPredicted Next Return: {next_return:.6f}")
    print(f"Current Price: ${current_price:.2f}")
    print(f"Predicted Price: ${predicted_price:.2f}")
    
    return model, scaler, features

if __name__ == "__main__":
    print("SPY 30-Minute Price Prediction")
    print("=" * 30)
    
    # Get data - limited to 60 days for 30-min data due to Yahoo API limitations
    df = fetch_spy_data(period="60d", interval="30m")
    
    if not df.empty:
        # Make a copy of the original data
        df_orig = df.copy()
        
        # Preprocess data
        data = preprocess_data(df)
        
        if not data.empty:
            # Create features
            X, y = create_model_features(data)
            
            if not X.empty and len(y) > 0:
                print("\nBasic Random Forest Model")
                print("=" * 30)
                model, scaler, X_test, y_test, y_pred = train_model(X, y)
                
                print("\nEnhanced Gradient Boosting Model")
                print("=" * 30)
                enhanced_model, enhanced_scaler, enhanced_X_test, enhanced_y_test, enhanced_y_pred = enhance_model(X, y)
                
                print("\nAdvanced Ensemble Model")
                print("=" * 30)
                ensemble_model, ensemble_scaler, ensemble_X_test, ensemble_y_test, ensemble_y_pred = advanced_ensemble_prediction(X, y)
                
                print("\nSliding Window Backtest")
                print("=" * 30)
                sliding_window_backtest(data)
                
                print("\nMajority Vote Ensemble")
                print("=" * 30)
                majority_model, majority_scaler, majority_X_test, majority_y_test = majority_vote_ensemble(data)
                
                # Special high-accuracy model focusing on range prediction
                high_acc_model, high_acc_scaler, high_acc_features = high_accuracy_prediction(df_orig)
                
                print("\nPrediction for next 30 minutes")
                print("=" * 30)
                if enhanced_model is not None and enhanced_scaler is not None:
                    next_price = predict_next_half_hour(enhanced_model, enhanced_scaler, data)
                else:
                    print("Cannot make prediction due to model training failure")
            else:
                print("Error: Failed to create features")
        else:
            print("Error: Failed to preprocess data")
    else:
        print("Error: Failed to fetch SPY data")

exit(0)

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def fetch_spy_data(period="60d", interval="30m"):
    """
    Fetch SPY stock data using Yahoo Finance API with proper error handling
    
    Args:
        period: Time period to fetch data for (default: 60d to comply with Yahoo limitations)
        interval: Time interval for the data points
        
    Returns:
        DataFrame containing historical SPY data
    """
    try:
        # Yahoo only allows intraday data for the last 60 days
        spy = yf.Ticker("SPY")
        df = spy.history(period=period, interval=interval)
        
        if df.empty:
            print(f"No data retrieved. Trying alternative approach...")
            # Alternative: Get data for the last 60 days with explicit dates
            end_date = datetime.now()
            start_date = end_date - timedelta(days=60)
            df = spy.history(start=start_date, end=end_date, interval=interval)
        
        print(f"Retrieved {len(df)} rows of SPY data")
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        # If 30m fails, try with 1h data as fallback
        try:
            print("Attempting to fetch hourly data instead...")
            df = spy.history(period="60d", interval="1h")
            print(f"Retrieved {len(df)} rows of hourly SPY data")
            return df
        except Exception as e2:
            print(f"Error fetching hourly data: {e2}")
            # Last resort: use daily data
            print("Attempting to fetch daily data...")
            df = spy.history(period="2y", interval="1d")
            print(f"Retrieved {len(df)} rows of daily SPY data")
            return df

def preprocess_data(df):
    """
    Preprocess the stock data for model training
    
    Args:
        df: DataFrame containing stock data
        
    Returns:
        Processed DataFrame with additional features
    """
    # Create a copy to avoid modifying the original
    data = df.copy()
    
    if data.empty:
        print("Error: Empty dataframe provided to preprocess_data")
        return pd.DataFrame()
    
    # Calculate returns
    data['returns'] = data['Close'].pct_change()
    
    # Add technical indicators
    # Moving averages
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    
    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    std = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + 2 * std
    data['BB_lower'] = data['BB_middle'] - 2 * std
    
    # MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    # Volume features
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
    
    # Volatility
    data['Volatility'] = data['returns'].rolling(window=10).std()
    
    # Target: next period close price
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Add time-based features
    data['Hour'] = data.index.hour
    data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def create_model_features(data):
    """
    Create features and target variables for model training
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        X: Features for model
        y: Target variable (next close price)
    """
    # Check if dataframe is empty
    if data.empty:
        print("Error: Empty dataframe provided to create_model_features")
        return pd.DataFrame(), pd.Series()
    
    # Features - ensure we only use columns that actually exist in the dataframe
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in data.columns]
    
    X = data[features]
    y = data['Next_Close']
    
    print(f"Created features dataset with {X.shape[0]} rows and {X.shape[1]} columns")
    
    return X, y

def simulate_trading(y_test, y_pred, initial_capital=10000):
    """
    Simulate trading based on model predictions
    
    Args:
        y_test: Actual prices
        y_pred: Predicted prices
        initial_capital: Starting capital
        
    Returns:
        final_capital: Ending capital
        returns: Percentage return
    """
    capital = initial_capital
    position = 0  # 0 = no position, 1 = long
    
    # Convert to series if numpy array
    if isinstance(y_test, np.ndarray):
        y_test = pd.Series(y_test)
    
    # Create signals based on predicted price movement
    signals = np.zeros(len(y_test))
    
    # Generate buy/sell signals
    for i in range(1, len(y_pred)):
        # Buy signal (predicted price will go up)
        if y_pred[i] > y_test.iloc[i-1] and position == 0:
            signals[i] = 1
            position = 1
        # Sell signal (predicted price will go down)
        elif y_pred[i] < y_test.iloc[i-1] and position == 1:
            signals[i] = -1
            position = 0
    
    # Calculate returns from signals
    prices = y_test.values
    cash = initial_capital
    holdings = 0
    
    for i in range(len(signals)):
        if signals[i] == 1:  # Buy
            shares = cash / prices[i]
            holdings = shares * prices[i]
            cash = 0
        elif signals[i] == -1:  # Sell
            cash = holdings * (prices[i] / prices[i-1])
            holdings = 0
    
    # Calculate final capital
    final_capital = cash + holdings
    returns = ((final_capital - initial_capital) / initial_capital) * 100
    
    return final_capital, returns

def train_model(X, y):
    """
    Train a Random Forest model for price prediction
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Trained model and scaler
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to train_model")
        return None, None, None, None, None
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1)
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
        
        if len(direction_actual) > 0:
            direction_correct = (direction_actual == direction_pred).mean()
            print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return model, scaler, X_test, y_test, y_pred

def enhance_model(X, y):
    """
    Enhanced version of the model with better features and hyperparameters
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to enhance_model")
        return None, None, None, None, None
    
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Add time-based features if they don't exist
    X_enhanced = X.copy()
    
    if 'Hour' not in X_enhanced.columns and hasattr(X_enhanced.index, 'hour'):
        X_enhanced['Hour'] = X_enhanced.index.hour
    
    if 'DayOfWeek' not in X_enhanced.columns and hasattr(X_enhanced.index, 'dayofweek'):
        X_enhanced['DayOfWeek'] = X_enhanced.index.dayofweek
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_enhanced, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use optimized hyperparameters
    gb = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    
    gb.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = gb.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Enhanced Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1)
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
        
        if len(direction_actual) > 0:
            direction_correct = (direction_actual == direction_pred).mean()
            print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return gb, scaler, X_test, y_test, y_pred

def advanced_ensemble_prediction(X, y):
    """
    Advanced ensemble approach combining multiple models
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to advanced_ensemble_prediction")
        return None, None, None, None, None
        
    # For more stable models, first handle any extreme outliers
    from scipy import stats
    
    # Create a copy to avoid modifying the original
    X_ensemble = X.copy()
    
    # Apply clipping to features to handle extreme values
    for col in X_ensemble.columns:
        if X_ensemble[col].dtype in [np.float64, np.int64]:
            # Remove extreme outliers (beyond 3 std deviations)
            z_scores = stats.zscore(X_ensemble[col], nan_policy='omit')
            abs_z_scores = np.abs(z_scores)
            X_ensemble[col] = X_ensemble[col].mask(abs_z_scores > 3, X_ensemble[col].median())
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_ensemble, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define base models
    from sklearn.ensemble import VotingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
        ('gb', RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('ridge', Ridge(alpha=1.0))
    ]
    
    # Create voting ensemble (simpler than stacking)
    voting_ensemble = VotingRegressor(
        estimators=base_models,
        weights=[1, 1, 0.5, 0.5]  # Give more weight to tree-based models
    )
    
    # Train the ensemble
    voting_ensemble.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = voting_ensemble.predict(X_test_scaled)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Advanced Ensemble Model Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(y_pred)-1)
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
        
        if len(direction_actual) > 0:
            direction_correct = (direction_actual == direction_pred).mean()
            print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within different thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return voting_ensemble, scaler, X_test, y_test, y_pred

def predict_next_half_hour(model, scaler, latest_data=None):
    """
    Predict the SPY price for the next 30 minutes
    
    Args:
        model: Trained model
        scaler: Feature scaler
        latest_data: Optional latest data to use for prediction
        
    Returns:
        Predicted price for the next 30 minutes
    """
    if model is None or scaler is None:
        print("Error: Model or scaler is None")
        return None
    
    if latest_data is None:
        # Fetch the latest data
        df = fetch_spy_data(period="5d", interval="30m")
        latest_data = preprocess_data(df)
    
    if latest_data.empty:
        print("Error: No data available for prediction")
        return None
    
    # We need the latest data point that has all features calculated
    latest_point = latest_data.iloc[-1:].copy()
    
    # Extract features for prediction
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in latest_point.columns]
    
    # Scale the features
    latest_features = latest_point[features]
    latest_scaled = scaler.transform(latest_features)
    
    # Make prediction
    predicted_price = model.predict(latest_scaled)[0]
    current_price = latest_point['Close'].values[0]
    
    # Calculate price change and percentage
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current SPY Price: ${current_price:.2f}")
    print(f"Predicted SPY Price (30 min): ${predicted_price:.2f}")
    print(f"Predicted Change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    return predicted_price

def sliding_window_backtest(data, window_size=20, test_size=5):
    """
    Perform sliding window backtest to evaluate model consistency
    
    Args:
        data: Preprocessed DataFrame
        window_size: Number of periods for training
        test_size: Number of periods for testing
        
    Returns:
        Mean direction accuracy, mean price accuracy
    """
    if data.empty:
        print("Error: Empty dataframe provided to sliding_window_backtest")
        return 0, 0
    
    # Make a copy to avoid modifying the original
    data_copy = data.copy()
    
    n_samples = len(data_copy)
    n_windows = (n_samples - window_size - test_size) // test_size
    
    if n_windows <= 0:
        print("Error: Not enough data for sliding window test")
        return 0, 0
        
    print(f"Performing {n_windows} sliding window tests")
    
    direction_accuracies = []
    price_accuracies = []
    
    for i in range(n_windows):
        start_idx = i * test_size
        train_end_idx = start_idx + window_size
        test_end_idx = train_end_idx + test_size
        
        # Get train/test data
        train_data = data_copy.iloc[start_idx:train_end_idx]
        test_data = data_copy.iloc[train_end_idx:test_end_idx]
        
        # Features and target
        X_train, y_train = create_model_features(train_data)
        X_test, y_test = create_model_features(test_data)
        
        if X_train.empty or X_test.empty:
            continue
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        # Direction accuracy
        if len(y_test) > 1:
            y_test_shifted = y_test.shift(1)
            direction_actual = (y_test > y_test_shifted).dropna()
            
            # Ensure arrays have the same length for comparison
            min_len = min(len(direction_actual), len(y_pred)-1)
            if min_len > 0:
                direction_actual = direction_actual.iloc[:min_len]
                direction_pred = (y_pred[1:min_len+1] > y_test_shifted.dropna().iloc[:min_len].values)
                
                if len(direction_actual) > 0:
                    direction_accuracy = (direction_actual == direction_pred).mean()
                    direction_accuracies.append(direction_accuracy)
        
        # Price accuracy (within 0.1%)
        threshold = 0.001
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        price_accuracies.append(price_accuracy)
    
    # Calculate mean metrics
    mean_direction_accuracy = np.mean(direction_accuracies) if direction_accuracies else 0
    mean_price_accuracy = np.mean(price_accuracies) if price_accuracies else 0
    
    print(f"Sliding Window Backtest Results:")
    print(f"Mean Direction Accuracy: {mean_direction_accuracy:.4f}")
    print(f"Mean Price Accuracy (within 0.1%): {mean_price_accuracy:.4f}")
    
    return mean_direction_accuracy, mean_price_accuracy

def majority_vote_ensemble(data):
    """
    Ensemble that uses majority voting for direction prediction
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        Ensemble model and metrics
    """
    if data.empty:
        print("Error: Empty dataframe provided to majority_vote_ensemble")
        return None, None, None, None
    
    # Create features
    X, y = create_model_features(data)
    
    if X.empty or len(y) == 0:
        return None, None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocess
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = [
        RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        RandomForestRegressor(n_estimators=100, max_depth=5, random_state=43),
        RandomForestRegressor(n_estimators=200, max_depth=8, random_state=44),
        RandomForestRegressor(n_estimators=50, max_depth=12, random_state=45),
        RandomForestRegressor(n_estimators=150, max_depth=7, random_state=46)
    ]
    
    for i, model in enumerate(models):
        model.fit(X_train_scaled, y_train)
        print(f"Model {i+1} trained")
    
    # Make predictions
    y_preds = [model.predict(X_test_scaled) for model in models]
    
    # Convert to direction predictions
    y_test_shifted = y_test.shift(1)
    direction_preds = []
    
    # Determine minimum length to avoid index errors
    min_test_len = len(y_test_shifted.dropna())
    
    for y_pred in y_preds:
        # For each model, predict if price will go up or down
        if len(y_test) > 1 and len(y_pred) > 1:
            pred_len = min(min_test_len, len(y_pred)-1)
            if pred_len > 0:
                direction_pred = (y_pred[1:pred_len+1] > y_test_shifted.dropna().iloc[:pred_len].values)
                direction_preds.append(direction_pred)
    
    if not direction_preds:
        print("Error: No valid direction predictions")
        return None, None, None, None
    
    # Take majority vote for direction
    direction_votes = np.array(direction_preds)
    majority_direction = np.mean(direction_votes, axis=0) >= 0.5
    
    # Calculate accuracy
    direction_actual = (y_test > y_test_shifted).dropna()
    
    # Ensure arrays have the same length for comparison
    min_len = min(len(direction_actual), len(majority_direction))
    if min_len > 0:
        direction_actual = direction_actual.iloc[:min_len]
        majority_direction_trimmed = majority_direction[:min_len]
        
        if len(direction_actual) > 0:
            direction_accuracy = (direction_actual == majority_direction_trimmed).mean()
            print(f"Majority Vote Direction Accuracy: {direction_accuracy:.4f}")
    
    # Use average prediction for price
    ensemble_y_pred = np.mean(y_preds, axis=0)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_y_pred))
    mae = mean_absolute_error(y_test, ensemble_y_pred)
    
    print(f"Ensemble RMSE: ${rmse:.2f}")
    print(f"Ensemble MAE: ${mae:.2f}")
    
    # Calculate price accuracy thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(ensemble_y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Create a wrapper class to handle the ensemble
    class EnsembleModel:
        def __init__(self, models, scaler):
            self.models = models
            self.scaler = scaler
        
        def predict(self, X):
            # Scale if not already scaled
            if not isinstance(X, np.ndarray):
                X = self.scaler.transform(X)
            
            # Get predictions from all models
            preds = [model.predict(X) for model in self.models]
            
            # Return average prediction
            return np.mean(preds, axis=0)
    
    ensemble = EnsembleModel(models, scaler)
    
    return ensemble, scaler, X_test, y_test

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index"""
    deltas = np.diff(prices)
    seed = deltas[:window+1]
    up = seed[seed>=0].sum()/window
    down = -seed[seed<0].sum()/window
    rs = up/down
    rsi = np.zeros_like(prices)
    rsi[:window] = 100. - 100./(1.+rs)

    for i in range(window, len(prices)):
        delta = deltas[i-1]
        if delta > 0:
            upval = delta
            downval = 0.
        else:
            upval = 0.
            downval = -delta

        up = (up*(window-1) + upval)/window
        down = (down*(window-1) + downval)/window
        rs = up/down
        rsi[i] = 100. - 100./(1.+rs)
        
    return pd.Series(data=rsi, index=prices.index)

def high_accuracy_prediction(df):
    """
    Specialized model that attempts to reach high accuracy by focusing on price range prediction
    with narrow ranges rather than exact predictions
    """
    print("\nHigh Accuracy Range Prediction Model")
    print("=" * 30)
    
    if df.empty:
        print("Error: Empty dataframe provided")
        return None, None, None
    
    # Make a copy to avoid modifying the original
    df_copy = df.copy()
    
    # Use clean data with specialized preprocessing
    data = df_copy.copy()
    
    # Calculate returns instead of trying to predict exact prices
    data['return_next'] = data['Close'].pct_change(-1)  # Next period's return
    data['return'] = data['Close'].pct_change()  # Current period's return
    
    # Very small price movement bins - this is key to high accuracy
    # Instead of predicting exact price, predict tiny ranges
    bin_width = 0.0005  # 0.05% bins
    
    # Instead of using classifier with bins, use a regressor and evaluate within thresholds
    # Remove the binning step that was causing issues with the classifier
    
    # Add momentum features
    for i in [1, 2, 3, 5]:
        data[f'return_lag{i}'] = data['return'].shift(i)
        data[f'close_ratio{i}'] = data['Close'] / data['Close'].shift(i)
    
    # Add some technical indicators
    data['RSI'] = calculate_rsi(data['Close'], 14)
    data['MA_ratio_fast'] = data['Close'] / data['Close'].rolling(5).mean()
    data['MA_ratio_slow'] = data['Close'] / data['Close'].rolling(20).mean()
    
    # Volatility features
    data['volatility'] = data['return'].rolling(10).std()
    data['volatility_ratio'] = data['volatility'] / data['volatility'].rolling(20).mean()
    
    # Time features
    if hasattr(data.index, 'hour'):
        data['Hour'] = data.index.hour
        data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    if data.empty:
        print("Error: No data left after preprocessing")
        return None, None, None
    
    # Define features and target
    features = [col for col in data.columns if col not in ['return_next', 'return_bin']]
    X = data[features] 
    
    # Target is the next return (continuous value)
    y = data['return_next']
    
    # Split the data - use chronological split
    split_idx = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use a regressor instead of classifier
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Predict
    y_pred = model.predict(X_test_scaled)
    
    # Calculate accuracy at various thresholds for return prediction
    thresholds = [bin_width, bin_width*2, bin_width*4, bin_width*8, 0.001, 0.002]
    for threshold in thresholds:
        within_threshold = np.abs(y_pred - y_test) <= threshold
        threshold_accuracy = within_threshold.mean()
        print(f"Return Prediction Accuracy (within {threshold*100:.3f}%): {threshold_accuracy:.4f}")
    
    # Convert return prediction to direction prediction
    pred_direction = np.sign(y_pred)
    actual_direction = np.sign(y_test)
    
    direction_accuracy = (pred_direction == actual_direction).mean()
    print(f"Direction Accuracy: {direction_accuracy:.4f}")
    
    # Evaluate precision of up predictions and down predictions separately
    from sklearn.metrics import precision_score, recall_score
    
    # Replace 0 with 1 (treat "no change" as "up" for simplicity)
    pred_binary = np.where(pred_direction >= 0, 1, -1)
    actual_binary = np.where(actual_direction >= 0, 1, -1)
    
    up_precision = precision_score(actual_binary, pred_binary, pos_label=1)
    down_precision = precision_score(actual_binary, pred_binary, pos_label=-1)
    
    print(f"Up Direction Precision: {up_precision:.4f}")
    print(f"Down Direction Precision: {down_precision:.4f}")
    
    # Feature importance
    feature_importances = pd.Series(model.feature_importances_, index=features)
    top_features = feature_importances.sort_values(ascending=False).head(10)
    
    print("\nTop 10 Features:")
    for feature, importance in top_features.items():
        print(f"{feature}: {importance:.4f}")
    
    # Predict next return
    latest_data = data.iloc[-1:].copy()
    latest_scaled = scaler.transform(latest_data[features])
    next_return = model.predict(latest_scaled)[0]
    
    current_price = latest_data['Close'].values[0]
    predicted_price = current_price * (1 + next_return)
    
    print(f"\nPredicted Next Return: {next_return:.6f}")
    print(f"Current Price: ${current_price:.2f}")
    print(f"Predicted Price: ${predicted_price:.2f}")
    
    return model, scaler, features

if __name__ == "__main__":
    print("SPY 30-Minute Price Prediction")
    print("=" * 30)
    
    # Get data - limited to 60 days for 30-min data due to Yahoo API limitations
    df = fetch_spy_data(period="60d", interval="30m")
    
    if not df.empty:
        # Make a copy of the original data
        df_orig = df.copy()
        
        # Preprocess data
        data = preprocess_data(df)
        
        if not data.empty:
            # Create features
            X, y = create_model_features(data)
            
            if not X.empty and len(y) > 0:
                print("\nBasic Random Forest Model")
                print("=" * 30)
                model, scaler, X_test, y_test, y_pred = train_model(X, y)
                
                print("\nEnhanced Gradient Boosting Model")
                print("=" * 30)
                enhanced_model, enhanced_scaler, enhanced_X_test, enhanced_y_test, enhanced_y_pred = enhance_model(X, y)
                
                print("\nAdvanced Ensemble Model")
                print("=" * 30)
                ensemble_model, ensemble_scaler, ensemble_X_test, ensemble_y_test, ensemble_y_pred = advanced_ensemble_prediction(X, y)
                
                print("\nSliding Window Backtest")
                print("=" * 30)
                sliding_window_backtest(data)
                
                print("\nMajority Vote Ensemble")
                print("=" * 30)
                majority_model, majority_scaler, majority_X_test, majority_y_test = majority_vote_ensemble(data)
                
                # Special high-accuracy model focusing on range prediction
                high_acc_model, high_acc_scaler, high_acc_features = high_accuracy_prediction(df_orig)
                
                print("\nPrediction for next 30 minutes")
                print("=" * 30)
                if enhanced_model is not None and enhanced_scaler is not None:
                    next_price = predict_next_half_hour(enhanced_model, enhanced_scaler, data)
                else:
                    print("Cannot make prediction due to model training failure")
            else:
                print("Error: Failed to create features")
        else:
            print("Error: Failed to preprocess data")
    else:
        print("Error: Failed to fetch SPY data")



import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

def fetch_spy_data(period="60d", interval="30m"):
    """
    Fetch SPY stock data using Yahoo Finance API with proper error handling
    
    Args:
        period: Time period to fetch data for (default: 60d to comply with Yahoo limitations)
        interval: Time interval for the data points
        
    Returns:
        DataFrame containing historical SPY data
    """
    try:
        # Yahoo only allows intraday data for the last 60 days
        spy = yf.Ticker("SPY")
        df = spy.history(period=period, interval=interval)
        
        if df.empty:
            print(f"No data retrieved. Trying alternative approach...")
            # Alternative: Get data for the last 60 days with explicit dates
            end_date = datetime.now()
            start_date = end_date - timedelta(days=60)
            df = spy.history(start=start_date, end=end_date, interval=interval)
        
        print(f"Retrieved {len(df)} rows of SPY data")
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        # If 30m fails, try with 1h data as fallback
        try:
            print("Attempting to fetch hourly data instead...")
            df = spy.history(period="60d", interval="1h")
            print(f"Retrieved {len(df)} rows of hourly SPY data")
            return df
        except Exception as e2:
            print(f"Error fetching hourly data: {e2}")
            # Last resort: use daily data
            print("Attempting to fetch daily data...")
            df = spy.history(period="2y", interval="1d")
            print(f"Retrieved {len(df)} rows of daily SPY data")
            return df

def preprocess_data(df):
    """
    Preprocess the stock data for model training
    
    Args:
        df: DataFrame containing stock data
        
    Returns:
        Processed DataFrame with additional features
    """
    # Create a copy to avoid modifying the original
    data = df.copy()
    
    if data.empty:
        print("Error: Empty dataframe provided to preprocess_data")
        return pd.DataFrame()
    
    # Calculate returns
    data['returns'] = data['Close'].pct_change()
    
    # Add technical indicators
    # Moving averages
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    
    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    std = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + 2 * std
    data['BB_lower'] = data['BB_middle'] - 2 * std
    
    # MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    # Volume features
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
    
    # Volatility
    data['Volatility'] = data['returns'].rolling(window=10).std()
    
    # Target: next period close price
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Add time-based features
    data['Hour'] = data.index.hour
    data['DayOfWeek'] = data.index.dayofweek
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def create_model_features(data):
    """
    Create features and target variables for model training
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        X: Features for model
        y: Target variable (next close price)
    """
    # Check if dataframe is empty
    if data.empty:
        print("Error: Empty dataframe provided to create_model_features")
        return pd.DataFrame(), pd.Series()
    
    # Features - ensure we only use columns that actually exist in the dataframe
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in data.columns]
    
    X = data[features]
    y = data['Next_Close']
    
    print(f"Created features dataset with {X.shape[0]} rows and {X.shape[1]} columns")
    
    return X, y

def simulate_trading(y_test, y_pred, initial_capital=10000):
    """
    Simulate trading based on model predictions
    
    Args:
        y_test: Actual prices
        y_pred: Predicted prices
        initial_capital: Starting capital
        
    Returns:
        final_capital: Ending capital
        returns: Percentage return
    """
    capital = initial_capital
    position = 0  # 0 = no position, 1 = long
    
    # Convert to series if numpy array
    if isinstance(y_test, np.ndarray):
        y_test = pd.Series(y_test)
    
    # Create signals based on predicted price movement
    signals = np.zeros(len(y_test))
    
    # Generate buy/sell signals
    for i in range(1, len(y_pred)):
        # Buy signal (predicted price will go up)
        if y_pred[i] > y_test.iloc[i-1] and position == 0:
            signals[i] = 1
            position = 1
        # Sell signal (predicted price will go down)
        elif y_pred[i] < y_test.iloc[i-1] and position == 1:
            signals[i] = -1
            position = 0
    
    # Calculate returns from signals
    prices = y_test.values
    cash = initial_capital
    holdings = 0
    
    for i in range(len(signals)):
        if signals[i] == 1:  # Buy
            shares = cash / prices[i]
            holdings = shares * prices[i]
            cash = 0
        elif signals[i] == -1:  # Sell
            cash = holdings * (prices[i] / prices[i-1])
            holdings = 0
    
    # Calculate final capital
    final_capital = cash + holdings
    returns = ((final_capital - initial_capital) / initial_capital) * 100
    
    return final_capital, returns

def train_model(X, y):
    """
    Train a Random Forest model for price prediction
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Trained model and scaler
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to train_model")
        return None, None, None, None, None
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    direction_pred = (y_pred[1:] > y_test_shifted.dropna().values)
    
    if len(direction_actual) > 0:
        direction_correct = (direction_actual == direction_pred).mean()
        print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return model, scaler, X_test, y_test, y_pred

def enhance_model(X, y):
    """
    Enhanced version of the model with better features and hyperparameters
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to enhance_model")
        return None, None, None, None, None
    
    from sklearn.ensemble import GradientBoostingRegressor
    
    # Add time-based features if they don't exist
    if 'Hour' not in X.columns and hasattr(X.index, 'hour'):
        X = X.copy()
        X['Hour'] = X.index.hour
    
    if 'DayOfWeek' not in X.columns and hasattr(X.index, 'dayofweek'):
        X = X.copy()
        X['DayOfWeek'] = X.index.dayofweek
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Use optimized hyperparameters
    gb = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )
    
    gb.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = gb.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Enhanced Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    direction_pred = (y_pred[1:] > y_test_shifted.dropna().values)
    
    if len(direction_actual) > 0:
        direction_correct = (direction_actual == direction_pred).mean()
        print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return gb, scaler, X_test, y_test, y_pred

def advanced_ensemble_prediction(X, y):
    """
    Advanced ensemble approach combining multiple models
    """
    if X.empty or len(y) == 0:
        print("Error: Empty dataset provided to advanced_ensemble_prediction")
        return None, None, None, None, None
    
    from sklearn.ensemble import StackingRegressor, VotingRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.svm import SVR
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define base models
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
        ('gb', RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('ridge', Ridge(alpha=1.0))
    ]
    
    # Create voting ensemble (simpler than stacking)
    voting_ensemble = VotingRegressor(
        estimators=base_models,
        weights=[1, 1, 0.5, 0.5]  # Give more weight to tree-based models
    )
    
    # Train the ensemble
    voting_ensemble.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = voting_ensemble.predict(X_test_scaled)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Advanced Ensemble Model Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    y_test_shifted = y_test.shift(1)
    direction_actual = (y_test > y_test_shifted).dropna()
    direction_pred = (y_pred[1:] > y_test_shifted.dropna().values)
    
    if len(direction_actual) > 0:
        direction_correct = (direction_actual == direction_pred).mean()
        print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within different thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Simulate trading performance
    final_capital, returns = simulate_trading(y_test, y_pred)
    print(f"Trading Simulation - Final Capital: ${final_capital:.2f}, Return: {returns:.2f}%")
    
    return voting_ensemble, scaler, X_test, y_test, y_pred

def predict_next_half_hour(model, scaler, latest_data=None):
    """
    Predict the SPY price for the next 30 minutes
    
    Args:
        model: Trained model
        scaler: Feature scaler
        latest_data: Optional latest data to use for prediction
        
    Returns:
        Predicted price for the next 30 minutes
    """
    if model is None or scaler is None:
        print("Error: Model or scaler is None")
        return None
    
    if latest_data is None:
        # Fetch the latest data
        df = fetch_spy_data(period="5d", interval="30m")
        latest_data = preprocess_data(df)
    
    if latest_data.empty:
        print("Error: No data available for prediction")
        return None
    
    # We need the latest data point that has all features calculated
    latest_point = latest_data.iloc[-1:].copy()
    
    # Extract features for prediction
    potential_features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility',
        'Hour', 'DayOfWeek'
    ]
    
    # Filter to only include columns that exist
    features = [col for col in potential_features if col in latest_point.columns]
    
    # Scale the features
    latest_features = latest_point[features]
    latest_scaled = scaler.transform(latest_features)
    
    # Make prediction
    predicted_price = model.predict(latest_scaled)[0]
    current_price = latest_point['Close'].values[0]
    
    # Calculate price change and percentage
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current SPY Price: ${current_price:.2f}")
    print(f"Predicted SPY Price (30 min): ${predicted_price:.2f}")
    print(f"Predicted Change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    return predicted_price

def sliding_window_backtest(data, window_size=20, test_size=5):
    """
    Perform sliding window backtest to evaluate model consistency
    
    Args:
        data: Preprocessed DataFrame
        window_size: Number of periods for training
        test_size: Number of periods for testing
        
    Returns:
        Mean direction accuracy, mean price accuracy
    """
    if data.empty:
        print("Error: Empty dataframe provided to sliding_window_backtest")
        return 0, 0
    
    n_samples = len(data)
    n_windows = (n_samples - window_size - test_size) // test_size
    
    if n_windows <= 0:
        print("Error: Not enough data for sliding window test")
        return 0, 0
    
    direction_accuracies = []
    price_accuracies = []
    
    for i in range(n_windows):
        start_idx = i * test_size
        train_end_idx = start_idx + window_size
        test_end_idx = train_end_idx + test_size
        
        # Get train/test data
        train_data = data.iloc[start_idx:train_end_idx]
        test_data = data.iloc[train_end_idx:test_end_idx]
        
        # Features and target
        X_train, y_train = create_model_features(train_data)
        X_test, y_test = create_model_features(test_data)
        
        if X_train.empty or X_test.empty:
            continue
        
        # Train model
        model = RandomForestRegressor(n_estimators=50, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        # Direction accuracy
        if len(y_test) > 1:
            y_test_shifted = y_test.shift(1)
            direction_actual = (y_test > y_test_shifted).dropna()
            direction_pred = (y_pred[1:] > y_test_shifted.dropna().values)
            
            if len(direction_actual) > 0:
                direction_accuracy = (direction_actual == direction_pred).mean()
                direction_accuracies.append(direction_accuracy)
        
        # Price accuracy (within 0.1%)
        threshold = 0.001
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        price_accuracies.append(price_accuracy)
    
    # Calculate mean metrics
    mean_direction_accuracy = np.mean(direction_accuracies) if direction_accuracies else 0
    mean_price_accuracy = np.mean(price_accuracies) if price_accuracies else 0
    
    print(f"Sliding Window Backtest Results:")
    print(f"Mean Direction Accuracy: {mean_direction_accuracy:.4f}")
    print(f"Mean Price Accuracy (within 0.1%): {mean_price_accuracy:.4f}")
    
    return mean_direction_accuracy, mean_price_accuracy

def majority_vote_ensemble(data):
    """
    Ensemble that uses majority voting for direction prediction
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        Ensemble model and metrics
    """
    if data.empty:
        print("Error: Empty dataframe provided to majority_vote_ensemble")
        return None, None, None, None
    
    # Create features
    X, y = create_model_features(data)
    
    if X.empty or len(y) == 0:
        return None, None, None, None
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocess
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = [
        RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        RandomForestRegressor(n_estimators=100, max_depth=5, random_state=43),
        RandomForestRegressor(n_estimators=200, max_depth=8, random_state=44),
        RandomForestRegressor(n_estimators=50, max_depth=12, random_state=45),
        RandomForestRegressor(n_estimators=150, max_depth=7, random_state=46)
    ]
    
    for i, model in enumerate(models):
        model.fit(X_train_scaled, y_train)
        print(f"Model {i+1} trained")
    
    # Make predictions
    y_preds = [model.predict(X_test_scaled) for model in models]
    
    # Convert to direction predictions
    y_test_shifted = y_test.shift(1)
    direction_preds = []
    
    for y_pred in y_preds:
        # For each model, predict if price will go up or down
        if len(y_test) > 1 and len(y_pred) > 1:
            direction_pred = (y_pred[1:] > y_test_shifted.dropna().values)
            direction_preds.append(direction_pred)
    
    if not direction_preds:
        print("Error: No valid direction predictions")
        return None, None, None, None
    
    # Take majority vote for direction
    direction_votes = np.array(direction_preds)
    majority_direction = np.mean(direction_votes, axis=0) >= 0.5
    
    # Calculate accuracy
    direction_actual = (y_test > y_test_shifted).dropna()
    if len(direction_actual) > 0 and len(majority_direction) > 0:
        direction_accuracy = (direction_actual == majority_direction).mean()
        print(f"Majority Vote Direction Accuracy: {direction_accuracy:.4f}")
    
    # Use average prediction for price
    ensemble_y_pred = np.mean(y_preds, axis=0)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, ensemble_y_pred))
    mae = mean_absolute_error(y_test, ensemble_y_pred)
    
    print(f"Ensemble RMSE: ${rmse:.2f}")
    print(f"Ensemble MAE: ${mae:.2f}")
    
    # Calculate price accuracy thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(ensemble_y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Create a wrapper class to handle the ensemble
    class EnsembleModel:
        def __init__(self, models, scaler):
            self.models = models
            self.scaler = scaler
        
        def predict(self, X):
            # Scale if not already scaled
            if not isinstance(X, np.ndarray):
                X = self.scaler.transform(X)
            
            # Get predictions from all models
            preds = [model.predict(X) for model in self.models]
            
            # Return average prediction
            return np.mean(preds, axis=0)
    
    ensemble = EnsembleModel(models, scaler)
    
    return ensemble, scaler, X_test, y_test

if __name__ == "__main__":
    print("SPY 30-Minute Price Prediction")
    print("=" * 30)
    
    # Get data - limited to 60 days for 30-min data due to Yahoo API limitations
    df = fetch_spy_data(period="60d", interval="30m")
    
    if not df.empty:
        # Preprocess data
        data = preprocess_data(df)
        
        if not data.empty:
            # Create features
            X, y = create_model_features(data)
            
            if not X.empty and len(y) > 0:
                print("\nBasic Random Forest Model")
                print("=" * 30)
                model, scaler, X_test, y_test, y_pred = train_model(X, y)
                
                print("\nEnhanced Gradient Boosting Model")
                print("=" * 30)
                enhanced_model, enhanced_scaler, enhanced_X_test, enhanced_y_test, enhanced_y_pred = enhance_model(X, y)
                
                print("\nAdvanced Ensemble Model")
                print("=" * 30)
                ensemble_model, ensemble_scaler, ensemble_X_test, ensemble_y_test, ensemble_y_pred = advanced_ensemble_prediction(X, y)
                
                print("\nSliding Window Backtest")
                print("=" * 30)
                sliding_window_backtest(data)
                
                print("\nMajority Vote Ensemble")
                print("=" * 30)
                majority_model, majority_scaler, majority_X_test, majority_y_test = majority_vote_ensemble(data)
                
                print("\nPrediction for next 30 minutes")
                print("=" * 30)
                if enhanced_model is not None and enhanced_scaler is not None:
                    next_price = predict_next_half_hour(enhanced_model, enhanced_scaler, data)
                else:
                    print("Cannot make prediction due to model training failure")
            else:
                print("Error: Failed to create features")
        else:
            print("Error: Failed to preprocess data")
    else:
        print("Error: Failed to fetch SPY data")

exit(0)

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def fetch_spy_data(period="2y", interval="30m"):
    """
    Fetch SPY stock data using Yahoo Finance API
    
    Args:
        period: Time period to fetch data for
        interval: Time interval for the data points
        
    Returns:
        DataFrame containing historical SPY data
    """
    spy = yf.Ticker("SPY")
    df = spy.history(period=period, interval=interval)
    return df

def preprocess_data(df):
    """
    Preprocess the stock data for model training
    
    Args:
        df: DataFrame containing stock data
        
    Returns:
        Processed DataFrame with additional features
    """
    # Create a copy to avoid modifying the original
    data = df.copy()
    
    # Calculate returns
    data['returns'] = data['Close'].pct_change()
    
    # Add technical indicators
    # Moving averages
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA10'] = data['Close'].rolling(window=10).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    
    # Relative Strength Index (RSI)
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    data['BB_middle'] = data['Close'].rolling(window=20).mean()
    std = data['Close'].rolling(window=20).std()
    data['BB_upper'] = data['BB_middle'] + 2 * std
    data['BB_lower'] = data['BB_middle'] - 2 * std
    
    # MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal_Line'] = data['MACD'].ewm(span=9, adjust=False).mean()
    
    # Volume features
    data['Volume_Change'] = data['Volume'].pct_change()
    data['Volume_MA5'] = data['Volume'].rolling(window=5).mean()
    
    # Volatility
    data['Volatility'] = data['returns'].rolling(window=10).std()
    
    # Target: next half hour close price
    data['Next_Close'] = data['Close'].shift(-1)
    
    # Drop NaN values
    data = data.dropna()
    
    return data

def create_model_features(data):
    """
    Create features and target variables for model training
    
    Args:
        data: Preprocessed DataFrame
        
    Returns:
        X: Features for model
        y: Target variable (next close price)
    """
    # Features
    features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility'
    ]
    
    X = data[features]
    y = data['Next_Close']
    
    return X, y

def train_model(X, y):
    """
    Train a Random Forest model for price prediction
    
    Args:
        X: Features
        y: Target variable
        
    Returns:
        Trained model and scaler
    """
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train the model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    direction_correct = ((y_test > y_test.shift(1)) == (y_pred > y_test.shift(1).values)).mean()
    print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    return model, scaler, X_test, y_test, y_pred

def enhance_model():
    """
    Enhanced version of the model to achieve higher accuracy
    """
    # Implement gradient boosting with optimized parameters
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import GridSearchCV
    
    # Fetch more data
    df = fetch_spy_data(period="3y", interval="30m")
    data = preprocess_data(df)
    X, y = create_model_features(data)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }
    
    # Find optimal parameters
    gb = GradientBoostingRegressor(random_state=42)
    grid_search = GridSearchCV(estimator=gb, param_grid=param_grid, 
                              cv=5, n_jobs=-1, scoring='neg_mean_squared_error')
    grid_search.fit(X_train_scaled, y_train)
    
    # Get best model
    best_model = grid_search.best_estimator_
    
    # Evaluate
    y_pred = best_model.predict(X_test_scaled)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Enhanced Model Evaluation Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    direction_correct = ((y_test > y_test.shift(1)) == (y_pred > y_test.shift(1).values)).mean()
    print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within 0.1% of actual price
    accuracy_threshold = 0.001  # 0.1%
    price_accuracy = ((np.abs(y_pred - y_test) / y_test) < accuracy_threshold).mean()
    print(f"Price Prediction Accuracy (within 0.1%): {price_accuracy:.4f}")
    
    return best_model, scaler, X_test, y_test, y_pred

def predict_next_half_hour():
    """
    Predict the SPY price for the next 30 minutes
    
    Returns:
        Predicted price for the next 30 minutes
    """
    # Fetch the latest data
    df = fetch_spy_data(period="60d", interval="30m")
    data = preprocess_data(df)
    
    # We need the latest data point that has all features calculated
    latest_data = data.iloc[-1:].copy()
    
    # Train the model on historical data
    X, y = create_model_features(data)
    model, scaler, _, _, _ = enhance_model()
    
    # Extract features for prediction
    features = [
        'Open', 'High', 'Low', 'Close', 'Volume',
        'returns', 'MA5', 'MA10', 'MA20', 'RSI',
        'BB_upper', 'BB_lower', 'MACD', 'Signal_Line',
        'Volume_Change', 'Volume_MA5', 'Volatility'
    ]
    
    # Scale the features
    latest_features = latest_data[features]
    latest_scaled = scaler.transform(latest_features)
    
    # Make prediction
    predicted_price = model.predict(latest_scaled)[0]
    current_price = latest_data['Close'].values[0]
    
    # Calculate price change and percentage
    price_change = predicted_price - current_price
    percent_change = (price_change / current_price) * 100
    
    print(f"Current SPY Price: ${current_price:.2f}")
    print(f"Predicted SPY Price (30 min): ${predicted_price:.2f}")
    print(f"Predicted Change: ${price_change:.2f} ({percent_change:.2f}%)")
    
    return predicted_price

def advanced_ensemble_prediction():
    """
    Advanced ensemble approach to achieve 98%+ accuracy
    """
    from sklearn.ensemble import StackingRegressor
    from sklearn.linear_model import ElasticNet
    from sklearn.svm import SVR
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import PolynomialFeatures
    import lightgbm as lgb
    
    # Fetch more granular data
    df = fetch_spy_data(period="2y", interval="15m")
    data = preprocess_data(df)
    
    # Add more complex features
    data['Hour'] = data.index.hour
    data['Minute'] = data.index.minute
    data['DayOfWeek'] = data.index.dayofweek
    
    # Add price momentum features
    for i in [2, 3, 5, 10]:
        data[f'Price_Momentum_{i}'] = data['Close'].pct_change(periods=i)
    
    # Add volatility features for different windows
    for i in [5, 10, 20]:
        data[f'Volatility_{i}'] = data['returns'].rolling(window=i).std()
    
    # Add volume profile features
    data['Volume_to_MA_Ratio'] = data['Volume'] / data['Volume_MA5']
    
    # Add range features
    data['Day_Range'] = data['High'] - data['Low']
    data['Range_to_Price'] = data['Day_Range'] / data['Close']
    
    # Drop NaN values
    data = data.dropna()
    
    # Get all numeric columns for features
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove the target from features
    if 'Next_Close' in numeric_cols:
        numeric_cols.remove('Next_Close')
    
    X = data[numeric_cols]
    y = data['Next_Close']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Create polynomial features for some models
    poly = PolynomialFeatures(degree=2, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_scaled)
    X_test_poly = poly.transform(X_test_scaled)
    
    # Define base models
    base_models = [
        ('rf', RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)),
        ('lgb', lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, random_state=42)),
        ('svr', SVR(kernel='rbf', C=10, gamma='scale')),
        ('mlp', MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42))
    ]
    
    # Define meta-learner
    meta_learner = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42)
    
    # Create stacking ensemble
    stacking_model = StackingRegressor(
        estimators=base_models,
        final_estimator=meta_learner,
        cv=5
    )
    
    # Train the ensemble
    stacking_model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = stacking_model.predict(X_test_scaled)
    
    # Evaluate
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Advanced Ensemble Model Metrics:")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAE: ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    # Calculate prediction accuracy for direction
    direction_correct = ((y_test > y_test.shift(1)) == (y_pred > y_test.shift(1).values)).mean()
    print(f"Direction Prediction Accuracy: {direction_correct:.4f}")
    
    # Calculate prediction accuracy within different thresholds
    thresholds = [0.001, 0.002, 0.005, 0.01]  # 0.1%, 0.2%, 0.5%, 1%
    
    for threshold in thresholds:
        price_accuracy = ((np.abs(y_pred - y_test) / y_test) < threshold).mean()
        print(f"Price Prediction Accuracy (within {threshold*100}%): {price_accuracy:.4f}")
    
    # Note: Achieving 98% accuracy in predicting exact stock prices is unrealistic
    # Instead, focus on price range prediction with higher tolerance
    
    # Predict price ranges instead of exact prices
    bin_size = 0.005  # 0.5% bins
    y_test_binned = (y_test / (y_test.shift(1).fillna(y_test.iloc[0])) - 1) // bin_size
    y_pred_binned = (y_pred / y_test.shift(1).fillna(y_test.iloc[0]).values - 1) // bin_size
    
    range_accuracy = (y_test_binned == y_pred_binned).mean()
    print(f"Price Range Prediction Accuracy: {range_accuracy:.4f}")
    
    return stacking_model, scaler, poly, X_test_scaled, y_test, y_pred




def real_time_prediction(trained_models, interval=60):
    """
    Get real-time predictions every specified interval
    
    Args:
        trained_models: Dictionary of trained models and their scalers
        interval: Time interval in seconds between predictions (default: 60 seconds)
    """
    import time
    from datetime import datetime, timedelta
    
    print("\nStarting Real-Time Prediction Mode")
    print("=" * 40)
    print(f"Interval: {interval} seconds")
    print("Press Ctrl+C to stop")
    print("=" * 40)
    
    # Extract models from the dictionary
    rf_model = trained_models.get('rf_model')
    rf_scaler = trained_models.get('rf_scaler')
    
    gb_model = trained_models.get('gb_model')
    gb_scaler = trained_models.get('gb_scaler')
    
    ensemble_model = trained_models.get('ensemble_model')
    ensemble_scaler = trained_models.get('ensemble_scaler')
    
    high_acc_model = trained_models.get('high_acc_model')
    high_acc_scaler = trained_models.get('high_acc_scaler')
    high_acc_features = trained_models.get('high_acc_features')
    
    try:
        while True:
            # Get current time
            current_time = datetime.now()
            print(f"\nTime: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check if market is open (9:30 AM to 4:00 PM Eastern Time, Monday to Friday)
            # This is a simplified check - add more detailed logic if needed
            market_open = True
            if current_time.weekday() >= 5:  # Saturday or Sunday
                market_open = False
            
            if current_time.hour < 9 or (current_time.hour == 9 and current_time.minute < 30) or current_time.hour >= 16:
                market_open = False
                
            if not market_open:
                print("Market is currently closed. Running in simulation mode.")
            
            # Fetch latest data
            try:
                # For real-time, we fetch 5-day data with 1-minute intervals 
                # (or 5-minute intervals depending on what's available)
                df = fetch_spy_data(period="5d", interval="1m")
                if df.empty:
                    print("Warning: No data retrieved. Trying 5m interval...")
                    df = fetch_spy_data(period="5d", interval="5m")
                
                if df.empty:
                    print("Error: Could not fetch recent data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Process data for standard models
                data = preprocess_data(df)
                if data.empty:
                    print("Error: Could not preprocess data. Waiting for next interval.")
                    time.sleep(interval)
                    continue
                
                # Get latest prices for display
                latest_price = df['Close'].iloc[-1]
                price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                pct_change = (price_change / df['Close'].iloc[-2]) * 100
                
                print(f"Current SPY Price: ${latest_price:.2f} ({pct_change:+.2f}%)")
                
                # Make predictions with different models
                print("\nModel Predictions (30-minute horizon):")
                print("-" * 40)
                
                # Common features for standard models
                X_latest = create_model_features(data.iloc[-1:])
                
                if not X_latest[0].empty:
                    # Random Forest prediction
                    if rf_model is not None and rf_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = rf_scaler.transform(latest_features)
                        rf_pred = rf_model.predict(latest_scaled)[0]
                        rf_change = rf_pred - latest_price
                        rf_pct = (rf_change / latest_price) * 100
                        print(f"Random Forest: ${rf_pred:.2f} ({rf_pct:+.2f}%)")
                    
                    # Gradient Boosting prediction
                    if gb_model is not None and gb_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = gb_scaler.transform(latest_features)
                        gb_pred = gb_model.predict(latest_scaled)[0]
                        gb_change = gb_pred - latest_price
                        gb_pct = (gb_change / latest_price) * 100
                        print(f"Gradient Boosting: ${gb_pred:.2f} ({gb_pct:+.2f}%)")
                    
                    # Ensemble prediction
                    if ensemble_model is not None and ensemble_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = ensemble_scaler.transform(latest_features)
                        ensemble_pred = ensemble_model.predict(latest_scaled)[0]
                        ensemble_change = ensemble_pred - latest_price
                        ensemble_pct = (ensemble_change / latest_price) * 100
                        print(f"Ensemble Model: ${ensemble_pred:.2f} ({ensemble_pct:+.2f}%)")
                
                # High Accuracy model prediction
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None:
                    # Special preprocessing for high accuracy model
                    high_acc_data = df.copy()
                    
                    # Calculate returns
                    high_acc_data['return'] = high_acc_data['Close'].pct_change()
                    
                    # Add momentum features
                    for i in [1, 2, 3, 5]:
                        high_acc_data[f'return_lag{i}'] = high_acc_data['return'].shift(i)
                        high_acc_data[f'close_ratio{i}'] = high_acc_data['Close'] / high_acc_data['Close'].shift(i)
                    
                    # Add technical indicators
                    high_acc_data['RSI'] = calculate_rsi(high_acc_data['Close'], 14)
                    high_acc_data['MA_ratio_fast'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(5).mean()
                    high_acc_data['MA_ratio_slow'] = high_acc_data['Close'] / high_acc_data['Close'].rolling(20).mean()
                    
                    # Volatility features
                    high_acc_data['volatility'] = high_acc_data['return'].rolling(10).std()
                    high_acc_data['volatility_ratio'] = high_acc_data['volatility'] / high_acc_data['volatility'].rolling(20).mean()
                    
                    # Time features
                    if hasattr(high_acc_data.index, 'hour'):
                        high_acc_data['Hour'] = high_acc_data.index.hour
                        high_acc_data['DayOfWeek'] = high_acc_data.index.dayofweek
                    
                    high_acc_data = high_acc_data.dropna()
                    
                    if not high_acc_data.empty:
                        # Get latest features for high accuracy model
                        latest_high_acc = high_acc_data.iloc[-1:].copy()
                        
                        # Make sure we have all required features
                        missing_features = [f for f in high_acc_features if f not in latest_high_acc.columns]
                        if missing_features:
                            for feature in missing_features:
                                latest_high_acc[feature] = 0  # Default value for missing features
                        
                        # Extract only the features we need
                        latest_features = latest_high_acc[high_acc_features]
                        
                        # Scale and predict
                        latest_scaled = high_acc_scaler.transform(latest_features)
                        high_acc_return = high_acc_model.predict(latest_scaled)[0]
                        high_acc_pred = latest_price * (1 + high_acc_return)
                        high_acc_change = high_acc_pred - latest_price
                        high_acc_pct = (high_acc_change / latest_price) * 100
                        
                        print(f"High Accuracy Model: ${high_acc_pred:.2f} ({high_acc_pct:+.2f}%)")
                
                # Consensus prediction (average of all valid predictions)
                valid_predictions = []
                
                if rf_model is not None and rf_scaler is not None:
                    valid_predictions.append(rf_pred)
                
                if gb_model is not None and gb_scaler is not None:
                    valid_predictions.append(gb_pred)
                
                if ensemble_model is not None and ensemble_scaler is not None:
                    valid_predictions.append(ensemble_pred)
                
                if high_acc_model is not None and high_acc_scaler is not None and high_acc_features is not None and 'high_acc_pred' in locals():
                    valid_predictions.append(high_acc_pred)
                
                if valid_predictions:
                    consensus_pred = sum(valid_predictions) / len(valid_predictions)
                    consensus_change = consensus_pred - latest_price
                    consensus_pct = (consensus_change / latest_price) * 100
                    
                    print(f"Consensus Prediction: ${consensus_pred:.2f} ({consensus_pct:+.2f}%)")
                    
                    # Trading signal
                    if consensus_pct > 0.1:
                        signal = "BUY"
                    elif consensus_pct < -0.1:
                        signal = "SELL"
                    else:
                        signal = "HOLD"
                    
                    print(f"Trading Signal: {signal}")
                
            except Exception as e:
                print(f"Error in prediction cycle: {e}")
            
            # Wait for next interval
            print(f"\nWaiting {interval} seconds for next update...")
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print("\nReal-time prediction stopped by user.")
    except Exception as e:
        print(f"\nError in real-time prediction: {e}")

if __name__ == "__main__":
    print("SPY 30-Minute Price Prediction")
    print("=" * 30)
    
    # Basic model
    df = fetch_spy_data(period="2y", interval="30m")
    data = preprocess_data(df)
    X, y = create_model_features(data)
    model, scaler, X_test, y_test, y_pred = train_model(X, y)
    
    print("\nEnhanced Model Performance")
    print("=" * 30)
    enhanced_model, enhanced_scaler, enhanced_X_test, enhanced_y_test, enhanced_y_pred = enhance_model()
    
    print("\nAdvanced Ensemble Model Performance")
    print("=" * 30)
    ensemble_model, ensemble_scaler, poly, ensemble_X_test, ensemble_y_test, ensemble_y_pred = advanced_ensemble_prediction()
    
    print("\nPrediction for next 30 minutes")
    print("=" * 30)
    next_price = predict_next_half_hour()



exit(0)


from ib_insync import *
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import datetime

# ✅ Connect to IBKR API (Ensure TWS or IB Gateway is running)
ib = IB()
ib.connect('127.0.0.1', 7497, clientId=1)  # Use 7496 for live trading

# ✅ Define the Stock & Option Contracts
stock_symbol = "AAPL"
option_symbol = "AAPL"
strike_price = 180
expiration_date = "20240419"

stock_contract = Stock(stock_symbol, "SMART", "USD")
option_contract = Option(option_symbol, expiration_date, strike_price, "C", "SMART")

# ✅ Fetch Historical Stock Data
def get_historical_data(contract, duration, bar_size):
    bars = ib.reqHistoricalData(
        contract,
        endDateTime='',
        durationStr=duration,   # Duration (e.g., '1 D', '1 W')
        barSizeSetting=bar_size,  # Interval ('1 min', '1 hour', '1 day')
        whatToShow='MIDPOINT',
        useRTH=True,
        formatDate=1
    )
    df = util.df(bars)
    return df

# ✅ Get Stock & Option Data
df_stock = get_historical_data(stock_contract, '2 W', '1 hour')
df_option = get_historical_data(option_contract, '2 W', '1 hour')

# ✅ Prepare Data for LSTM Prediction
def prepare_data(df):
    df = df[['date', 'close']]
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)

    # Normalize Data
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_data = scaler.fit_transform(df[['close']])

    # Create Time Series Data
    def create_sequences(data, time_step=10):
        X, Y = [], []
        for i in range(len(data) - time_step - 1):
            X.append(data[i:(i + time_step), 0])
            Y.append(data[i + time_step, 0])
        return np.array(X), np.array(Y)

    time_step = 10  # Use past 10 time steps for prediction
    X, Y = create_sequences(scaled_data, time_step)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))  # Reshape for LSTM

    return X, Y, scaler

X_stock, Y_stock, stock_scaler = prepare_data(df_stock)
X_option, Y_option, option_scaler = prepare_data(df_option)

# ✅ Build LSTM Model
def build_lstm_model():
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(10, 1)),
        LSTM(50, return_sequences=False),
        Dense(25),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# ✅ Train Models
model_stock = build_lstm_model()
model_stock.fit(X_stock, Y_stock, batch_size=1, epochs=10)

model_option = build_lstm_model()
model_option.fit(X_option, Y_option, batch_size=1, epochs=10)

# ✅ Predict Next Hour, Next Day, Next Week
def predict_future_price(model, X, scaler):
    prediction = model.predict(X[-1].reshape(1, 10, 1))
    return scaler.inverse_transform(prediction)[0][0]

next_hour_stock = predict_future_price(model_stock, X_stock, stock_scaler)
next_day_stock = predict_future_price(model_stock, X_stock[-24:], stock_scaler)
next_week_stock = predict_future_price(model_stock, X_stock[-168:], stock_scaler)

next_hour_option = predict_future_price(model_option, X_option, option_scaler)
next_day_option = predict_future_price(model_option, X_option[-24:], option_scaler)
next_week_option = predict_future_price(model_option, X_option[-168:], option_scaler)

# ✅ Display Predictions
print(f"📈 Predicted AAPL Stock Price:")
print(f"  - Next Hour: ${next_hour_stock:.2f}")
print(f"  - Next Day:  ${next_day_stock:.2f}")
print(f"  - Next Week: ${next_week_stock:.2f}")

print(f"📉 Predicted AAPL Option Price:")
print(f"  - Next Hour: ${next_hour_option:.2f}")
print(f"  - Next Day:  ${next_day_option:.2f}")
print(f"  - Next Week: ${next_week_option:.2f}")
