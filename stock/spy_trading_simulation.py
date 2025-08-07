import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta, time
import pytz
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import time as time_mod
from sklearn.model_selection import train_test_split
from scipy import stats
import warnings
import os
import json
warnings.filterwarnings('ignore')

def real_time_trading_simulation(trained_models, interval=60, initial_capital=10000.0):
    """
    Enhanced real-time trading simulation that runs until market close
    and produces comprehensive trading results
    
    Args:
        trained_models: Dictionary of trained models and their scalers
        interval: Time interval in seconds between predictions (default: 60 seconds)
        initial_capital: Starting capital for the simulation
        
    Returns:
        Dictionary with complete trading results
    """
    # Initialize trading log
    trading_log = {
        'timestamp': [],
        'price': [],
        'prediction': [],
        'signal': [],
        'position': [],
        'shares': [],
        'cash': [],
        'portfolio_value': [],
        'return_pct': []
    }
    
    # Initialize trading metrics
    metrics = {
        'start_time': None,
        'end_time': None,
        'initial_capital': initial_capital,
        'final_capital': initial_capital,
        'total_return_pct': 0.0,
        'annualized_return': 0.0,
        'trades_executed': 0,
        'winning_trades': 0,
        'losing_trades': 0,
        'win_rate': 0.0,
        'avg_win_pct': 0.0,
        'avg_loss_pct': 0.0,
        'max_drawdown_pct': 0.0,
        'sharpe_ratio': 0.0,
        'trading_signals': {
            'buy': 0,
            'sell': 0,
            'hold': 0
        }
    }
    
    # Trading state
    position = 0  # 0 = no position, 1 = long position
    shares = 0
    cash = initial_capital
    portfolio_value = initial_capital
    last_portfolio_value = initial_capital
    trade_entry_price = 0
    
    # Trade history for calculating metrics
    trade_history = []
    portfolio_values = []
    daily_returns = []
    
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
    
    print("\n==== Starting Real-Time Trading Simulation ====")
    print(f"Initial Capital: ${initial_capital:.2f}")
    print(f"Prediction Interval: {interval} seconds")
    print("Trading simulation will run until market close")
    print("=" * 50)
    
    # Get Eastern timezone for US market hours
    eastern = pytz.timezone('US/Eastern')
    
    # Record start time
    start_time = datetime.now(eastern)
    metrics['start_time'] = start_time.strftime('%Y-%m-%d %H:%M:%S')

    try:
        # Run until market close (4:00 PM Eastern) or manual stop
        while True:

            # In the loop:
             
            # Get current time as timezone-aware
            current_time = datetime.now(eastern)  # Get current time with Eastern timezone

            # Define market open and close times (ensure they are timezone-aware)
            market_open_time = datetime.combine(current_time.date(), time(9, 30), tzinfo=eastern)
            market_close_time = datetime.combine(current_time.date(), time(16, 0), tzinfo=eastern)

            # Ensure all times are properly timezone-aware
            market_open_time = eastern.normalize(market_open_time)
            market_close_time = eastern.normalize(market_close_time)

            print(f"Market open time: {market_open_time}")
            print(f"Market close time: {market_close_time}")
            print(f"Current time: {current_time}")

            # Check if before market open
            if current_time < market_open_time:
                print(f"\nMarket has not opened yet (opens at {market_open_time.strftime('%H:%M:%S')}). Waiting...")
                input("Press Enter to continue checking...")
                # Continue to next loop iteration

            # Check if market is closed
            if current_time >= market_close_time:
                print(f"\nMarket closed at {market_close_time.strftime('%H:%M:%S')}. Ending trading simulation.")
                # Exit the loop

  
            '''
            current_time = datetime.now(eastern)  # Get current time with Eastern timezone

            # Define market open and close times correctly in Eastern timezone
            market_open_time = eastern.localize(datetime.combine(current_time.date(), time(9, 30)))
            market_close_time = eastern.localize(datetime.combine(current_time.date(), time(16, 0)))

            print(f"Market open time: {market_open_time}")
            print(f"Market close time: {market_close_time}")
            print(f"Current time: {current_time}")

            input("Check current time")  # Pause for user check

            # Check if before market open
            if current_time < market_open_time:
                print(f"\nMarket has not opened yet (opens at {market_open_time.strftime('%H:%M:%S')}). Waiting...")
                input("Press Enter to continue checking...")
                continue  # Skip to next loop iteration

            # Check if market is closed
            if current_time >= market_close_time:
                print(f"\nMarket closed at {market_close_time.strftime('%H:%M:%S')}. Ending trading simulation.")
                break  # Exit the loop

            
             
            current_time = datetime.now(eastern)  # Get current time with Eastern timezone

            # Define market open and close times
            naive_open_time = datetime.combine(current_time.date(), time(9, 30))
            naive_close_time = datetime.combine(current_time.date(), time(16, 0))

            # Convert times to Eastern Time properly
            market_open_time = eastern.localize(naive_open_time) if naive_open_time.tzinfo is None else naive_open_time.astimezone(eastern)
            market_close_time = eastern.localize(naive_close_time) if naive_close_time.tzinfo is None else naive_close_time.astimezone(eastern)

            print(f"Market open time: {market_open_time}")
            print(f"Market close time: {market_close_time}")
            print(f"Current time: {current_time}")

            input("Check current time")  # Pause for user check

            # Check if before market open
            if current_time < market_open_time:
                print(f"\nMarket has not opened yet (opens at {market_open_time.strftime('%H:%M:%S')}). Waiting...")
                input("Press Enter to continue checking...")
                continue  # Skip to next loop iteration

            # Check if market is closed
            if current_time >= market_close_time:
                print(f"\nMarket closed at {market_close_time.strftime('%H:%M:%S')}. Ending trading simulation.")
                break  # Exit the loop

            
            
            current_time = datetime.now(eastern)  # Get current time with Eastern timezone

            # Create a naive datetime for 4:00 PM
            naive_close_time = datetime.combine(current_time.date(), time(16, 0))

            # Convert it to Eastern Time properly
            market_close_time = eastern.localize(naive_close_time) if naive_close_time.tzinfo is None else naive_close_time.astimezone(eastern)

            print(f"market close time is \n{market_close_time}, \n current time is\n {current_time}")
            input("check current time")
            # Check if the market is closed
            if current_time >= market_close_time:
                print(f"\nMarket closed at {market_close_time.strftime('%H:%M:%S')}. Ending trading simulation.")
        
                break  # This should now work correctly

            
            current_time = datetime.now(eastern)
                        
            # Check if market is closed (after 4:00 PM Eastern Time)
            naive_close_time = datetime.combine(current_time.date(), time(16, 0))
            # Use localize instead of replace to properly handle DST
            market_close_time = eastern.localize(naive_close_time)
            print(f"market close time is \n{market_close_time}, current time is\n {current_time}")
            input("stop to check the market time")

            if current_time >= market_close_time:
                print(f"\nMarket closed at {market_close_time.strftime('%H:%M:%S')}. Ending trading simulation.")
                input("the break branch")
                break

            current_time = datetime.now(eastern)
            
            # Check if market is closed (after 4:00 PM Eastern Time)
            market_close_time = datetime.combine(current_time.date(), time(16, 0)).replace(tzinfo=eastern)
            print(f"market close time is \n{market_close_time}, cuurrent time is\n {current_time}")
            if current_time >= market_close_time:
                print(f"\nMarket closed at {market_close_time.strftime('%H:%M:%S')}. Ending trading simulation.")
                break
            ''' 
            # Check if it's a weekend
            if current_time.weekday() >= 5:  # Saturday or Sunday
                print("Market is closed (weekend). Simulation will use most recent available data.")
            
            # Check if market isn't open yet today
            market_open_time = datetime.combine(current_time.date(), time(9, 30)) 
            if current_time < market_open_time:
                print(f"Market not open yet. Will open at {market_open_time.strftime('%H:%M:%S')}. Using pre-market data.")
            
            print(f"\n[{current_time.strftime('%Y-%m-%d %H:%M:%S')}] Running prediction cycle...")
            
            try:
                # Fetch latest data
                df = fetch_spy_data(period="5d", interval="30m")
                if df.empty:
                    print("Warning: No 1-minute data retrieved. Trying 5-minute interval...")
                    df = fetch_spy_data(period="5d", interval="5m")
                
                if df.empty:
                    print("Error: Could not fetch recent data. Waiting for next interval.")
                    time_mod.sleep(interval)
                    continue
                
                # Process data for standard models
                data = preprocess_data(df)
                if data.empty:
                    print("Error: Could not preprocess data. Waiting for next interval.")
                    time_mod.sleep(interval)
                    continue
                
                # Get latest price for trading
                latest_price = df['Close'].iloc[-1]
                
                # Display market information
                price_change = df['Close'].iloc[-1] - df['Close'].iloc[-2]
                pct_change = (price_change / df['Close'].iloc[-2]) * 100
                print(f"Current SPY Price: ${latest_price:.2f} ({pct_change:+.2f}%)")
                
                # Create predictions from all models
                predictions = {}
                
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
                        predictions['random_forest'] = rf_pred
                        print(f"Random Forest: ${rf_pred:.2f} ({rf_pct:+.2f}%)")
                    
                    # Gradient Boosting prediction
                    if gb_model is not None and gb_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = gb_scaler.transform(latest_features)
                        gb_pred = gb_model.predict(latest_scaled)[0]
                        gb_change = gb_pred - latest_price
                        gb_pct = (gb_change / latest_price) * 100
                        predictions['gradient_boosting'] = gb_pred
                        print(f"Gradient Boosting: ${gb_pred:.2f} ({gb_pct:+.2f}%)")
                    
                    # Ensemble prediction
                    if ensemble_model is not None and ensemble_scaler is not None:
                        latest_features = X_latest[0]
                        latest_scaled = ensemble_scaler.transform(latest_features)
                        ensemble_pred = ensemble_model.predict(latest_scaled)[0]
                        ensemble_change = ensemble_pred - latest_price
                        ensemble_pct = (ensemble_change / latest_price) * 100
                        predictions['ensemble'] = ensemble_pred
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
                        
                        predictions['high_accuracy'] = high_acc_pred
                        print(f"High Accuracy Model: ${high_acc_pred:.2f} ({high_acc_pct:+.2f}%)")
                
                # Consensus prediction (weighted average of all valid predictions)
                if predictions:
                    # Define model weights (can be adjusted based on historical performance)
                    weights = {
                        'random_forest': 0.2, 
                        'gradient_boosting': 0.3,
                        'ensemble': 0.3, 
                        'high_accuracy': 0.2
                    }
                    
                    weighted_sum = 0
                    total_weight = 0
                    
                    for model_name, pred in predictions.items():
                        if model_name in weights:
                            weighted_sum += pred * weights[model_name]
                            total_weight += weights[model_name]
                    
                    if total_weight > 0:
                        consensus_pred = weighted_sum / total_weight
                    else:
                        consensus_pred = sum(predictions.values()) / len(predictions)
                    
                    consensus_change = consensus_pred - latest_price
                    consensus_pct = (consensus_change / latest_price) * 100
                    
                    print(f"Consensus Prediction: ${consensus_pred:.2f} ({consensus_pct:+.2f}%)")
                    
                    # Enhanced trading logic with adjustable thresholds
                    buy_threshold = 0.15   # 0.15% predicted increase
                    sell_threshold = -0.15  # 0.15% predicted decrease
                    
                    # Generate trading signal
                    if consensus_pct > buy_threshold and position == 0:
                        signal = "BUY"
                        metrics['trading_signals']['buy'] += 1
                    elif consensus_pct < sell_threshold and position == 1:
                        signal = "SELL"
                        metrics['trading_signals']['sell'] += 1
                    else:
                        signal = "HOLD"
                        metrics['trading_signals']['hold'] += 1
                    
                    print(f"Trading Signal: {signal}")
                    
                    # Execute trading logic
                    if signal == "BUY" and position == 0:
                        # Buy all in
                        shares = cash / latest_price
                        trade_entry_price = latest_price
                        cash = 0
                        position = 1
                        metrics['trades_executed'] += 1
                        
                        print(f"BUY EXECUTED: {shares:.4f} shares at ${latest_price:.2f}")
                        
                    elif signal == "SELL" and position == 1:
                        # Calculate trade profit/loss
                        trade_exit_price = latest_price
                        trade_return_pct = ((trade_exit_price - trade_entry_price) / trade_entry_price) * 100
                        
                        # Sell all holdings
                        cash = shares * latest_price
                        
                        # Record trade result
                        trade_result = {
                            'entry_time': trading_log['timestamp'][-1] if trading_log['timestamp'] else start_time.strftime('%Y-%m-%d %H:%M:%S'),
                            'exit_time': current_time.strftime('%Y-%m-%d %H:%M:%S'),
                            'entry_price': trade_entry_price,
                            'exit_price': trade_exit_price,
                            'shares': shares,
                            'profit_loss': cash - (shares * trade_entry_price),
                            'return_pct': trade_return_pct
                        }
                        
                        trade_history.append(trade_result)
                        
                        # Update metrics
                        if trade_return_pct > 0:
                            metrics['winning_trades'] += 1
                        else:
                            metrics['losing_trades'] += 1
                        
                        # Reset position
                        shares = 0
                        position = 0
                        metrics['trades_executed'] += 1
                        
                        print(f"SELL EXECUTED: {trade_result['shares']:.4f} shares at ${latest_price:.2f}")
                        print(f"Trade P&L: ${trade_result['profit_loss']:.2f} ({trade_return_pct:+.2f}%)")
                    
                    # Calculate current portfolio value
                    portfolio_value = cash + (shares * latest_price)
                    
                    # Calculate return since last update
                    if portfolio_value != last_portfolio_value:
                        period_return = ((portfolio_value - last_portfolio_value) / last_portfolio_value) * 100
                        daily_returns.append(period_return)
                        last_portfolio_value = portfolio_value
                    
                    # Calculate total return
                    total_return_pct = ((portfolio_value - initial_capital) / initial_capital) * 100
                    
                    print(f"Portfolio Value: ${portfolio_value:.2f} (Return: {total_return_pct:+.2f}%)")
                    print(f"Position: {'LONG' if position == 1 else 'CASH'}, Shares: {shares:.4f}, Cash: ${cash:.2f}")
                    
                    # Store data in trading log
                    trading_log['timestamp'].append(current_time.strftime('%Y-%m-%d %H:%M:%S'))
                    trading_log['price'].append(latest_price)
                    trading_log['prediction'].append(consensus_pred)
                    trading_log['signal'].append(signal)
                    trading_log['position'].append(position)
                    trading_log['shares'].append(shares)
                    trading_log['cash'].append(cash)
                    trading_log['portfolio_value'].append(portfolio_value)
                    trading_log['return_pct'].append(total_return_pct)
                    
                    # Store portfolio value for metrics calculation
                    portfolio_values.append(portfolio_value)
                
                else:
                    print("Error: No valid predictions available.")
            
            except Exception as e:
                print(f"Error in prediction cycle: {e}")
            
            # Wait for next interval
            print(f"Waiting {interval} seconds for next update...")
            time_mod.sleep(interval)
    
    except KeyboardInterrupt:
        print("\nTrading simulation stopped by user.")
    except Exception as e:
        print(f"Error in trading simulation: {e}")
    finally:
        # Calculate final metrics
        current_time = datetime.now(eastern)
        metrics['end_time'] = current_time.strftime('%Y-%m-%d %H:%M:%S')
        
        # Force liquidation of any remaining position at the end
        if position == 1 and shares > 0:
            # Try to get the latest price
            try:
                latest_df = fetch_spy_data(period="1d", interval="1m")
                if not latest_df.empty:
                    latest_price = latest_df['Close'].iloc[-1]
                    
                    # Calculate trade profit/loss
                    trade_exit_price = latest_price
                    trade_return_pct = ((trade_exit_price - trade_entry_price) / trade_entry_price) * 100
                    
                    # Sell all holdings
                    cash = shares * latest_price
                    
                    # Record final trade
                    trade_result = {
                        'entry_time': trading_log['timestamp'][-1] if trading_log['timestamp'] else start_time.strftime('%Y-%m-%d %H:%M:%S'),
                        'exit_time': current_time.strftime('%Y-%m-%d %H:%M:%S'),
                        'entry_price': trade_entry_price,
                        'exit_price': trade_exit_price,
                        'shares': shares,
                        'profit_loss': cash - (shares * trade_entry_price),
                        'return_pct': trade_return_pct
                    }
                    
                    trade_history.append(trade_result)
                    
                    # Update metrics
                    if trade_return_pct > 0:
                        metrics['winning_trades'] += 1
                    else:
                        metrics['losing_trades'] += 1
                    
                    print(f"\nFINAL POSITION LIQUIDATED: {shares:.4f} shares at ${latest_price:.2f}")
                    print(f"Trade P&L: ${trade_result['profit_loss']:.2f} ({trade_return_pct:+.2f}%)")
                    
                    # Update portfolio value
                    portfolio_value = cash
                else:
                    print("\nWarning: Could not fetch latest price for final position liquidation.")
                    # Use last known price
                    if trading_log['price']:
                        latest_price = trading_log['price'][-1]
                        cash = shares * latest_price
                        portfolio_value = cash
            except Exception as e:
                print(f"Error during final liquidation: {e}")
        
        # Final portfolio value
        metrics['final_capital'] = portfolio_value
        metrics['total_return_pct'] = ((portfolio_value - initial_capital) / initial_capital) * 100
        
        # Calculate trading metrics
        if trade_history:
            # Win rate
            metrics['win_rate'] = (metrics['winning_trades'] / metrics['trades_executed']) * 100 if metrics['trades_executed'] > 0 else 0
            
            # Average win/loss
            if metrics['winning_trades'] > 0:
                winning_trades = [t for t in trade_history if t['return_pct'] > 0]
                metrics['avg_win_pct'] = sum(t['return_pct'] for t in winning_trades) / len(winning_trades)
            
            if metrics['losing_trades'] > 0:
                losing_trades = [t for t in trade_history if t['return_pct'] <= 0]
                metrics['avg_loss_pct'] = sum(t['return_pct'] for t in losing_trades) / len(losing_trades)
        
        # Calculate max drawdown
        if portfolio_values:
            peak = portfolio_values[0]
            max_drawdown = 0
            
            for value in portfolio_values:
                if value > peak:
                    peak = value
                drawdown = (peak - value) / peak * 100
                max_drawdown = max(max_drawdown, drawdown)
            
            metrics['max_drawdown_pct'] = max_drawdown
        
        # Calculate Sharpe ratio if we have daily returns
        if daily_returns:
            risk_free_rate = 0.02 / 252  # Assuming 2% annual risk-free rate
            mean_daily_return = np.mean(daily_returns)
            std_daily_return = np.std(daily_returns)
            
            if std_daily_return > 0:
                sharpe = (mean_daily_return - risk_free_rate) / std_daily_return
                # Annualize Sharpe
                metrics['sharpe_ratio'] = sharpe * np.sqrt(252)
        
        # Calculate annualized return
        if metrics['start_time'] and metrics['end_time']:
            start_dt = datetime.strptime(metrics['start_time'], '%Y-%m-%d %H:%M:%S')
            end_dt = datetime.strptime(metrics['end_time'], '%Y-%m-%d %H:%M:%S')
            trading_days = (end_dt - start_dt).total_seconds() / (60 * 60 * 24)
            
            if trading_days > 0:
                metrics['annualized_return'] = (((portfolio_value / initial_capital) ** (365 / trading_days)) - 1) * 100
        
        # Convert trading log to DataFrame for easier analysis
        trading_df = pd.DataFrame(trading_log)
        
        # Print final results
        print("\n" + "="*50)
        print("TRADING SIMULATION COMPLETE")
        print("="*50)
        print(f"Start Time: {metrics['start_time']}")
        print(f"End Time: {metrics['end_time']}")
        print(f"Initial Capital: ${metrics['initial_capital']:.2f}")
        print(f"Final Capital: ${metrics['final_capital']:.2f}")
        print(f"Total Return: {metrics['total_return_pct']:+.2f}%")
        print(f"Annualized Return: {metrics['annualized_return']:+.2f}%")
        print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
        print(f"Max Drawdown: {metrics['max_drawdown_pct']:.2f}%")
        print(f"Total Trades Executed: {metrics['trades_executed']}")
        print(f"Winning Trades: {metrics['winning_trades']} ({metrics['win_rate']:.2f}%)")
        print(f"Losing Trades: {metrics['losing_trades']}")
        print(f"Average Win: {metrics['avg_win_pct']:+.2f}%")
        print(f"Average Loss: {metrics['avg_loss_pct']:+.2f}%")
        print("="*50)
        
        # Display trading signals summary
        print("Trading Signals:")
        for signal, count in metrics['trading_signals'].items():
            print(f"  {signal.upper()}: {count}")
        
        # Save results to files
        try:
            # Create results directory if it doesn't exist
            results_dir = "trading_results"
            os.makedirs(results_dir, exist_ok=True)
            
            # Generate timestamp for filenames
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save trading log to CSV
            if not trading_df.empty:
                trading_df.to_csv(f"{results_dir}/trading_log_{timestamp}.csv", index=False)
                print(f"\nTrading log saved to trading_log_{timestamp}.csv")
            
            # Save trade history to CSV
            if trade_history:
                trade_df = pd.DataFrame(trade_history)
                trade_df.to_csv(f"{results_dir}/trade_history_{timestamp}.csv", index=False)
                print(f"Trade history saved to trade_history_{timestamp}.csv")
            
            # Save metrics to JSON
            with open(f"{results_dir}/metrics_{timestamp}.json", 'w') as f:
                json.dump(metrics, f, indent=4)
                print(f"Metrics saved to metrics_{timestamp}.json")
            
        except Exception as e:
            print(f"Error saving results: {e}")
        
        return {
            'metrics': metrics,
            'trading_log': trading_df,
            'trade_history': trade_history
        }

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
    
    return X, y

def calculate_rsi(prices, window=14):
    """Calculate Relative Strength Index"""
    deltas = np.diff(prices)
    seed = deltas[:window+1]
    up = seed[seed>=0].sum()/window
    down = -seed[seed<0].sum()/window
    rs = up/down if down != 0 else 0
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
        rs = up/down if down != 0 else 0
        rsi[i] = 100. - 100./(1.+rs)
        
    return pd.Series(data=rsi, index=prices.index)

def generate_trading_report(results, plot=True):
    """
    Generate a comprehensive trading report based on simulation results
    
    Args:
        results: Dictionary containing trading metrics and history
        plot: Whether to generate performance plots (requires matplotlib)
        
    Returns:
        Report as a formatted string
    """
    metrics = results['metrics']
    trading_log = results['trading_log']
    trade_history = results['trade_history']
    
    report = []
    report.append("\n" + "="*70)
    report.append("                    SPY TRADING SIMULATION REPORT")
    report.append("="*70)
    
    # Summary section
    report.append("\nSUMMARY:")
    report.append(f"Simulation Period: {metrics['start_time']} to {metrics['end_time']}")
    report.append(f"Initial Capital: ${metrics['initial_capital']:.2f}")
    report.append(f"Final Capital: ${metrics['final_capital']:.2f}")
    report.append(f"Total Return: {metrics['total_return_pct']:+.2f}%")
    report.append(f"Annualized Return: {metrics['annualized_return']:+.2f}%")
    
    # Performance metrics
    report.append("\nPERFORMANCE METRICS:")
    report.append(f"Sharpe Ratio: {metrics['sharpe_ratio']:.4f}")
    report.append(f"Maximum Drawdown: {metrics['max_drawdown_pct']:.2f}%")
    
    # Trading activity
    report.append("\nTRADING ACTIVITY:")
    report.append(f"Total Trades: {metrics['trades_executed']}")
    report.append(f"Winning Trades: {metrics['winning_trades']} ({metrics['win_rate']:.2f}%)")
    report.append(f"Losing Trades: {metrics['losing_trades']}")
    
    if metrics['winning_trades'] > 0:
        report.append(f"Average Winning Trade: {metrics['avg_win_pct']:+.2f}%")
    if metrics['losing_trades'] > 0:
        report.append(f"Average Losing Trade: {metrics['avg_loss_pct']:+.2f}%")
    
    # Calculate profit factor if possible
    if metrics['losing_trades'] > 0 and metrics['avg_loss_pct'] != 0:
        profit_factor = abs((metrics['winning_trades'] * metrics['avg_win_pct']) / 
                           (metrics['losing_trades'] * metrics['avg_loss_pct']))
        report.append(f"Profit Factor: {profit_factor:.2f}")
    
    # Signal distribution
    report.append("\nSIGNAL DISTRIBUTION:")
    total_signals = sum(metrics['trading_signals'].values())
    for signal, count in metrics['trading_signals'].items():
        percentage = (count / total_signals * 100) if total_signals > 0 else 0
        report.append(f"  {signal.upper()}: {count} ({percentage:.1f}%)")
    
    # Trade list
    if trade_history:
        report.append("\nTRADE HISTORY:")
        report.append(f"{'Entry Time':<20} {'Exit Time':<20} {'Entry':<8} {'Exit':<8} {'P/L':>10} {'Return':>10}")
        report.append("-" * 70)
        
        for trade in trade_history:
            entry_time = trade['entry_time'].split()[1] if ' ' in trade['entry_time'] else trade['entry_time']
            exit_time = trade['exit_time'].split()[1] if ' ' in trade['exit_time'] else trade['exit_time']
            
            report.append(f"{entry_time:<20} {exit_time:<20} ${trade['entry_price']:<7.2f} "
                         f"${trade['exit_price']:<7.2f} ${trade['profit_loss']:>9.2f} "
                         f"{trade['return_pct']:>9.2f}%")
    
    # Generate plots if requested
    if plot and not trading_log.empty:
        try:
            # Ensure we're working with proper types
            trading_log['timestamp'] = pd.to_datetime(trading_log['timestamp'])
            
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            # Plot 1: SPY price and trading signals
            ax1.plot(trading_log['timestamp'], trading_log['price'], label='SPY Price')
            
            # Mark buy and sell points
            buy_points = trading_log[trading_log['signal'] == 'BUY']
            sell_points = trading_log[trading_log['signal'] == 'SELL']
            
            ax1.scatter(buy_points['timestamp'], buy_points['price'], 
                      color='green', marker='^', s=100, label='Buy Signal')
            ax1.scatter(sell_points['timestamp'], sell_points['price'], 
                      color='red', marker='v', s=100, label='Sell Signal')
            
            ax1.set_title('SPY Price and Trading Signals')
            ax1.set_ylabel('Price ($)')
            ax1.legend()
            ax1.grid(True)
            
            # Plot 2: Portfolio Value
            ax2.plot(trading_log['timestamp'], trading_log['portfolio_value'])
            ax2.set_title('Portfolio Value Over Time')
            ax2.set_xlabel('Time')
            ax2.set_ylabel('Value ($)')
            ax2.grid(True)
            
            plt.tight_layout()
            
            # Save figure
            results_dir = "trading_results"
            os.makedirs(results_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            plt.savefig(f"{results_dir}/performance_chart_{timestamp}.png")
            
            report.append(f"\nPerformance chart saved to performance_chart_{timestamp}.png")
            
        except Exception as e:
            report.append(f"\nError generating plots: {e}")
    
    report.append("="*70)
    report.append("                        END OF REPORT")
    report.append("="*70)
    
    return '\n'.join(report)

def run_trading_simulation(trained_models=None, initial_capital=10000.0, prediction_interval=60, 
                         simulate_market=True):
    """
    Main function to run the trading simulation
    
    Args:
        trained_models: Dictionary of trained models (if None, will train new models)
        initial_capital: Starting capital for simulation
        prediction_interval: Time between predictions in seconds
        simulate_market: If True, runs simulation even when market is closed
        
    Returns:
        Trading simulation results
    """
    if trained_models is None:
        print("No models provided. Training new models...")
        
        # Get 60 days of 30-minute data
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
        
        trained_models = {}
        
        # Train Random Forest model
        print("\nTraining Random Forest model...")
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Standardize features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Train model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train_scaled, y_train)
        
        trained_models['rf_model'] = rf_model
        trained_models['rf_scaler'] = scaler
        
        # Train Gradient Boosting model
        print("\nTraining Gradient Boosting model...")
        from sklearn.ensemble import GradientBoostingRegressor
        
        # New scaler for GB
        gb_scaler = StandardScaler()
        X_train_scaled = gb_scaler.fit_transform(X_train)
        
        # Train model
        gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
        gb_model.fit(X_train_scaled, y_train)
        
        trained_models['gb_model'] = gb_model
        trained_models['gb_scaler'] = gb_scaler
    
    # Run the simulation
    print("\nStarting trading simulation...")
    results = real_time_trading_simulation(trained_models, interval=prediction_interval, 
                                          initial_capital=initial_capital)
    
    # Generate report
    if results:
        report = generate_trading_report(results)
        print(report)
        
        # Save report to file
        try:
            results_dir = "trading_results"
            os.makedirs(results_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            report_file = f"{results_dir}/trading_report_{timestamp}.txt"
            with open(report_file, 'w') as f:
                f.write(report)
                
            print(f"\nTrading report saved to {report_file}")
        except Exception as e:
            print(f"Error saving report: {e}")
    
    return results



'''
if __name__ == "__main__":
    print("SPY Real-Time Trading Simulation")
    print("=" * 40)
    
    # Parse command line arguments if needed
    import argparse
    
    parser = argparse.ArgumentParser(description='Run SPY trading simulation')
    parser.add_argument('--capital', type=float, default=10000.0, 
                       help='Initial capital (default: $10,000)')
    parser.add_argument('--interval', type=int, default=60,
                       help='Prediction interval in seconds (default: 60)')
    parser.add_argument('--simulate', action='store_true',
                       help='Simulate trading even when market is closed')
    
    args = parser.parse_args()
    
    # Run the simulation
    run_trading_simulation(
        initial_capital=args.capital,
        prediction_interval=args.interval,
        simulate_market=args.simulate
    )
    
    
'''