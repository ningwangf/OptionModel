
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from datetime import datetime, timedelta

def simple_hull_ma(prices, period=20):
    """Very simple Hull MA calculation using numpy arrays only"""
    # Ensure we're working with numpy arrays
    prices = np.array(prices)
    
    # Calculate periods
    half_period = int(period / 2)
    sqrt_period = int(np.sqrt(period))
    
    # Arrays to store results
    wma_half = np.zeros_like(prices)
    wma_full = np.zeros_like(prices)
    
    # Calculate WMAs manually
    for i in range(len(prices)):
        # WMA for half period
        if i >= half_period - 1:
            weights = np.arange(1, half_period + 1)
            window = prices[i - half_period + 1:i + 1]
            wma_half[i] = np.sum(weights * window) / np.sum(weights)
            
        # WMA for full period
        if i >= period - 1:
            weights = np.arange(1, period + 1)
            window = prices[i - period + 1:i + 1]
            wma_full[i] = np.sum(weights * window) / np.sum(weights)
    
    # Calculate 2 * WMA(half period) - WMA(full period)
    raw_hma = 2 * wma_half - wma_full
    
    # Final Hull MA
    hma = np.zeros_like(prices)
    for i in range(len(prices)):
        if i >= period - 1 + sqrt_period - 1:  # Need enough data for raw_hma to be valid
            weights = np.arange(1, sqrt_period + 1)
            window = raw_hma[i - sqrt_period + 1:i + 1]
            hma[i] = np.sum(weights * window) / np.sum(weights)
    
    return hma

def get_latest_data(ticker, period="5d", interval="1m"):
    """Get the latest market data for a ticker"""
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        # Make sure we have data
        if data.empty:
            print(f"No data available for {ticker}")
            return None
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def get_hull_ma_signal(data, period=20):
    """
    Calculate Hull MA and determine the trading signal based on crossovers
    - BUY signal when price crosses above Hull MA (crossover from low to up)
    - SELL signal when price crosses below Hull MA (crossover from up to down)
    """
    if data is None or len(data) < period + 10:  # Need enough data for HMA calculation
        return "HOLD", None
    
    # Calculate Hull MA on the Close prices
    close_prices = data['Close'].values
    hma = simple_hull_ma(close_prices, period)
    
    # Get the latest price and HMA value
    latest_price = close_prices[-1]
    latest_hma = hma[-1]  # Get the last value of the HMA array
    
    # Need at least 2 data points for crossover detection
    if len(close_prices) < 2 or np.isnan(latest_hma) or np.isnan(hma[-2]):
        return "HOLD", latest_hma
    
    # Convert to float to ensure it's a scalar
    latest_hma = float(latest_hma)
    
    # Check for crossover by examining current and previous price relationships to HMA
    prev_price = close_prices[-2]
    prev_hma = hma[-2]
    
    # Bullish crossover: Previous price below HMA, current price above HMA
    if prev_price < prev_hma and latest_price > latest_hma:
        return "BUY", latest_hma
    # Bearish crossover: Previous price above HMA, current price below HMA
    elif prev_price > prev_hma and latest_price < latest_hma:
        return "SELL", latest_hma
    # No crossover, maintain previous signal
    else:
        if latest_price > latest_hma:
            return "BULLISH", latest_hma  # Price above MA but no crossover
        elif latest_price < latest_hma:
            return "BEARISH", latest_hma  # Price below MA but no crossover
        else:
            return "HOLD", latest_hma


def predict_option_price_trend(option_data, period=5):
    """
    Predict if an option's price is likely to go up or down
    based on recent price movement and simple momentum
    
    Returns 'UP', 'DOWN', or 'NEUTRAL'
    """
    if option_data is None or len(option_data) < 2:
        return "NEUTRAL"
    
    # Calculate simple momentum based on recent price changes
    try:
        # Extract recent price history
        last_price = option_data[-1]
        price_changes = np.diff(option_data)
        
        # Calculate momentum indicators
        avg_change = np.mean(price_changes)
        recent_change = price_changes[-1] if len(price_changes) > 0 else 0
        
        # Use a simple heuristic to determine trend
        if avg_change > 0 and recent_change > 0:
            return "UP"
        elif avg_change < 0 and recent_change < 0:
            return "DOWN"
        else:
            # Check if recent changes are more influential
            if abs(recent_change) > 1.5 * abs(avg_change):
                return "UP" if recent_change > 0 else "DOWN"
            else:
                return "NEUTRAL"
    except Exception as e:
        print(f"Error in option price prediction: {e}")
        return "NEUTRAL"


def get_nearest_options(ticker, num_strikes=5):
    """Get option contracts with strikes near the current stock price, with expiration closest to the next day"""
    try:
        # Get stock ticker
        stock = yf.Ticker(ticker)
        
        # Get current stock price
        current_price = float(stock.history(period="1d")['Close'].iloc[-1])
        
        # Get available expiration dates
        expirations = stock.options
        
        if not expirations:
            print(f"No options available for {ticker}")
            return None, None, current_price, None
        
        # Find the expiration date closest to tomorrow
        from datetime import datetime, timedelta
        tomorrow = (datetime.now() + timedelta(days=1)).date()
        
        # Convert all expirations to datetime objects for comparison
        expiry_dates = [datetime.strptime(exp, '%Y-%m-%d').date() for exp in expirations]
        
        # Find the closest expiration to tomorrow
        closest_expiry_idx = min(range(len(expiry_dates)), 
                               key=lambda i: abs((expiry_dates[i] - tomorrow).days))
        
        next_day_expiry = expirations[closest_expiry_idx]
        print(f"Selected expiration date: {next_day_expiry} (closest to next day)")
        
        # Get option chain for this expiration
        options = stock.option_chain(next_day_expiry)
        
        # Get all available strikes
        all_strikes = sorted(list(set(options.calls['strike'].values)))
        
        # Find the closest strike to current price
        closest_idx = min(range(len(all_strikes)), 
                           key=lambda i: abs(all_strikes[i] - current_price))
        
        # Get strikes around the current price
        start_idx = max(0, closest_idx - num_strikes // 2)
        end_idx = min(len(all_strikes) - 1, closest_idx + num_strikes // 2)
        
        nearby_strikes = all_strikes[start_idx:end_idx + 1]
        
        # Filter options to only include nearby strikes
        nearby_calls = options.calls[options.calls['strike'].isin(nearby_strikes)]
        nearby_puts = options.puts[options.puts['strike'].isin(nearby_strikes)]
        
        return nearby_calls, nearby_puts, current_price, next_day_expiry
    
    except Exception as e:
        print(f"Error getting options for {ticker}: {e}")
        return None, None, 0, None

def select_best_option(options, option_type, current_price, market_signal, option_history=None):
    """
    Select the best option contract based on:
    1. Price prediction trend aligning with market signal
    2. Liquidity, Greeks, and other factors
    
    Parameters:
    options: DataFrame with option data
    option_type: 'call' or 'put'
    current_price: Current stock price
    market_signal: 'BUY', 'SELL', 'BULLISH', 'BEARISH' or 'HOLD'
    option_history: Historical option price data (dict with contractSymbol keys)
    
    Returns:
    Selected option or None if no suitable option is found
    """
    if options is None or options.empty:
        return None
    
    # Create a copy to avoid SettingWithCopyWarning
    options = options.copy()
    
    # Filter options that are out of the money but not too far out
    if option_type == 'call':
        filtered = options[options['strike'] >= current_price * 0.95]
        # If no suitable options, get the ATM or closest ITM
        if filtered.empty:
            filtered = options.iloc[options['strike'].argmax():options['strike'].argmax()+1]
    else:  # put
        filtered = options[options['strike'] <= current_price * 1.05]
        # If no suitable options, get the ATM or closest ITM
        if filtered.empty:
            filtered = options.iloc[options['strike'].argmin():options['strike'].argmin()+1]
    
    if filtered.empty:
        return None
    
    # Create a copy to avoid SettingWithCopyWarning
    filtered = filtered.copy()
    
    # Add predicted price trend for each option
    filtered['price_trend'] = 'NEUTRAL'
    if option_history is not None:
        for idx, option in filtered.iterrows():
            if option['contractSymbol'] in option_history:
                price_history = option_history[option['contractSymbol']]
                filtered.at[idx, 'price_trend'] = predict_option_price_trend(price_history)
    
    # Filter options based on market signal and predicted trend
    if market_signal == "BUY" or market_signal == "BULLISH":
        if option_type == 'call':
            # For bullish signals, prefer calls with upward trend
            trend_filtered = filtered[filtered['price_trend'] == 'UP']
            if not trend_filtered.empty:
                filtered = trend_filtered
                print(f"Found {len(trend_filtered)} call options with upward price trend")
            else:
                print("No call options with upward price trend found")
    elif market_signal == "SELL" or market_signal == "BEARISH":
        if option_type == 'put':
            # For bearish signals, prefer puts with upward trend
            trend_filtered = filtered[filtered['price_trend'] == 'UP']
            if not trend_filtered.empty:
                filtered = trend_filtered
                print(f"Found {len(trend_filtered)} put options with upward price trend")
            else:
                print("No put options with upward price trend found")
    
    # Score each option based on various factors
    filtered['score'] = 0.0
    
    # Normalize volume
    max_volume = filtered['volume'].max()
    if max_volume > 0:
        filtered['vol_score'] = filtered['volume'] / max_volume
    else:
        filtered['vol_score'] = 0
    
    # Normalize open interest
    max_oi = filtered['openInterest'].max()
    if max_oi > 0:
        filtered['oi_score'] = filtered['openInterest'] / max_oi
    else:
        filtered['oi_score'] = 0
    
    # Consider implied volatility (lower is better for purchasing)
    max_iv = filtered['impliedVolatility'].max()
    if max_iv > 0:
        filtered['iv_score'] = 1 - (filtered['impliedVolatility'] / max_iv)
    else:
        filtered['iv_score'] = 0
    
    # Add price trend score
    filtered['trend_score'] = 0.0
    for idx, option in filtered.iterrows():
        if option['price_trend'] == 'UP':
            filtered.at[idx, 'trend_score'] = 1.0
        elif option['price_trend'] == 'NEUTRAL':
            filtered.at[idx, 'trend_score'] = 0.5
    
    # Calculate delta-based score only if delta column exists
    if 'delta' in filtered.columns:
        # Calculate the delta score - we want options with delta close to 0.5
        # Delta is usually between 0 and 1 for calls, -1 and 0 for puts
        if option_type == 'call':
            filtered['delta_score'] = 1 - abs(filtered['delta'] - 0.5) * 2
        else:
            filtered['delta_score'] = 1 - abs(filtered['delta'] + 0.5) * 2
            
        # Calculate final score with delta
        filtered['score'] = (
            filtered['vol_score'] * 0.2 + 
            filtered['oi_score'] * 0.15 + 
            filtered['iv_score'] * 0.15 + 
            filtered['delta_score'] * 0.25 +
            filtered['trend_score'] * 0.25
        )
    else:
        # Calculate final score without delta
        filtered['score'] = (
            filtered['vol_score'] * 0.25 + 
            filtered['oi_score'] * 0.2 + 
            filtered['iv_score'] * 0.2 +
            filtered['trend_score'] * 0.35
        )
    
    # Select the option with the highest score
    if not filtered.empty:
        best_option = filtered.loc[filtered['score'].idxmax()]
        return best_option
    
    return None


def get_option_price(option):
    """Get the current price of an option"""
    if pd.isna(option['lastPrice']) or option['lastPrice'] == 0:
        # Use bid-ask midpoint if last price is not available
        if not pd.isna(option['bid']) and not pd.isna(option['ask']):
            return float((option['bid'] + option['ask']) / 2)
        else:
            return None
    return float(option['lastPrice'])


def run_real_time_simulation(ticker, hull_period=20, interval_minutes=5, max_holding_periods=20, max_iterations=100, initial_balance=10000.0):
    """
    Run a real-time simulation of the improved Hull MA options trading strategy
    
    Parameters:
    ticker: Stock ticker symbol
    hull_period: Period for Hull MA calculation
    interval_minutes: Time interval between checks in minutes
    max_holding_periods: Maximum number of periods to hold an option
    max_iterations: Maximum number of iterations to run
    initial_balance: Initial account balance
    
    Returns:
    DataFrame with trading results
    """
    # Create output directory if it doesn't exist
    output_dir = "options_trading_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename for results
    start_time = datetime.now()
    filename = f"{output_dir}/{ticker}_hullma_options_{start_time.strftime('%Y%m%d_%H%M%S')}.csv"
    
    # Initialize results DataFrame
    columns = [
        'timestamp', 'stock_price', 'hma', 'signal', 'action', 'position', 
        'option_type', 'option_strike', 'option_expiry', 'entry_price', 'current_price', 
        'highest_price', 'lowest_price', 'profit', 'balance', 'periods_held'
    ]
    results = pd.DataFrame(columns=columns)
    
    # Initialize trading variables
    position = 0  # 0: none, 1: long call, -1: long put
    entry_price = 0.0
    highest_price = 0.0
    lowest_price = float('inf')
    balance = initial_balance
    entry_time = None
    periods_held = 0
    option_info = None
    trade_count = 0
    
    # To track option price history
    option_price_history = {}
    
    # Flag to skip a cycle after closing a position to ensure CLOSE is recorded
    skip_open_position_check = False
    
    print(f"Starting real-time simulation for {ticker}")
    print(f"Checking every {interval_minutes} minutes, max {max_iterations} iterations")
    print(f"Initial balance: ${balance:.2f}")
    
    for iteration in range(1, max_iterations + 1):
        timestamp = datetime.now()
        print(f"\nIteration {iteration} - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get the latest stock data
        data = get_latest_data(ticker, period="5d", interval=f"{max(1, interval_minutes)}m")
        
        if data is None:
            print("No data available, skipping iteration")
            time.sleep(60)  # Wait a minute and try again
            continue
        
        current_stock_price = float(data['Close'].iloc[-1])
        print(f"Current stock price: ${current_stock_price:.2f}")
        
        # Initialize values for this iteration
        hma_value = None
        signal = "HOLD"
        action = "HOLD"
        option_type = None
        option_strike = None
        option_expiry = None
        current_option_price = None
        profit = 0.0
        
        # Debug info about current state
        print(f"Current position state: {position}")
        if position != 0 and option_info is not None:
            print(f"Holding {option_info['type']} option at strike ${option_info['strike']:.2f}")
            
        # Calculate Hull MA signal
        signal, hma_value = get_hull_ma_signal(data, hull_period)
        
        # Make sure hma_value is a scalar before formatting
        if hma_value is not None:
            if isinstance(hma_value, (pd.Series, np.ndarray)):
                hma_value = float(hma_value)  # Convert to float if it's a Series or array
            print(f"Hull MA: ${hma_value:.2f}, Signal: {signal}")
        else:
            print(f"Hull MA: N/A, Signal: {signal}")
        
        # Get updated option chains
        calls, puts, stock_price, expiry = get_nearest_options(ticker)
        
        # Update option price history
        if calls is not None and not calls.empty:
            for _, option in calls.iterrows():
                symbol = option['contractSymbol']
                price = get_option_price(option)
                if price is not None:
                    if symbol not in option_price_history:
                        option_price_history[symbol] = []
                    option_price_history[symbol].append(price)
                    # Keep only the last 10 prices to limit memory usage
                    if len(option_price_history[symbol]) > 10:
                        option_price_history[symbol] = option_price_history[symbol][-10:]
        
        if puts is not None and not puts.empty:
            for _, option in puts.iterrows():
                symbol = option['contractSymbol']
                price = get_option_price(option)
                if price is not None:
                    if symbol not in option_price_history:
                        option_price_history[symbol] = []
                    option_price_history[symbol].append(price)
                    # Keep only the last 10 prices to limit memory usage
                    if len(option_price_history[symbol]) > 10:
                        option_price_history[symbol] = option_price_history[symbol][-10:]
        
        # If we have a position, check if we should close it
        closed_position_this_iteration = False
        if position != 0:
            periods_held += 1
            print(f"Currently holding a {option_info['type']} option, periods held: {periods_held}/{max_holding_periods}")
            
            if position == 1:  # Long call
                # Find our option in the updated options chain
                if calls is not None and not calls.empty:
                    option_row = calls[calls['strike'] == option_info['strike']]
                    if not option_row.empty:
                        current_option_price = get_option_price(option_row.iloc[0])
                        print(f"Current call option price: ${current_option_price:.2f}, Entry price: ${entry_price:.2f}")
                        if current_option_price > highest_price:
                            highest_price = current_option_price
                            print(f"New highest price: ${highest_price:.2f}")
                        
                        # Check exit conditions for call
                        price_drop = (entry_price - current_option_price) / entry_price
                        high_drop = (highest_price - current_option_price) / highest_price
                        
                        # Close on signals: big price drop, drop from high, max hold time, or bearish crossover
                        exit_condition = (price_drop >= 0.1 or 
                                          high_drop >= 0.2 or 
                                          periods_held >= max_holding_periods or
                                          signal == "SELL")  # Close on bearish crossover
                        
                        if exit_condition:
                            # Calculate profit (1 contract = 100 shares)
                            profit = (current_option_price - entry_price) * 100
                            balance += entry_price * 100 + profit  # Add back initial investment + profit
                            
                            # Determine reason for closing
                            if price_drop >= 0.1:
                                action = "CLOSE (PRICE DROP)"
                            elif high_drop >= 0.2:
                                action = "CLOSE (HIGH DROP)"
                            elif signal == "SELL":
                                action = "CLOSE (BEARISH SIGNAL)"
                            else:
                                action = "CLOSE (MAX PERIODS)"
                                
                            print(f"{action}: Profit=${profit:.2f}, New balance=${balance:.2f}")
                            
                            # Record the close action before resetting position
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'signal': signal,
                                'action': action,
                                'position': position,
                                'option_type': option_info['type'],
                                'option_strike': round(option_info['strike'], 2),
                                'option_expiry': option_info['expiry'],
                                'entry_price': round(entry_price, 2),
                                'current_price': round(current_option_price, 2),
                                'highest_price': round(highest_price, 2),
                                'lowest_price': None,
                                'profit': round(profit, 2),
                                'balance': round(balance, 2),
                                'periods_held': periods_held
                            }
                            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                            
                            # Save results immediately after a trade
                            results.to_csv(filename, index=False, float_format='%.2f')
                            
                            # Reset position
                            position = 0
                            entry_price = 0.0
                            highest_price = 0.0
                            lowest_price = float('inf')
                            entry_time = None
                            periods_held = 0
                            option_info = None
                            trade_count += 1
                            closed_position_this_iteration = True
                            
                            # Skip opening a new position this iteration to ensure CLOSE is recorded
                            skip_open_position_check = True
                
            elif position == -1:  # Long put
                # Find our option in the updated options chain
                if puts is not None and not puts.empty:
                    option_row = puts[puts['strike'] == option_info['strike']]
                    if not option_row.empty:
                        current_option_price = get_option_price(option_row.iloc[0])
                        print(f"Current put option price: ${current_option_price:.2f}, Entry price: ${entry_price:.2f}")
                        if current_option_price < lowest_price:
                            lowest_price = current_option_price
                            print(f"New lowest price: ${lowest_price:.2f}")
                        
                        # Check exit conditions for put
                        price_drop = (entry_price - current_option_price) / entry_price
                        low_rise = (current_option_price - lowest_price) / lowest_price
                        
                        # Close on signals: big price drop, rise from low, max hold time, or bullish crossover
                        exit_condition = (price_drop >= 0.1 or 
                                          low_rise >= 0.2 or 
                                          periods_held >= max_holding_periods or
                                          signal == "BUY")  # Close on bullish crossover
                        
                        if exit_condition:
                            # Calculate profit (1 contract = 100 shares)
                            profit = (current_option_price - entry_price) * 100
                            balance += entry_price * 100 + profit  # Add back initial investment + profit
                            
                            # Determine reason for closing
                            if price_drop >= 0.1:
                                action = "CLOSE (PRICE DROP)"
                            elif low_rise >= 0.2:
                                action = "CLOSE (LOW RISE)"
                            elif signal == "BUY":
                                action = "CLOSE (BULLISH SIGNAL)"
                            else:
                                action = "CLOSE (MAX PERIODS)"
                                
                            print(f"{action}: Profit=${profit:.2f}, New balance=${balance:.2f}")
                            
                            # Record the close action before resetting position
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'signal': signal,
                                'action': action,
                                'position': position,
                                'option_type': option_info['type'],
                                'option_strike': round(option_info['strike'], 2),
                                'option_expiry': option_info['expiry'],
                                'entry_price': round(entry_price, 2),
                                'current_price': round(current_option_price, 2),
                                'highest_price': None,
                                'lowest_price': round(lowest_price, 2),
                                'profit': round(profit, 2),
                                'balance': round(balance, 2),
                                'periods_held': periods_held
                            }
                            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                            
                            # Save results immediately after a trade
                            results.to_csv(filename, index=False, float_format='%.2f')
                            
                            # Reset position
                            position = 0
                            entry_price = 0.0
                            highest_price = 0.0
                            lowest_price = float('inf')
                            entry_time = None
                            periods_held = 0
                            option_info = None
                            trade_count += 1
                            closed_position_this_iteration = True
                            
                            # Skip opening a new position this iteration to ensure CLOSE is recorded
                            skip_open_position_check = True
        
        # If we don't have a position (or closed one) and can check for new signals, do so
        if position == 0 and not skip_open_position_check:            
            # Execute trades based on crossover signals (BUY or SELL)
            if signal in ["BUY", "SELL"]:
                     
                if signal == "BUY" and calls is not None and not calls.empty:
                    # Select the best call option that aligns with the bullish signal
                    selected_option = select_best_option(calls, 'call', stock_price, signal, option_price_history)
                    print(f"find a suitable call option {selected_option}")
                    
                    if selected_option is not None:
                        option_price = get_option_price(selected_option)
                        
                        if option_price is not None and option_price > 0:
                            # Check if we have enough balance for this option (1 contract = 100 shares)
                            contract_cost = option_price * 100
                            
                            if balance >= contract_cost:
                                # Buy call option
                                position = 1
                                entry_price = option_price
                                highest_price = option_price
                                entry_time = timestamp
                                periods_held = 0
                                
                                # Make sure strike is a scalar
                                option_strike_val = float(selected_option['strike'])
                                
                                option_info = {
                                    'type': 'call',
                                    'strike': option_strike_val,
                                    'expiry': expiry,
                                    'symbol': selected_option['contractSymbol']
                                }
                                
                                action = "BUY CALL"
                                option_type = "call"
                                option_strike = option_strike_val
                                option_expiry = expiry
                                current_option_price = option_price
                                
                                # Deduct the option price from balance (option contracts are for 100 shares)
                                balance -= contract_cost
                                
                                print(f"BUY CALL: Strike=${option_strike:.2f}, Expiry={option_expiry}, Price=${option_price:.2f}, Cost=${contract_cost:.2f}")
                                if hasattr(selected_option, 'price_trend') and selected_option.price_trend in ['UP', 'DOWN', 'NEUTRAL']:
                                    print(f"Option price trend: {selected_option.price_trend}")
                
                elif signal == "SELL" and puts is not None and not puts.empty:
                    # Select the best call option that aligns with the bullish signal
                    selected_option = select_best_option(puts, 'put', stock_price, signal, option_price_history)
                    print(f"find a suitable put option {selected_option}")
                    if selected_option is not None:
                        option_price = get_option_price(selected_option)
                        
                        if option_price is not None and option_price > 0:
                            # Check if we have enough balance for this option (1 contract = 100 shares)
                            contract_cost = option_price * 100
                            
                            if balance >= contract_cost:
                                # Buy put option
                                position = -1
                                entry_price = option_price
                                lowest_price = option_price
                                entry_time = timestamp
                                periods_held = 0
                                
                                # Make sure strike is a scalar
                                option_strike_val = float(selected_option['strike'])
                                
                                option_info = {
                                    'type': 'put',
                                    'strike': option_strike_val,
                                    'expiry': expiry,
                                    'symbol': selected_option['contractSymbol']
                                }
                                
                                action = "BUY PUT"
                                option_type = "put"
                                option_strike = option_strike_val
                                option_expiry = expiry
                                current_option_price = option_price
                                
                                # Deduct the option price from balance (option contracts are for 100 shares)
                                balance -= contract_cost
                                
                                print(f"BUY PUT: Strike=${option_strike:.2f}, Expiry={option_expiry}, Price=${option_price:.2f}, Cost=${contract_cost:.2f}")
                                if hasattr(selected_option, 'price_trend') and selected_option.price_trend in ['UP', 'DOWN', 'NEUTRAL']:
                                    print(f"Option price trend: {selected_option.price_trend}")
        
        else:
            # Only record this iteration if we didn't close a position (to avoid duplicate entries)
            if not closed_position_this_iteration:
                # Record this iteration with formatted floating point numbers
                record_row = {
                    'timestamp': timestamp,
                    'stock_price': round(current_stock_price, 2),
                    'hma': None if hma_value is None else round(hma_value, 2),
                    'signal': signal,
                    'action': action,
                    'position': position,
                    'option_type': option_type,
                    'option_strike': None if option_strike is None else round(option_strike, 2),
                    'option_expiry': option_expiry,
                    'entry_price': None if position == 0 else round(entry_price, 2),
                    'current_price': None if current_option_price is None else round(current_option_price, 2),
                    'highest_price': None if position != 1 else round(highest_price, 2),
                    'lowest_price': None if position != -1 else round(lowest_price, 2),
                    'profit': round(profit, 2),
                    'balance': round(balance, 2),
                    'periods_held': periods_held
                }
                results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                
                # Save results after each iteration
                results.to_csv(filename, index=False, float_format='%.2f')
            
            # Print summary
            print(f"Current balance: ${balance:.2f}")
            print(f"Total trades: {trade_count}")
            print(f"Current position: {position}")  # Add this to debug position status
            
        # Wait for the next iteration
        if iteration < max_iterations:
            next_check = datetime.now() + timedelta(minutes=interval_minutes)
            print(f"Next check at {next_check.strftime('%Y-%m-%d %H:%M:%S')}")
            time.sleep(interval_minutes * 60)
        
    # Final summary
    print("\n===== Simulation Complete =====")
    print(f"Initial balance: ${initial_balance:.2f}")
    print(f"Final balance: ${balance:.2f}")
    print(f"Profit/Loss: ${balance - initial_balance:.2f}")
    print(f"Return: {(balance - initial_balance) / initial_balance * 100:.2f}%")
    print(f"Total trades: {trade_count}")
    print(f"Results saved to {filename}")
    
    # Create summary plots
    plot_results(results, ticker, hull_period, output_dir)
    
def plot_results(results, ticker, hull_period, output_dir):
    """Create plots of the trading results"""
    if results.empty:
        print("No results to plot")
        return
    
    # Convert timestamp to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(results['timestamp']):
        results['timestamp'] = pd.to_datetime(results['timestamp'])
    
    # Set up the plot
    plt.figure(figsize=(16, 12))
    
    # Plot stock price and Hull MA
    plt.subplot(3, 1, 1)
    plt.plot(results['timestamp'], results['stock_price'], label='Stock Price', color='blue')
    
    # Plot Hull MA where available
    hma_mask = ~results['hma'].isna()
    if hma_mask.any():
        plt.plot(results['timestamp'][hma_mask], results['hma'][hma_mask], label='Hull MA', color='red', linestyle='--')
    
    # Plot buy and sell signals
    buy_calls = results[results['action'] == 'BUY CALL']
    buy_puts = results[results['action'] == 'BUY PUT']
    close_positions = results[results['action'].str.startswith('CLOSE')]
    
    if not buy_calls.empty:
        plt.scatter(buy_calls['timestamp'], buy_calls['stock_price'], marker='^', color='green', s=100, label='Buy Call')
    if not buy_puts.empty:
        plt.scatter(buy_puts['timestamp'], buy_puts['stock_price'], marker='v', color='red', s=100, label='Buy Put')
    if not close_positions.empty:
        plt.scatter(close_positions['timestamp'], close_positions['stock_price'], marker='X', color='purple', s=100, label='Close Position')
    
    plt.title(f"{ticker} - Hull MA ({hull_period}) Options Trading Strategy")
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot option prices
    plt.subplot(3, 1, 2)
    
    # Create a continuous option price line
    valid_price_mask = ~results['current_price'].isna()
    
    if valid_price_mask.any():
        plt.plot(results['timestamp'][valid_price_mask], 
                 results['current_price'][valid_price_mask], 
                 label='Option Price', color='blue')
        
        # Plot entry prices
        entries = results[(results['action'] == 'BUY CALL') | (results['action'] == 'BUY PUT')]
        if not entries.empty:
            plt.scatter(entries['timestamp'], entries['entry_price'], marker='o', color='green', s=80, label='Entry Price')
        
        # Plot exit prices
        exits = results[results['action'].str.startswith('CLOSE')]
        if not exits.empty:
            plt.scatter(exits['timestamp'], exits['current_price'], marker='X', color='red', s=80, label='Exit Price')
    
    plt.title('Option Prices')
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot account balance
    plt.subplot(3, 1, 3)
    plt.plot(results['timestamp'], results['balance'], label='Account Balance', color='green')
    plt.title('Account Balance')
    plt.xlabel('Time')
    plt.ylabel('Balance ($)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{output_dir}/{ticker}_hullma_options_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {plot_filename}")

if __name__ == "__main__":
    # Get user input for simulation parameters
    print("===== Hull MA Options Trading Simulator =====")
    ticker = input("Enter ticker symbol (default: SPY): ").strip().upper() or "SPY"
    hull_period_str = input("Enter Hull MA period (default: 20): ").strip() or "20"
    interval_minutes_str = input("Enter check interval in minutes (default: 5): ").strip() or "5"
    max_periods_str = input("Enter maximum periods to hold an option (default: 20): ").strip() or "20"
    max_iterations_str = input("Enter maximum iterations to run (default: 100): ").strip() or "100"
    
    try:
        hull_period = int(hull_period_str)
        interval_minutes = int(interval_minutes_str)
        max_periods = int(max_periods_str)
        max_iterations = int(max_iterations_str)
        
        # Run the simulation
        results = run_real_time_simulation(
            ticker=ticker,
            hull_period=hull_period,
            interval_minutes=interval_minutes,
            max_holding_periods=max_periods,
            max_iterations=max_iterations
        )
        
    except ValueError as e:
        print(f"Error with input parameters: {e}")
    except Exception as e:
        print(f"Error running simulation: {e}")

'''
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from datetime import datetime, timedelta

def simple_hull_ma(prices, period=20):
    """Very simple Hull MA calculation using numpy arrays only"""
    # Ensure we're working with numpy arrays
    prices = np.array(prices)
    
    # Calculate periods
    half_period = int(period / 2)
    sqrt_period = int(np.sqrt(period))
    
    # Arrays to store results
    wma_half = np.zeros_like(prices)
    wma_full = np.zeros_like(prices)
    
    # Calculate WMAs manually
    for i in range(len(prices)):
        # WMA for half period
        if i >= half_period - 1:
            weights = np.arange(1, half_period + 1)
            window = prices[i - half_period + 1:i + 1]
            wma_half[i] = np.sum(weights * window) / np.sum(weights)
            
        # WMA for full period
        if i >= period - 1:
            weights = np.arange(1, period + 1)
            window = prices[i - period + 1:i + 1]
            wma_full[i] = np.sum(weights * window) / np.sum(weights)
    
    # Calculate 2 * WMA(half period) - WMA(full period)
    raw_hma = 2 * wma_half - wma_full
    
    # Final Hull MA
    hma = np.zeros_like(prices)
    for i in range(len(prices)):
        if i >= period - 1 + sqrt_period - 1:  # Need enough data for raw_hma to be valid
            weights = np.arange(1, sqrt_period + 1)
            window = raw_hma[i - sqrt_period + 1:i + 1]
            hma[i] = np.sum(weights * window) / np.sum(weights)
    
    return hma

def get_latest_data(ticker, period="5d", interval="1m"):
    """Get the latest market data for a ticker"""
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        # Make sure we have data
        if data.empty:
            print(f"No data available for {ticker}")
            return None
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None


def get_hull_ma_signal(data, period=20):
    """
    Calculate Hull MA and determine the trading signal based on crossovers
    - BUY signal when price crosses above Hull MA (crossover from low to up)
    - SELL signal when price crosses below Hull MA (crossover from up to down)
    """
    if data is None or len(data) < period + 10:  # Need enough data for HMA calculation
        return "HOLD", None
    
    # Calculate Hull MA on the Close prices
    close_prices = data['Close'].values
    hma = simple_hull_ma(close_prices, period)
    
    # Get the latest price and HMA value
    latest_price = close_prices[-1]
    latest_hma = hma[-1]  # Get the last value of the HMA array
    
    # Need at least 2 data points for crossover detection
    if len(close_prices) < 2 or np.isnan(latest_hma) or np.isnan(hma[-2]):
        return "HOLD", latest_hma
    
    # Convert to float to ensure it's a scalar
    latest_hma = float(latest_hma)
    
    # Check for crossover by examining current and previous price relationships to HMA
    prev_price = close_prices[-2]
    prev_hma = hma[-2]
    
    # Bullish crossover: Previous price below HMA, current price above HMA
    if prev_price < prev_hma and latest_price > latest_hma:
        return "BUY", latest_hma
    # Bearish crossover: Previous price above HMA, current price below HMA
    elif prev_price > prev_hma and latest_price < latest_hma:
        return "SELL", latest_hma
    # No crossover, maintain previous signal
    else:
        if latest_price > latest_hma:
            return "BULLISH", latest_hma  # Price above MA but no crossover
        elif latest_price < latest_hma:
            return "BEARISH", latest_hma  # Price below MA but no crossover
        else:
            return "HOLD", latest_hma


def predict_option_price_trend(option_data, period=5):
    """
    Predict if an option's price is likely to go up or down
    based on recent price movement and simple momentum
    
    Returns 'UP', 'DOWN', or 'NEUTRAL'
    """
    if option_data is None or len(option_data) < 2:
        return "NEUTRAL"
    
    # Calculate simple momentum based on recent price changes
    try:
        # Extract recent price history
        last_price = option_data[-1]
        price_changes = np.diff(option_data)
        
        # Calculate momentum indicators
        avg_change = np.mean(price_changes)
        recent_change = price_changes[-1] if len(price_changes) > 0 else 0
        
        # Use a simple heuristic to determine trend
        if avg_change > 0 and recent_change > 0:
            return "UP"
        elif avg_change < 0 and recent_change < 0:
            return "DOWN"
        else:
            # Check if recent changes are more influential
            if abs(recent_change) > 1.5 * abs(avg_change):
                return "UP" if recent_change > 0 else "DOWN"
            else:
                return "NEUTRAL"
    except Exception as e:
        print(f"Error in option price prediction: {e}")
        return "NEUTRAL"


def get_nearest_options(ticker, num_strikes=5):
    """Get option contracts with strikes near the current stock price"""
    try:
        # Get stock ticker
        stock = yf.Ticker(ticker)
        
        # Get current stock price
        current_price = float(stock.history(period="1d")['Close'].iloc[-1])
        
        # Get available expiration dates
        expirations = stock.options
        
        if not expirations:
            print(f"No options available for {ticker}")
            return None, None, current_price, None
        
        # Get the nearest expiration date
        nearest_expiry = expirations[0]
        
        # Get option chain for this expiration
        options = stock.option_chain(nearest_expiry)
        
        # Get all available strikes
        all_strikes = sorted(list(set(options.calls['strike'].values)))
        
        # Find the closest strike to current price
        closest_idx = min(range(len(all_strikes)), 
                           key=lambda i: abs(all_strikes[i] - current_price))
        
        # Get strikes around the current price
        start_idx = max(0, closest_idx - num_strikes // 2)
        end_idx = min(len(all_strikes) - 1, closest_idx + num_strikes // 2)
        
        nearby_strikes = all_strikes[start_idx:end_idx + 1]
        
        # Filter options to only include nearby strikes
        nearby_calls = options.calls[options.calls['strike'].isin(nearby_strikes)]
        nearby_puts = options.puts[options.puts['strike'].isin(nearby_strikes)]
        
        return nearby_calls, nearby_puts, current_price, nearest_expiry
    
    except Exception as e:
        print(f"Error getting options for {ticker}: {e}")
        return None, None, 0, None


def select_best_option(options, option_type, current_price, market_signal, option_history=None):
    """
    Select the best option contract based on:
    1. Price prediction trend aligning with market signal
    2. Liquidity, Greeks, and other factors
    
    Parameters:
    options: DataFrame with option data
    option_type: 'call' or 'put'
    current_price: Current stock price
    market_signal: 'BUY', 'SELL', 'BULLISH', 'BEARISH' or 'HOLD'
    option_history: Historical option price data (dict with contractSymbol keys)
    
    Returns:
    Selected option or None if no suitable option is found
    """
    if options is None or options.empty:
        return None
    
    # Create a copy to avoid SettingWithCopyWarning
    options = options.copy()
    
    # Filter options that are out of the money but not too far out
    if option_type == 'call':
        filtered = options[options['strike'] >= current_price * 0.95]
        # If no suitable options, get the ATM or closest ITM
        if filtered.empty:
            filtered = options.iloc[options['strike'].argmax():options['strike'].argmax()+1]
    else:  # put
        filtered = options[options['strike'] <= current_price * 1.05]
        # If no suitable options, get the ATM or closest ITM
        if filtered.empty:
            filtered = options.iloc[options['strike'].argmin():options['strike'].argmin()+1]
    
    if filtered.empty:
        return None
    
    # Create a copy to avoid SettingWithCopyWarning
    filtered = filtered.copy()
    
    # Add predicted price trend for each option
    filtered['price_trend'] = 'NEUTRAL'
    if option_history is not None:
        for idx, option in filtered.iterrows():
            if option['contractSymbol'] in option_history:
                price_history = option_history[option['contractSymbol']]
                filtered.at[idx, 'price_trend'] = predict_option_price_trend(price_history)
    
    # Filter options based on market signal and predicted trend
    if market_signal == "BUY" or market_signal == "BULLISH":
        if option_type == 'call':
            # For bullish signals, prefer calls with upward trend
            trend_filtered = filtered[filtered['price_trend'] == 'UP']
            if not trend_filtered.empty:
                filtered = trend_filtered
                print(f"Found {len(trend_filtered)} call options with upward price trend")
            else:
                print("No call options with upward price trend found")
    elif market_signal == "SELL" or market_signal == "BEARISH":
        if option_type == 'put':
            # For bearish signals, prefer puts with upward trend
            trend_filtered = filtered[filtered['price_trend'] == 'UP']
            if not trend_filtered.empty:
                filtered = trend_filtered
                print(f"Found {len(trend_filtered)} put options with upward price trend")
            else:
                print("No put options with upward price trend found")
    
    # Score each option based on various factors
    filtered['score'] = 0.0
    
    # Normalize volume
    max_volume = filtered['volume'].max()
    if max_volume > 0:
        filtered['vol_score'] = filtered['volume'] / max_volume
    else:
        filtered['vol_score'] = 0
    
    # Normalize open interest
    max_oi = filtered['openInterest'].max()
    if max_oi > 0:
        filtered['oi_score'] = filtered['openInterest'] / max_oi
    else:
        filtered['oi_score'] = 0
    
    # Consider implied volatility (lower is better for purchasing)
    max_iv = filtered['impliedVolatility'].max()
    if max_iv > 0:
        filtered['iv_score'] = 1 - (filtered['impliedVolatility'] / max_iv)
    else:
        filtered['iv_score'] = 0
    
    # Add price trend score
    filtered['trend_score'] = 0.0
    for idx, option in filtered.iterrows():
        if option['price_trend'] == 'UP':
            filtered.at[idx, 'trend_score'] = 1.0
        elif option['price_trend'] == 'NEUTRAL':
            filtered.at[idx, 'trend_score'] = 0.5
    
    # Calculate delta-based score only if delta column exists
    if 'delta' in filtered.columns:
        # Calculate the delta score - we want options with delta close to 0.5
        # Delta is usually between 0 and 1 for calls, -1 and 0 for puts
        if option_type == 'call':
            filtered['delta_score'] = 1 - abs(filtered['delta'] - 0.5) * 2
        else:
            filtered['delta_score'] = 1 - abs(filtered['delta'] + 0.5) * 2
            
        # Calculate final score with delta
        filtered['score'] = (
            filtered['vol_score'] * 0.2 + 
            filtered['oi_score'] * 0.15 + 
            filtered['iv_score'] * 0.15 + 
            filtered['delta_score'] * 0.25 +
            filtered['trend_score'] * 0.25
        )
    else:
        # Calculate final score without delta
        filtered['score'] = (
            filtered['vol_score'] * 0.25 + 
            filtered['oi_score'] * 0.2 + 
            filtered['iv_score'] * 0.2 +
            filtered['trend_score'] * 0.35
        )
    
    # Select the option with the highest score
    if not filtered.empty:
        best_option = filtered.loc[filtered['score'].idxmax()]
        return best_option
    
    return None


def get_option_price(option):
    """Get the current price of an option"""
    if pd.isna(option['lastPrice']) or option['lastPrice'] == 0:
        # Use bid-ask midpoint if last price is not available
        if not pd.isna(option['bid']) and not pd.isna(option['ask']):
            return float((option['bid'] + option['ask']) / 2)
        else:
            return None
    return float(option['lastPrice'])


def run_real_time_simulation(ticker, hull_period=20, interval_minutes=5, max_holding_periods=20, max_iterations=100, initial_balance=10000.0):
    """
    Run a real-time simulation of the improved Hull MA options trading strategy
    
    Parameters:
    ticker: Stock ticker symbol
    hull_period: Period for Hull MA calculation
    interval_minutes: Time interval between checks in minutes
    max_holding_periods: Maximum number of periods to hold an option
    max_iterations: Maximum number of iterations to run
    initial_balance: Initial account balance
    
    Returns:
    DataFrame with trading results
    """
    # Create output directory if it doesn't exist
    output_dir = "options_trading_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename for results
    start_time = datetime.now()
    filename = f"{output_dir}/{ticker}_hullma_options_{start_time.strftime('%Y%m%d_%H%M%S')}.csv"
    
    # Initialize results DataFrame
    columns = [
        'timestamp', 'stock_price', 'hma', 'signal', 'action', 'position', 
        'option_type', 'option_strike', 'option_expiry', 'entry_price', 'current_price', 
        'highest_price', 'lowest_price', 'profit', 'balance', 'periods_held'
    ]
    results = pd.DataFrame(columns=columns)
    
    # Initialize trading variables
    position = 0  # 0: none, 1: long call, -1: long put
    entry_price = 0.0
    highest_price = 0.0
    lowest_price = float('inf')
    balance = initial_balance
    entry_time = None
    periods_held = 0
    option_info = None
    trade_count = 0
    
    # To track option price history
    option_price_history = {}
    
    # Flag to skip a cycle after closing a position to ensure CLOSE is recorded
    skip_open_position_check = False
    
    print(f"Starting real-time simulation for {ticker}")
    print(f"Checking every {interval_minutes} minutes, max {max_iterations} iterations")
    print(f"Initial balance: ${balance:.2f}")
    
    for iteration in range(1, max_iterations + 1):
        timestamp = datetime.now()
        print(f"\nIteration {iteration} - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get the latest stock data
        data = get_latest_data(ticker, period="5d", interval=f"{max(1, interval_minutes)}m")
        
        if data is None:
            print("No data available, skipping iteration")
            time.sleep(60)  # Wait a minute and try again
            continue
        
        current_stock_price = float(data['Close'].iloc[-1])
        print(f"Current stock price: ${current_stock_price:.2f}")
        
        # Initialize values for this iteration
        hma_value = None
        signal = "HOLD"
        action = "HOLD"
        option_type = None
        option_strike = None
        option_expiry = None
        current_option_price = None
        profit = 0.0
        
        # Debug info about current state
        print(f"Current position state: {position}")
        if position != 0 and option_info is not None:
            print(f"Holding {option_info['type']} option at strike ${option_info['strike']:.2f}")
            
        # Calculate Hull MA signal
        signal, hma_value = get_hull_ma_signal(data, hull_period)
        
        # Make sure hma_value is a scalar before formatting
        if hma_value is not None:
            if isinstance(hma_value, (pd.Series, np.ndarray)):
                hma_value = float(hma_value)  # Convert to float if it's a Series or array
            print(f"Hull MA: ${hma_value:.2f}, Signal: {signal}")
        else:
            print(f"Hull MA: N/A, Signal: {signal}")
        
        # Get updated option chains
        calls, puts, stock_price, expiry = get_nearest_options(ticker)
        
        # Update option price history
        if calls is not None and not calls.empty:
            for _, option in calls.iterrows():
                symbol = option['contractSymbol']
                price = get_option_price(option)
                if price is not None:
                    if symbol not in option_price_history:
                        option_price_history[symbol] = []
                    option_price_history[symbol].append(price)
                    # Keep only the last 10 prices to limit memory usage
                    if len(option_price_history[symbol]) > 10:
                        option_price_history[symbol] = option_price_history[symbol][-10:]
        
        if puts is not None and not puts.empty:
            for _, option in puts.iterrows():
                symbol = option['contractSymbol']
                price = get_option_price(option)
                if price is not None:
                    if symbol not in option_price_history:
                        option_price_history[symbol] = []
                    option_price_history[symbol].append(price)
                    # Keep only the last 10 prices to limit memory usage
                    if len(option_price_history[symbol]) > 10:
                        option_price_history[symbol] = option_price_history[symbol][-10:]
        
        # If we have a position, check if we should close it
        closed_position_this_iteration = False
        if position != 0:
            periods_held += 1
            print(f"Currently holding a {option_info['type']} option, periods held: {periods_held}/{max_holding_periods}")
            
            if position == 1:  # Long call
                # Find our option in the updated options chain
                if calls is not None and not calls.empty:
                    option_row = calls[calls['strike'] == option_info['strike']]
                    if not option_row.empty:
                        current_option_price = get_option_price(option_row.iloc[0])
                        print(f"Current call option price: ${current_option_price:.2f}, Entry price: ${entry_price:.2f}")
                        if current_option_price > highest_price:
                            highest_price = current_option_price
                            print(f"New highest price: ${highest_price:.2f}")
                        
                        # Check exit conditions for call
                        price_drop = (entry_price - current_option_price) / entry_price
                        high_drop = (highest_price - current_option_price) / highest_price
                        
                        # Close on signals: big price drop, drop from high, max hold time, or bearish crossover
                        exit_condition = (price_drop >= 0.1 or 
                                          high_drop >= 0.2 or 
                                          periods_held >= max_holding_periods or
                                          signal == "SELL")  # Close on bearish crossover
                        
                        if exit_condition:
                            # Calculate profit (1 contract = 100 shares)
                            profit = (current_option_price - entry_price) * 100
                            balance += entry_price * 100 + profit  # Add back initial investment + profit
                            
                            # Determine reason for closing
                            if price_drop >= 0.1:
                                action = "CLOSE (PRICE DROP)"
                            elif high_drop >= 0.2:
                                action = "CLOSE (HIGH DROP)"
                            elif signal == "SELL":
                                action = "CLOSE (BEARISH SIGNAL)"
                            else:
                                action = "CLOSE (MAX PERIODS)"
                                
                            print(f"{action}: Profit=${profit:.2f}, New balance=${balance:.2f}")
                            
                            # Record the close action before resetting position
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'signal': signal,
                                'action': action,
                                'position': position,
                                'option_type': option_info['type'],
                                'option_strike': round(option_info['strike'], 2),
                                'option_expiry': option_info['expiry'],
                                'entry_price': round(entry_price, 2),
                                'current_price': round(current_option_price, 2),
                                'highest_price': round(highest_price, 2),
                                'lowest_price': None,
                                'profit': round(profit, 2),
                                'balance': round(balance, 2),
                                'periods_held': periods_held
                            }
                            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                            
                            # Save results immediately after a trade
                            results.to_csv(filename, index=False, float_format='%.2f')
                            
                            # Reset position
                            position = 0
                            entry_price = 0.0
                            highest_price = 0.0
                            lowest_price = float('inf')
                            entry_time = None
                            periods_held = 0
                            option_info = None
                            trade_count += 1
                            closed_position_this_iteration = True
                            
                            # Skip opening a new position this iteration to ensure CLOSE is recorded
                            skip_open_position_check = True
                
            elif position == -1:  # Long put
                # Find our option in the updated options chain
                if puts is not None and not puts.empty:
                    option_row = puts[puts['strike'] == option_info['strike']]
                    if not option_row.empty:
                        current_option_price = get_option_price(option_row.iloc[0])
                        print(f"Current put option price: ${current_option_price:.2f}, Entry price: ${entry_price:.2f}")
                        if current_option_price < lowest_price:
                            lowest_price = current_option_price
                            print(f"New lowest price: ${lowest_price:.2f}")
                        
                        # Check exit conditions for put
                        price_drop = (entry_price - current_option_price) / entry_price
                        low_rise = (current_option_price - lowest_price) / lowest_price
                        
                        # Close on signals: big price drop, rise from low, max hold time, or bullish crossover
                        exit_condition = (price_drop >= 0.1 or 
                                          low_rise >= 0.2 or 
                                          periods_held >= max_holding_periods or
                                          signal == "BUY")  # Close on bullish crossover
                        
                        if exit_condition:
                            # Calculate profit (1 contract = 100 shares)
                            profit = (current_option_price - entry_price) * 100
                            balance += entry_price * 100 + profit  # Add back initial investment + profit
                            
                            # Determine reason for closing
                            if price_drop >= 0.1:
                                action = "CLOSE (PRICE DROP)"
                            elif low_rise >= 0.2:
                                action = "CLOSE (LOW RISE)"
                            elif signal == "BUY":
                                action = "CLOSE (BULLISH SIGNAL)"
                            else:
                                action = "CLOSE (MAX PERIODS)"
                                
                            print(f"{action}: Profit=${profit:.2f}, New balance=${balance:.2f}")
                            
                            # Record the close action before resetting position
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'signal': signal,
                                'action': action,
                                'position': position,
                                'option_type': option_info['type'],
                                'option_strike': round(option_info['strike'], 2),
                                'option_expiry': option_info['expiry'],
                                'entry_price': round(entry_price, 2),
                                'current_price': round(current_option_price, 2),
                                'highest_price': None,
                                'lowest_price': round(lowest_price, 2),
                                'profit': round(profit, 2),
                                'balance': round(balance, 2),
                                'periods_held': periods_held
                            }
                            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                            
                            # Save results immediately after a trade
                            results.to_csv(filename, index=False, float_format='%.2f')
                            
                            # Reset position
                            position = 0
                            entry_price = 0.0
                            highest_price = 0.0
                            lowest_price = float('inf')
                            entry_time = None
                            periods_held = 0
                            option_info = None
                            trade_count += 1
                            closed_position_this_iteration = True
                            
                            # Skip opening a new position this iteration to ensure CLOSE is recorded
                            skip_open_position_check = True
        
        # If we don't have a position (or closed one) and can check for new signals, do so
        if position == 0 and not skip_open_position_check:            
            # Execute trades based on crossover signals (BUY or SELL)
            if signal in ["BUY", "SELL"]:
                if signal == "BUY" and calls is not None and not calls.empty:
                    # Select the best call option that aligns with the bullish signal
                    selected_option = select_best_option(calls, 'call', stock_price, signal, option_price_history)
                    
                    if selected_option is not None:
                        option_price = get_option_price(selected_option)
                        
                        if option_price is not None and option_price > 0:
                            # Check if we have enough balance for this option (1 contract = 100 shares)
                            contract_cost = option_price * 100
                            
                            if balance >= contract_cost:
                                # Buy call option
                                position = 1
                                entry_price = option_price
                                highest_price = option_price
                                entry_time = timestamp
                                periods_held = 0
                                
                                # Make sure strike is a scalar
                                option_strike_val = float(selected_option['strike'])
                                
                                option_info = {
                                    'type': 'call',
                                    'strike': option_strike_val,
                                    'expiry': expiry,
                                    'symbol': selected_option['contractSymbol']
                                }
                                
                                action = "BUY CALL"
                                option_type = "call"
                                option_strike = option_strike_val
                                option_expiry = expiry
                                current_option_price = option_price
                                
                                # Deduct the option price from balance (option contracts are for 100 shares)
                                balance -= contract_cost
                                
                                print(f"BUY CALL: Strike=${option_strike:.2f}, Expiry={option_expiry}, Price=${option_price:.2f}, Cost=${contract_cost:.2f}")
                                if hasattr(selected_option, 'price_trend') and selected_option.price_trend in ['UP', 'DOWN', 'NEUTRAL']:
                                    print(f"Option price trend: {selected_option.price_trend}")
                
                elif signal == "SELL" and puts is not None and not puts.empty:
                    if selected_option is not None:
                        option_price = get_option_price(selected_option)
                        
                        if option_price is not None and option_price > 0:
                            # Check if we have enough balance for this option (1 contract = 100 shares)
                            contract_cost = option_price * 100
                            
                            if balance >= contract_cost:
                                # Buy put option
                                position = -1
                                entry_price = option_price
                                lowest_price = option_price
                                entry_time = timestamp
                                periods_held = 0
                                
                                # Make sure strike is a scalar
                                option_strike_val = float(selected_option['strike'])
                                
                                option_info = {
                                    'type': 'put',
                                    'strike': option_strike_val,
                                    'expiry': expiry,
                                    'symbol': selected_option['contractSymbol']
                                }
                                
                                action = "BUY PUT"
                                option_type = "put"
                                option_strike = option_strike_val
                                option_expiry = expiry
                                current_option_price = option_price
                                
                                # Deduct the option price from balance (option contracts are for 100 shares)
                                balance -= contract_cost
                                
                                print(f"BUY PUT: Strike=${option_strike:.2f}, Expiry={option_expiry}, Price=${option_price:.2f}, Cost=${contract_cost:.2f}")
                                if hasattr(selected_option, 'price_trend') and selected_option.price_trend in ['UP', 'DOWN', 'NEUTRAL']:
                                    print(f"Option price trend: {selected_option.price_trend}")
        
        else:
        # Only record this iteration if we didn't close a position (to avoid duplicate entries)
        if not closed_position_this_iteration:
            # Record this iteration with formatted floating point numbers
            record_row = {
                'timestamp': timestamp,
                'stock_price': round(current_stock_price, 2),
                'hma': None if hma_value is None else round(hma_value, 2),
                'signal': signal,
                'action': action,
                'position': position,
                'option_type': option_type,
                'option_strike': None if option_strike is None else round(option_strike, 2),
                'option_expiry': option_expiry,
                'entry_price': None if position == 0 else round(entry_price, 2),
                'current_price': None if current_option_price is None else round(current_option_price, 2),
                'highest_price': None if position != 1 else round(highest_price, 2),
                'lowest_price': None if position != -1 else round(lowest_price, 2),
                'profit': round(profit, 2),
                'balance': round(balance, 2),
                'periods_held': periods_held
            }
            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
            
            # Save results after each iteration
            results.to_csv(filename, index=False, float_format='%.2f')
        
        # Print summary
        print(f"Current balance: ${balance:.2f}")
        print(f"Total trades: {trade_count}")
        print(f"Current position: {position}")  # Add this to debug position status
        
        # Wait for the next iteration
        if iteration < max_iterations:
            next_check = datetime.now() + timedelta(minutes=interval_minutes)
            print(f"Next check at {next_check.strftime('%Y-%m-%d %H:%M:%S')}")
            time.sleep(interval_minutes * 60)
    
    # Final summary
    print("\n===== Simulation Complete =====")
    print(f"Initial balance: ${initial_balance:.2f}")
    print(f"Final balance: ${balance:.2f}")
    print(f"Profit/Loss: ${balance - initial_balance:.2f}")
    print(f"Return: {(balance - initial_balance) / initial_balance * 100:.2f}%")
    print(f"Total trades: {trade_count}")
    print(f"Results saved to {filename}")
    
    # Create summary plots
    plot_results(results, ticker, hull_period, output_dir)
    
def plot_results(results, ticker, hull_period, output_dir):
    """Create plots of the trading results"""
    if results.empty:
        print("No results to plot")
        return
    
    # Convert timestamp to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(results['timestamp']):
        results['timestamp'] = pd.to_datetime(results['timestamp'])
    
    # Set up the plot
    plt.figure(figsize=(16, 12))
    
    # Plot stock price and Hull MA
    plt.subplot(3, 1, 1)
    plt.plot(results['timestamp'], results['stock_price'], label='Stock Price', color='blue')
    
    # Plot Hull MA where available
    hma_mask = ~results['hma'].isna()
    if hma_mask.any():
        plt.plot(results['timestamp'][hma_mask], results['hma'][hma_mask], label='Hull MA', color='red', linestyle='--')
    
    # Plot buy and sell signals
    buy_calls = results[results['action'] == 'BUY CALL']
    buy_puts = results[results['action'] == 'BUY PUT']
    close_positions = results[results['action'].str.startswith('CLOSE')]
    
    if not buy_calls.empty:
        plt.scatter(buy_calls['timestamp'], buy_calls['stock_price'], marker='^', color='green', s=100, label='Buy Call')
    if not buy_puts.empty:
        plt.scatter(buy_puts['timestamp'], buy_puts['stock_price'], marker='v', color='red', s=100, label='Buy Put')
    if not close_positions.empty:
        plt.scatter(close_positions['timestamp'], close_positions['stock_price'], marker='X', color='purple', s=100, label='Close Position')
    
    plt.title(f"{ticker} - Hull MA ({hull_period}) Options Trading Strategy")
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot option prices
    plt.subplot(3, 1, 2)
    
    # Create a continuous option price line
    valid_price_mask = ~results['current_price'].isna()
    
    if valid_price_mask.any():
        plt.plot(results['timestamp'][valid_price_mask], 
                 results['current_price'][valid_price_mask], 
                 label='Option Price', color='blue')
        
        # Plot entry prices
        entries = results[(results['action'] == 'BUY CALL') | (results['action'] == 'BUY PUT')]
        if not entries.empty:
            plt.scatter(entries['timestamp'], entries['entry_price'], marker='o', color='green', s=80, label='Entry Price')
        
        # Plot exit prices
        exits = results[results['action'].str.startswith('CLOSE')]
        if not exits.empty:
            plt.scatter(exits['timestamp'], exits['current_price'], marker='X', color='red', s=80, label='Exit Price')
    
    plt.title('Option Prices')
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot account balance
    plt.subplot(3, 1, 3)
    plt.plot(results['timestamp'], results['balance'], label='Account Balance', color='green')
    plt.title('Account Balance')
    plt.xlabel('Time')
    plt.ylabel('Balance ($)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{output_dir}/{ticker}_hullma_options_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {plot_filename}")

if __name__ == "__main__":
    # Get user input for simulation parameters
    print("===== Hull MA Options Trading Simulator =====")
    ticker = input("Enter ticker symbol (default: SPY): ").strip().upper() or "SPY"
    hull_period_str = input("Enter Hull MA period (default: 20): ").strip() or "20"
    interval_minutes_str = input("Enter check interval in minutes (default: 5): ").strip() or "5"
    max_periods_str = input("Enter maximum periods to hold an option (default: 20): ").strip() or "20"
    max_iterations_str = input("Enter maximum iterations to run (default: 100): ").strip() or "100"
    
    try:
        hull_period = int(hull_period_str)
        interval_minutes = int(interval_minutes_str)
        max_periods = int(max_periods_str)
        max_iterations = int(max_iterations_str)
        
        # Run the simulation
        results = run_real_time_simulation(
            ticker=ticker,
            hull_period=hull_period,
            interval_minutes=interval_minutes,
            max_holding_periods=max_periods,
            max_iterations=max_iterations
        )
        
    except ValueError as e:
        print(f"Error with input parameters: {e}")
    except Exception as e:
        print(f"Error running simulation: {e}")

        '''