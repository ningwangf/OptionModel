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
        # Try multiple times to ensure we get data
        attempts = 0
        max_attempts = 3
        
        while attempts < max_attempts:
            data = yf.download(ticker, period=period, interval=interval, progress=False)
            
            # Make sure we have enough data
            if data.empty:
                print(f"No data available for {ticker}, attempt {attempts+1}/{max_attempts}")
                attempts += 1
                time.sleep(2)  # Wait before trying again
                continue
                
            print(f"Successfully fetched {len(data)} data points for {ticker}")
            return data
            
        print(f"Failed to get data after {max_attempts} attempts")
        return None
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def get_hull_ma_signal(data, period=20):
    """
    Calculate Hull MA and determine the trading signal based on crossovers
    - BUY signal when price crosses above Hull MA (crossover from low to up)
    - SELL signal when price crosses below Hull MA (crossover from up to down)
    """
    # Ensure we have enough data
    if data is None or len(data) < period:
        print("Not enough data for HMA calculation")
        return "HOLD", None
    
    # Calculate Hull MA on the Close prices
    close_prices = data['Close'].values
    hma = simple_hull_ma(close_prices, period)
    
    # Get the latest price and HMA value
    latest_price = close_prices[-1]
    latest_hma = hma[-1]
    
    # Exit early if HMA calculation failed
    if np.isnan(latest_hma):
        print("HMA calculation resulted in NaN")
        return "HOLD", None
    
    # Convert to float to ensure it's a scalar
    latest_hma = float(latest_hma)
    
    # ENHANCED CROSSOVER DETECTION
    # Instead of just looking at the previous point,
    # check for crossovers within the last several points
    lookback = 5  # Check last 5 points for crossovers
    
    if len(close_prices) >= lookback and len(hma) >= lookback:
        # Get prices and HMA values for the lookback period
        recent_prices = close_prices[-lookback:]
        recent_hma = hma[-lookback:]
        
        # Find where price was below HMA
        price_below = recent_prices < recent_hma
        
        # Find where price was above HMA
        price_above = recent_prices > recent_hma
        
        # Check for a transition from below to above (BUY signal)
        for i in range(1, len(price_below)):
            if price_below[i-1] and price_above[i]:
                print(f"Detected BUY signal: price crossed above HMA at position {i} in lookback window")
                return "BUY", latest_hma
        
        # Check for a transition from above to below (SELL signal)
        for i in range(1, len(price_above)):
            if price_above[i-1] and price_below[i]:
                print(f"Detected SELL signal: price crossed below HMA at position {i} in lookback window")
                return "SELL", latest_hma
    
    # If no crossover was detected, check if price has been consistently
    # above or below HMA for several periods
    consistent_periods = 3  # Reduced from 5 to be more sensitive
    
    if len(close_prices) >= consistent_periods and len(hma) >= consistent_periods:
        # Count how many recent periods price was above HMA
        above_count = sum(close_prices[-consistent_periods:] > hma[-consistent_periods:])
        
        # If price has been consistently above HMA for the last N periods
        if above_count == consistent_periods:
            print(f"Price consistently above HMA for {consistent_periods} periods - generating BUY signal")
            return "BUY", latest_hma
            
        # If price has been consistently below HMA for the last N periods
        elif above_count == 0:
            print(f"Price consistently below HMA for {consistent_periods} periods - generating SELL signal")
            return "SELL", latest_hma
    
    # DEBUG: Print the current price and HMA relationship
    if latest_price > latest_hma:
        print(f"Current price (${latest_price:.2f}) is above HMA (${latest_hma:.2f}) by ${latest_price - latest_hma:.2f}")
        return "BULLISH", latest_hma
    else:
        print(f"Current price (${latest_price:.2f}) is below HMA (${latest_hma:.2f}) by ${latest_hma - latest_price:.2f}")
        return "BEARISH", latest_hma

def get_nearest_expiring_options(ticker, num_strikes=3):
    """Get option contracts with strikes near the current stock price, expiring today or tomorrow"""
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
        
        # Find the expiration date closest to today or tomorrow
        today = datetime.now().date()
        tomorrow = today + timedelta(days=1)
        
        # Convert all expirations to datetime objects for comparison
        expiry_dates = [datetime.strptime(exp, '%Y-%m-%d').date() for exp in expirations]
        
        # Filter for dates that are today or tomorrow
        valid_expiry_indices = [i for i, date in enumerate(expiry_dates) 
                               if date == today or date == tomorrow]
        
        # If no expirations for today or tomorrow, get the closest one
        if not valid_expiry_indices:
            closest_expiry_idx = min(range(len(expiry_dates)), 
                                     key=lambda i: abs((expiry_dates[i] - today).days))
            selected_expiry = expirations[closest_expiry_idx]
            print(f"No options expiring today or tomorrow. Selected closest date: {selected_expiry}")
        else:
            # Get the closest expiration (today preferred over tomorrow)
            closest_expiry_idx = min(valid_expiry_indices, 
                                    key=lambda i: abs((expiry_dates[i] - today).days))
            selected_expiry = expirations[closest_expiry_idx]
            print(f"Selected expiration date: {selected_expiry}")
        
        # Get option chain for this expiration
        options = stock.option_chain(selected_expiry)
        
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
        
        return nearby_calls, nearby_puts, current_price, selected_expiry
    
    except Exception as e:
        print(f"Error getting options for {ticker}: {e}")
        return None, None, 0, None

def select_high_gamma_option(options, current_price):
    """
    Select the option with highest gamma near the current stock price
    
    Parameters:
    options: DataFrame with option data
    current_price: Current stock price
    
    Returns:
    Selected option or None if no suitable option is found
    """
    if options is None or options.empty:
        return None
    
    # Create a copy to avoid SettingWithCopyWarning
    options = options.copy()
    
    # Sort by absolute distance from current price
    options['price_distance'] = abs(options['strike'] - current_price)
    options = options.sort_values('price_distance')
    
    # Take the closest 3 strikes to the current price
    closest_options = options.head(3)
    
    # If gamma column exists, prioritize by gamma
    if 'gamma' in closest_options.columns:
        # Check for valid gamma values
        valid_gamma = closest_options[~closest_options['gamma'].isna()]
        if not valid_gamma.empty:
            # Sort by gamma in descending order
            valid_gamma = valid_gamma.sort_values('gamma', ascending=False)
            return valid_gamma.iloc[0]
    
    # If no gamma data or all gamma values are NaN, pick the option closest to current price
    return closest_options.iloc[0]

def get_option_price(option):
    """Get the current price of an option"""
    if pd.isna(option['lastPrice']) or option['lastPrice'] == 0:
        # Use bid-ask midpoint if last price is not available
        if not pd.isna(option['bid']) and not pd.isna(option['ask']):
            return float((option['bid'] + option['ask']) / 2)
        else:
            return None
    return float(option['lastPrice'])

def run_real_time_simulation(ticker, hull_period=20, interval_minutes=1, hold_hours=4, price_target_pct=150, max_iterations=1440, initial_balance=10000.0):
    """
    Run a real-time simulation of the updated Hull MA options trading strategy
    
    Parameters:
    ticker: Stock ticker symbol
    hull_period: Period for Hull MA calculation
    interval_minutes: Time interval between checks in minutes
    hold_hours: Maximum number of hours to hold an option
    price_target_pct: Price target as percentage of entry price (e.g., 150 = 150%)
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
        'timestamp', 'stock_price', 'hma', 'signal', 'action', 
        'call_strike', 'put_strike', 'expiry', 
        'call_entry_price', 'put_entry_price',
        'current_call_price', 'current_put_price', 
        'call_profit', 'put_profit', 'total_profit', 
        'balance', 'hours_held'
    ]
    results = pd.DataFrame(columns=columns)
    
    # Initialize trading variables
    have_position = False
    call_entry_price = 0.0
    put_entry_price = 0.0
    balance = initial_balance
    entry_time = None
    call_option_info = None
    put_option_info = None
    trade_count = 0
    
    # Add debug variables
    last_signal_time = None
    consecutive_holds = 0
    
    print(f"Starting real-time simulation for {ticker}")
    print(f"Checking every {interval_minutes} minutes, max {max_iterations} iterations")
    print(f"Initial balance: ${balance:.2f}")
    print(f"Hold time: {hold_hours} hours, Price target: {price_target_pct}%")
    
    for iteration in range(1, max_iterations + 1):
        timestamp = datetime.now()
        print(f"\nIteration {iteration} - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get the latest stock data
        # Use a longer period and smaller interval to ensure catching crossovers
        data = get_latest_data(ticker, period="5d", interval="1m")
        
        if data is None:
            print("No data available, skipping iteration")
            time.sleep(60)  # Wait a minute and try again
            continue
            
        # Print data statistics to help diagnose issues
        print(f"Data points: {len(data)}")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        
        # Verify we have enough data for HMA calculation
        if len(data) < hull_period + 10:
            print(f"WARNING: Only {len(data)} data points available. Need at least {hull_period + 10} for reliable HMA calculation.")
            # Continue anyway as we've improved the get_hull_ma_signal function to handle fewer points
        
        current_stock_price = float(data['Close'].iloc[-1])
        print(f"Current stock price: ${current_stock_price:.2f}")
        
        # Initialize values for this iteration
        hma_value = None
        signal = "HOLD"
        action = "HOLD"
        call_strike = None
        put_strike = None
        expiry = None
        current_call_price = None
        current_put_price = None
        call_profit = 0.0
        put_profit = 0.0
        total_profit = 0.0
        hours_held = 0
        
        # Calculate Hull MA signal
        signal, hma_value = get_hull_ma_signal(data, hull_period)
        
        # Debug info about signal
        if signal == "HOLD":
            consecutive_holds += 1
            print(f"Consecutive HOLD signals: {consecutive_holds}")
        else:
            consecutive_holds = 0
            last_signal_time = timestamp
            print(f"Signal generated: {signal}")
        
        # Make sure hma_value is a scalar before formatting
        if hma_value is not None:
            print(f"Hull MA: ${hma_value:.2f}, Signal: {signal}")
        else:
            print(f"Hull MA: N/A, Signal: {signal}")
        
        # Get updated option chains
        calls, puts, stock_price, current_expiry = get_nearest_expiring_options(ticker)
        
        # If we have a position, check if we should close it
        if have_position:
            # Calculate how long we've been holding the position
            hours_held = (timestamp - entry_time).total_seconds() / 3600
            print(f"Currently holding position for {hours_held:.2f} hours")
            
            current_call_price = None
            current_put_price = None
            
            # Find our call option in the updated options chain
            if calls is not None and not calls.empty and call_option_info is not None:
                call_option_row = calls[calls['strike'] == call_option_info['strike']]
                if not call_option_row.empty:
                    current_call_price = get_option_price(call_option_row.iloc[0])
                    if current_call_price is not None:
                        print(f"Current call option price: ${current_call_price:.2f}, Entry price: ${call_entry_price:.2f}")
                        call_price_pct = (current_call_price / call_entry_price) * 100
                        print(f"Call price: {call_price_pct:.2f}% of entry")
            
            # Find our put option in the updated options chain
            if puts is not None and not puts.empty and put_option_info is not None:
                put_option_row = puts[puts['strike'] == put_option_info['strike']]
                if not put_option_row.empty:
                    current_put_price = get_option_price(put_option_row.iloc[0])
                    if current_put_price is not None:
                        print(f"Current put option price: ${current_put_price:.2f}, Entry price: ${put_entry_price:.2f}")
                        put_price_pct = (current_put_price / put_entry_price) * 100
                        print(f"Put price: {put_price_pct:.2f}% of entry")
            
            # Define exit conditions
            call_target_met = False
            put_target_met = False
            time_target_met = hours_held >= hold_hours
            
            if current_call_price is not None and call_entry_price > 0:
                call_target_met = (current_call_price / call_entry_price) * 100 >= price_target_pct
            
            if current_put_price is not None and put_entry_price > 0:
                put_target_met = (current_put_price / put_entry_price) * 100 >= price_target_pct
            
            # Handle the case where one option reaches target price
            if call_target_met and current_call_price is not None and call_entry_price > 0:
                # Only sell the call option that hit the target
                action = "CLOSE CALL (TARGET MET)"
                call_profit = (current_call_price - call_entry_price) * 100
                
                # Add call profit back to balance
                balance += current_call_price * 100
                
                print(f"{action}: Call profit=${call_profit:.2f}")
                print(f"New balance=${balance:.2f}")
                
                # Record the action
                record_row = {
                    'timestamp': timestamp,
                    'stock_price': round(current_stock_price, 2),
                    'hma': None if hma_value is None else round(hma_value, 2),
                    'signal': signal,
                    'action': action,
                    'call_strike': round(call_option_info['strike'], 2),
                    'put_strike': round(put_option_info['strike'], 2),
                    'expiry': call_option_info['expiry'],
                    'call_entry_price': round(call_entry_price, 2),
                    'put_entry_price': round(put_entry_price, 2),
                    'current_call_price': round(current_call_price, 2),
                    'current_put_price': None if current_put_price is None else round(current_put_price, 2),
                    'call_profit': round(call_profit, 2),
                    'put_profit': 0.0,  # No put profit yet
                    'total_profit': round(call_profit, 2),
                    'balance': round(balance, 2),
                    'hours_held': round(hours_held, 2)
                }
                results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                
                # Update position state (keep only put option)
                call_entry_price = 0.0
                call_option_info = None
                
                # We're still holding the put option
                have_position = True
                
                # Save results
                results.to_csv(filename, index=False, float_format='%.2f')
                
            elif put_target_met and current_put_price is not None and put_entry_price > 0:
                # Only sell the put option that hit the target
                action = "CLOSE PUT (TARGET MET)"
                put_profit = (current_put_price - put_entry_price) * 100
                
                # Add put profit back to balance
                balance += current_put_price * 100
                
                print(f"{action}: Put profit=${put_profit:.2f}")
                print(f"New balance=${balance:.2f}")
                
                # Record the action
                record_row = {
                    'timestamp': timestamp,
                    'stock_price': round(current_stock_price, 2),
                    'hma': None if hma_value is None else round(hma_value, 2),
                    'signal': signal,
                    'action': action,
                    'call_strike': round(call_option_info['strike'], 2),
                    'put_strike': round(put_option_info['strike'], 2),
                    'expiry': call_option_info['expiry'],
                    'call_entry_price': round(call_entry_price, 2),
                    'put_entry_price': round(put_entry_price, 2),
                    'current_call_price': None if current_call_price is None else round(current_call_price, 2),
                    'current_put_price': round(current_put_price, 2),
                    'call_profit': 0.0,  # No call profit yet
                    'put_profit': round(put_profit, 2),
                    'total_profit': round(put_profit, 2),
                    'balance': round(balance, 2),
                    'hours_held': round(hours_held, 2)
                }
                results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                
                # Update position state (keep only call option)
                put_entry_price = 0.0
                put_option_info = None
                
                # We're still holding the call option
                have_position = True
                
                # Save results
                results.to_csv(filename, index=False, float_format='%.2f')
                
            # Time target met (and either no call option or no put option)
            elif time_target_met:
                # Calculate profits for each option (1 contract = 100 shares)
                if current_call_price is not None and call_entry_price > 0:
                    call_profit = (current_call_price - call_entry_price) * 100
                    # Add call profit back to balance
                    balance += current_call_price * 100
                
                if current_put_price is not None and put_entry_price > 0:
                    put_profit = (current_put_price - put_entry_price) * 100
                    # Add put profit back to balance
                    balance += current_put_price * 100
                
                total_profit = call_profit + put_profit
                
                action = "CLOSE (TIME LIMIT)"
                
                print(f"{action}: Call profit=${call_profit:.2f}, Put profit=${put_profit:.2f}, Total profit=${total_profit:.2f}")
                print(f"New balance=${balance:.2f}")
                
                # Record the close action
                record_row = {
                    'timestamp': timestamp,
                    'stock_price': round(current_stock_price, 2),
                    'hma': None if hma_value is None else round(hma_value, 2),
                    'signal': signal,
                    'action': action,
                    'call_strike': None if call_option_info is None else round(call_option_info['strike'], 2),
                    'put_strike': None if put_option_info is None else round(put_option_info['strike'], 2),
                    'expiry': None if call_option_info is None and put_option_info is None else 
                             (call_option_info['expiry'] if call_option_info is not None else put_option_info['expiry']),
                    'call_entry_price': 0.0 if call_entry_price == 0 else round(call_entry_price, 2),
                    'put_entry_price': 0.0 if put_entry_price == 0 else round(put_entry_price, 2),
                    'current_call_price': None if current_call_price is None else round(current_call_price, 2),
                    'current_put_price': None if current_put_price is None else round(current_put_price, 2),
                    'call_profit': round(call_profit, 2),
                    'put_profit': round(put_profit, 2),
                    'total_profit': round(total_profit, 2),
                    'balance': round(balance, 2),
                    'hours_held': round(hours_held, 2)
                }
                results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                
                # Reset position
                have_position = False
                call_entry_price = 0.0
                put_entry_price = 0.0
                entry_time = None
                call_option_info = None
                put_option_info = None
                trade_count += 1
                
                # Save results immediately after a trade
                results.to_csv(filename, index=False, float_format='%.2f')
                
        # If we don't have a position, check for signals to open one
        elif not have_position and signal in ["BUY", "SELL"]:
            # For both BUY and SELL signals, we'll establish a straddle (both call and put)
            if calls is not None and not calls.empty and puts is not None and not puts.empty:
                # Select options with high gamma near the current price
                selected_call = select_high_gamma_option(calls, stock_price)
                selected_put = select_high_gamma_option(puts, stock_price)
                
                if selected_call is not None and selected_put is not None:
                    call_price = get_option_price(selected_call)
                    put_price = get_option_price(selected_put)
                    
                    if call_price is not None and put_price is not None and call_price > 0 and put_price > 0:
                        # Check if we have enough balance for both options
                        total_cost = (call_price + put_price) * 100
                        
                        if balance >= total_cost:
                            # Buy both options (straddle)
                            call_entry_price = call_price
                            put_entry_price = put_price
                            entry_time = timestamp
                            have_position = True
                            
                            # Make sure strikes are scalars
                            call_strike_val = float(selected_call['strike'])
                            put_strike_val = float(selected_put['strike'])
                            
                            call_option_info = {
                                'strike': call_strike_val,
                                'expiry': current_expiry,
                                'symbol': selected_call['contractSymbol']
                            }
                            
                            put_option_info = {
                                'strike': put_strike_val,
                                'expiry': current_expiry,
                                'symbol': selected_put['contractSymbol']
                            }
                            
                            action = f"BUY STRADDLE (SIGNAL: {signal})"
                            call_strike = call_strike_val
                            put_strike = put_strike_val
                            expiry = current_expiry
                            current_call_price = call_price
                            current_put_price = put_price
                            
                            # Deduct the option prices from balance
                            balance -= total_cost
                            
                            print(f"{action}")
                            print(f"CALL: Strike=${call_strike:.2f}, Price=${call_price:.2f}")
                            print(f"PUT: Strike=${put_strike:.2f}, Price=${put_price:.2f}")
                            print(f"Total cost=${total_cost:.2f}, New balance=${balance:.2f}")
                            
                            # Record this new trade
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'signal': signal,
                                'action': action,
                                'call_strike': round(call_strike, 2),
                                'put_strike': round(put_strike, 2),
                                'expiry': expiry,
                                'call_entry_price': round(call_entry_price, 2),
                                'put_entry_price': round(put_entry_price, 2),
                                'current_call_price': round(current_call_price, 2),
                                'current_put_price': round(current_put_price, 2),
                                'call_profit': 0.0,
                                'put_profit': 0.0,
                                'total_profit': 0.0,
                                'balance': round(balance, 2),
                                'hours_held': 0.0
                            }
                            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                            
                            # Save results immediately after a trade
                            results.to_csv(filename, index=False, float_format='%.2f')
        
        # If no action was taken this iteration, record the current state
        if action == "HOLD":
            record_row = {
                'timestamp': timestamp,
                'stock_price': round(current_stock_price, 2),
                'hma': None if hma_value is None else round(hma_value, 2),
                'signal': signal,
                'action': action,
                'call_strike': None if not have_position or call_option_info is None else round(call_option_info['strike'], 2),
                'put_strike': None if not have_position or put_option_info is None else round(put_option_info['strike'], 2),
                'expiry': None if not have_position or (call_option_info is None and put_option_info is None) else 
                         (call_option_info['expiry'] if call_option_info is not None else put_option_info['expiry']),
                'call_entry_price': 0.0 if not have_position or call_entry_price == 0 else round(call_entry_price, 2),
                'put_entry_price': 0.0 if not have_position or put_entry_price == 0 else round(put_entry_price, 2),
                'current_call_price': None if current_call_price is None else round(current_call_price, 2),
                'current_put_price': None if current_put_price is None else round(current_put_price, 2),
                'call_profit': 0.0,
                'put_profit': 0.0,
                'total_profit': 0.0,
                'balance': round(balance, 2),
                'hours_held': 0.0 if not have_position else round(hours_held, 2)
            }
            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
            
            # Save results every few iterations
            if iteration % 10 == 0:
                results.to_csv(filename, index=False, float_format='%.2f')
        
        # Print summary
        print(f"Current balance: ${balance:.2f}")
        print(f"Total trades: {trade_count}")
        print(f"Current position: {'Straddle' if have_position and call_option_info is not None and put_option_info is not None else 'Call only' if have_position and call_option_info is not None else 'Put only' if have_position and put_option_info is not None else 'None'}")
        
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
    
    return results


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
    buy_positions = results[results['action'].str.contains('BUY')]
    close_call = results[results['action'].str.contains('CLOSE CALL')]
    close_put = results[results['action'].str.contains('CLOSE PUT')]
    close_time = results[results['action'].str.contains('CLOSE \(TIME')]
    
    if not buy_positions.empty:
        plt.scatter(buy_positions['timestamp'], buy_positions['stock_price'], marker='^', color='purple', s=100, label='Buy Straddle')
    if not close_call.empty:
        plt.scatter(close_call['timestamp'], close_call['stock_price'], marker='x', color='green', s=100, label='Close Call')
    if not close_put.empty:
        plt.scatter(close_put['timestamp'], close_put['stock_price'], marker='x', color='red', s=100, label='Close Put')
    if not close_time.empty:
        plt.scatter(close_time['timestamp'], close_time['stock_price'], marker='X', color='black', s=100, label='Time Limit')
    
    plt.title(f"{ticker} - Hull MA ({hull_period}) Straddle Options Strategy")
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot option prices
    plt.subplot(3, 1, 2)
    
    # Plot call option prices
    call_mask = ~results['current_call_price'].isna()
    if call_mask.any():
        plt.plot(results['timestamp'][call_mask], results['current_call_price'][call_mask], label='Call Price', color='green')
    
    # Plot put option prices
    put_mask = ~results['current_put_price'].isna()
    if put_mask.any():
        plt.plot(results['timestamp'][put_mask], results['current_put_price'][put_mask], label='Put Price', color='red')
    
    # Plot entry points
    entries = results[results['action'].str.contains('BUY')]
    if not entries.empty:
        if 'call_entry_price' in entries.columns:
            valid_entries = entries[entries['call_entry_price'] > 0]
            if not valid_entries.empty:
                plt.scatter(valid_entries['timestamp'], valid_entries['call_entry_price'], marker='o', color='green', s=80, label='Call Entry')
        if 'put_entry_price' in entries.columns:
            valid_entries = entries[entries['put_entry_price'] > 0]
            if not valid_entries.empty:
                plt.scatter(valid_entries['timestamp'], valid_entries['put_entry_price'], marker='o', color='red', s=80, label='Put Entry')
    
    # Plot exit points for calls
    if not close_call.empty:
        valid_exits = close_call[~close_call['current_call_price'].isna()]
        if not valid_exits.empty:
            plt.scatter(valid_exits['timestamp'], valid_exits['current_call_price'], marker='X', color='green', s=80, label='Call Exit')
    
    # Plot exit points for puts
    if not close_put.empty:
        valid_exits = close_put[~close_put['current_put_price'].isna()]
        if not valid_exits.empty:
            plt.scatter(valid_exits['timestamp'], valid_exits['current_put_price'], marker='X', color='red', s=80, label='Put Exit')
    
    # Plot time limit exits
    if not close_time.empty:
        valid_call_exits = close_time[~close_time['current_call_price'].isna()]
        valid_put_exits = close_time[~close_time['current_put_price'].isna()]
        
        if not valid_call_exits.empty:
            plt.scatter(valid_call_exits['timestamp'], valid_call_exits['current_call_price'], marker='X', color='black', s=80, label='Call Time Exit')
        
        if not valid_put_exits.empty:
            plt.scatter(valid_put_exits['timestamp'], valid_put_exits['current_put_price'], marker='X', color='black', s=80, label='Put Time Exit')
    
    plt.title('Option Prices')
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot account balance
    plt.subplot(3, 1, 3)
    plt.plot(results['timestamp'], results['balance'], label='Account Balance', color='blue')
    
    # Mark trades on the balance chart
    if not buy_positions.empty:
        plt.scatter(buy_positions['timestamp'], buy_positions['balance'], marker='v', color='purple', s=80, label='Buy Straddle')
    if not close_call.empty:
        plt.scatter(close_call['timestamp'], close_call['balance'], marker='^', color='green', s=80, label='Close Call')
    if not close_put.empty:
        plt.scatter(close_put['timestamp'], close_put['balance'], marker='^', color='red', s=80, label='Close Put')
    if not close_time.empty:
        plt.scatter(close_time['timestamp'], close_time['balance'], marker='^', color='black', s=80, label='Time Limit')
    
    plt.title('Account Balance')
    plt.xlabel('Time')
    plt.ylabel('Balance ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{output_dir}/{ticker}_hullma_options_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {plot_filename}")


if __name__ == "__main__":
    # Get user input for simulation parameters
    print("===== Hull MA Options Straddle Trading Simulator =====")
    ticker = input("Enter ticker symbol (default: SPY): ").strip().upper() or "SPY"
    hull_period_str = input("Enter Hull MA period (default: 20): ").strip() or "20"
    interval_minutes_str = input("Enter check interval in minutes (default: 1): ").strip() or "1"  # Changed default to 1
    hold_hours_str = input("Enter maximum holding time in hours (default: 4): ").strip() or "4"
    price_target_str = input("Enter price target percentage (default: 150): ").strip() or "150"
    max_iterations_str = input("Enter maximum iterations to run (default: 1440): ").strip() or "1440"  # Default to 24 hours of 1-min checks
    
    try:
        hull_period = int(hull_period_str)
        interval_minutes = int(interval_minutes_str)
        hold_hours = int(hold_hours_str)
        price_target_pct = int(price_target_str)
        max_iterations = int(max_iterations_str)
        
        # Run the simulation
        results = run_real_time_simulation(
            ticker=ticker,
            hull_period=hull_period,
            interval_minutes=interval_minutes,
            hold_hours=hold_hours,
            price_target_pct=price_target_pct,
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


def get_nearest_expiring_options(ticker, num_strikes=3):
    """Get option contracts with strikes near the current stock price, expiring today or tomorrow"""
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
        
        # Find the expiration date closest to today or tomorrow
        today = datetime.now().date()
        tomorrow = today + timedelta(days=1)
        
        # Convert all expirations to datetime objects for comparison
        expiry_dates = [datetime.strptime(exp, '%Y-%m-%d').date() for exp in expirations]
        
        # Filter for dates that are today or tomorrow
        valid_expiry_indices = [i for i, date in enumerate(expiry_dates) 
                               if date == today or date == tomorrow]
        
        # If no expirations for today or tomorrow, get the closest one
        if not valid_expiry_indices:
            closest_expiry_idx = min(range(len(expiry_dates)), 
                                     key=lambda i: abs((expiry_dates[i] - today).days))
            selected_expiry = expirations[closest_expiry_idx]
            print(f"No options expiring today or tomorrow. Selected closest date: {selected_expiry}")
        else:
            # Get the closest expiration (today preferred over tomorrow)
            closest_expiry_idx = min(valid_expiry_indices, 
                                    key=lambda i: abs((expiry_dates[i] - today).days))
            selected_expiry = expirations[closest_expiry_idx]
            print(f"Selected expiration date: {selected_expiry}")
        
        # Get option chain for this expiration
        options = stock.option_chain(selected_expiry)
        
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
        
        return nearby_calls, nearby_puts, current_price, selected_expiry
    
    except Exception as e:
        print(f"Error getting options for {ticker}: {e}")
        return None, None, 0, None


def select_high_gamma_option(options, current_price):
    """
    Select the option with highest gamma near the current stock price
    
    Parameters:
    options: DataFrame with option data
    current_price: Current stock price
    
    Returns:
    Selected option or None if no suitable option is found
    """
    if options is None or options.empty:
        return None
    
    # Create a copy to avoid SettingWithCopyWarning
    options = options.copy()
    
    # Sort by absolute distance from current price
    options['price_distance'] = abs(options['strike'] - current_price)
    options = options.sort_values('price_distance')
    
    # Take the closest 3 strikes to the current price
    closest_options = options.head(3)
    
    # If gamma column exists, prioritize by gamma
    if 'gamma' in closest_options.columns:
        # Check for valid gamma values
        valid_gamma = closest_options[~closest_options['gamma'].isna()]
        if not valid_gamma.empty:
            # Sort by gamma in descending order
            valid_gamma = valid_gamma.sort_values('gamma', ascending=False)
            return valid_gamma.iloc[0]
    
    # If no gamma data or all gamma values are NaN, pick the option closest to current price
    return closest_options.iloc[0]


def get_option_price(option):
    """Get the current price of an option"""
    if pd.isna(option['lastPrice']) or option['lastPrice'] == 0:
        # Use bid-ask midpoint if last price is not available
        if not pd.isna(option['bid']) and not pd.isna(option['ask']):
            return float((option['bid'] + option['ask']) / 2)
        else:
            return None
    return float(option['lastPrice'])


def run_real_time_simulation(ticker, hull_period=20, interval_minutes=5, hold_hours=4, price_target_pct=150, max_iterations=100, initial_balance=10000.0):
    """
    Run a real-time simulation of the updated Hull MA options trading strategy
    
    Parameters:
    ticker: Stock ticker symbol
    hull_period: Period for Hull MA calculation
    interval_minutes: Time interval between checks in minutes
    hold_hours: Maximum number of hours to hold an option
    price_target_pct: Price target as percentage of entry price (e.g., 150 = 150%)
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
        'timestamp', 'stock_price', 'hma', 'signal', 'action', 
        'call_strike', 'put_strike', 'expiry', 
        'call_entry_price', 'put_entry_price',
        'current_call_price', 'current_put_price', 
        'call_profit', 'put_profit', 'total_profit', 
        'balance', 'hours_held'
    ]
    results = pd.DataFrame(columns=columns)
    
    # Initialize trading variables
    have_position = False
    call_entry_price = 0.0
    put_entry_price = 0.0
    balance = initial_balance
    entry_time = None
    call_option_info = None
    put_option_info = None
    trade_count = 0
    
    print(f"Starting real-time simulation for {ticker}")
    print(f"Checking every {interval_minutes} minutes, max {max_iterations} iterations")
    print(f"Initial balance: ${balance:.2f}")
    print(f"Hold time: {hold_hours} hours, Price target: {price_target_pct}%")
    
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
        call_strike = None
        put_strike = None
        expiry = None
        current_call_price = None
        current_put_price = None
        call_profit = 0.0
        put_profit = 0.0
        total_profit = 0.0
        hours_held = 0
        
        # Calculate Hull MA signal
        signal, hma_value = get_hull_ma_signal(data, hull_period)
        
        # Make sure hma_value is a scalar before formatting
        if hma_value is not None:
            print(f"Hull MA: ${hma_value:.2f}, Signal: {signal}")
        else:
            print(f"Hull MA: N/A, Signal: {signal}")
        
        # Get updated option chains
        calls, puts, stock_price, current_expiry = get_nearest_expiring_options(ticker)
        
        # If we have a position, check if we should close it
        if have_position:
            # Calculate how long we've been holding the position
            hours_held = (timestamp - entry_time).total_seconds() / 3600
            print(f"Currently holding straddle position for {hours_held:.2f} hours")
            
            current_call_price = None
            current_put_price = None
            
            # Find our call option in the updated options chain
            if calls is not None and not calls.empty and call_option_info is not None:
                call_option_row = calls[calls['strike'] == call_option_info['strike']]
                if not call_option_row.empty:
                    current_call_price = get_option_price(call_option_row.iloc[0])
                    if current_call_price is not None:
                        print(f"Current call option price: ${current_call_price:.2f}, Entry price: ${call_entry_price:.2f}")
                        call_price_pct = (current_call_price / call_entry_price) * 100
                        print(f"Call price: {call_price_pct:.2f}% of entry")
            
            # Find our put option in the updated options chain
            if puts is not None and not puts.empty and put_option_info is not None:
                put_option_row = puts[puts['strike'] == put_option_info['strike']]
                if not put_option_row.empty:
                    current_put_price = get_option_price(put_option_row.iloc[0])
                    if current_put_price is not None:
                        print(f"Current put option price: ${current_put_price:.2f}, Entry price: ${put_entry_price:.2f}")
                        put_price_pct = (current_put_price / put_entry_price) * 100
                        print(f"Put price: {put_price_pct:.2f}% of entry")
            
            # Define exit conditions
            call_target_met = False
            put_target_met = False
            time_target_met = hours_held >= hold_hours
            
            if current_call_price is not None:
                call_target_met = (current_call_price / call_entry_price) * 100 >= price_target_pct
            
            if current_put_price is not None:
                put_target_met = (current_put_price / put_entry_price) * 100 >= price_target_pct
            
            # Close position if any exit condition is met
            if call_target_met or put_target_met or time_target_met:
                # Calculate profits for each option (1 contract = 100 shares)
                if current_call_price is not None:
                    call_profit = (current_call_price - call_entry_price) * 100
                
                if current_put_price is not None:
                    put_profit = (current_put_price - put_entry_price) * 100
                
                total_profit = call_profit + put_profit
                
                # Add profits back to balance
                balance += (call_entry_price + put_entry_price) * 100 + total_profit
                
                # Determine reason for closing
                if call_target_met:
                    action = "CLOSE (CALL TARGET MET)"
                elif put_target_met:
                    action = "CLOSE (PUT TARGET MET)"
                else:
                    action = "CLOSE (TIME LIMIT)"
                
                print(f"{action}: Call profit=${call_profit:.2f}, Put profit=${put_profit:.2f}, Total profit=${total_profit:.2f}")
                print(f"New balance=${balance:.2f}")
                
                # Record the close action
                record_row = {
                    'timestamp': timestamp,
                    'stock_price': round(current_stock_price, 2),
                    'hma': None if hma_value is None else round(hma_value, 2),
                    'signal': signal,
                    'action': action,
                    'call_strike': round(call_option_info['strike'], 2),
                    'put_strike': round(put_option_info['strike'], 2),
                    'expiry': call_option_info['expiry'],
                    'call_entry_price': round(call_entry_price, 2),
                    'put_entry_price': round(put_entry_price, 2),
                    'current_call_price': None if current_call_price is None else round(current_call_price, 2),
                    'current_put_price': None if current_put_price is None else round(current_put_price, 2),
                    'call_profit': round(call_profit, 2),
                    'put_profit': round(put_profit, 2),
                    'total_profit': round(total_profit, 2),
                    'balance': round(balance, 2),
                    'hours_held': round(hours_held, 2)
                }
                results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                
                # Reset position
                have_position = False
                call_entry_price = 0.0
                put_entry_price = 0.0
                entry_time = None
                call_option_info = None
                put_option_info = None
                trade_count += 1
                
                # Save results immediately after a trade
                results.to_csv(filename, index=False, float_format='%.2f')
                
        # If we don't have a position, check for signals to open one
        elif not have_position and signal in ["BUY", "SELL"]:
            # For both BUY and SELL signals, we'll establish a straddle (both call and put)
            if calls is not None and not calls.empty and puts is not None and not puts.empty:
                # Select options with high gamma near the current price
                selected_call = select_high_gamma_option(calls, stock_price)
                selected_put = select_high_gamma_option(puts, stock_price)
                
                if selected_call is not None and selected_put is not None:
                    call_price = get_option_price(selected_call)
                    put_price = get_option_price(selected_put)
                    
                    if call_price is not None and put_price is not None and call_price > 0 and put_price > 0:
                        # Check if we have enough balance for both options
                        total_cost = (call_price + put_price) * 100
                        
                        if balance >= total_cost:
                            # Buy both options (straddle)
                            call_entry_price = call_price
                            put_entry_price = put_price
                            entry_time = timestamp
                            have_position = True
                            
                            # Make sure strikes are scalars
                            call_strike_val = float(selected_call['strike'])
                            put_strike_val = float(selected_put['strike'])
                            
                            call_option_info = {
                                'strike': call_strike_val,
                                'expiry': current_expiry,
                                'symbol': selected_call['contractSymbol']
                            }
                            
                            put_option_info = {
                                'strike': put_strike_val,
                                'expiry': current_expiry,
                                'symbol': selected_put['contractSymbol']
                            }
                            
                            action = f"BUY STRADDLE (SIGNAL: {signal})"
                            call_strike = call_strike_val
                            put_strike = put_strike_val
                            expiry = current_expiry
                            current_call_price = call_price
                            current_put_price = put_price
                            
                            # Deduct the option prices from balance
                            balance -= total_cost
                            
                            print(f"{action}")
                            print(f"CALL: Strike=${call_strike:.2f}, Price=${call_price:.2f}")
                            print(f"PUT: Strike=${put_strike:.2f}, Price=${put_price:.2f}")
                            print(f"Total cost=${total_cost:.2f}, New balance=${balance:.2f}")
                            
                            # Record this new trade
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'signal': signal,
                                'action': action,
                                'call_strike': round(call_strike, 2),
                                'put_strike': round(put_strike, 2),
                                'expiry': expiry,
                                'call_entry_price': round(call_entry_price, 2),
                                'put_entry_price': round(put_entry_price, 2),
                                'current_call_price': round(current_call_price, 2),
                                'current_put_price': round(current_put_price, 2),
                                'call_profit': 0.0,
                                'put_profit': 0.0,
                                'total_profit': 0.0,
                                'balance': round(balance, 2),
                                'hours_held': 0.0
                            }
                            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
                            
                            # Save results immediately after a trade
                            results.to_csv(filename, index=False, float_format='%.2f')
        
        # If no action was taken this iteration, record the current state
        if action == "HOLD":
            record_row = {
                'timestamp': timestamp,
                'stock_price': round(current_stock_price, 2),
                'hma': None if hma_value is None else round(hma_value, 2),
                'signal': signal,
                'action': action,
                'call_strike': None if not have_position else round(call_option_info['strike'], 2),
                'put_strike': None if not have_position else round(put_option_info['strike'], 2),
                'expiry': None if not have_position else call_option_info['expiry'],
                'call_entry_price': 0.0 if not have_position else round(call_entry_price, 2),
                'put_entry_price': 0.0 if not have_position else round(put_entry_price, 2),
                'current_call_price': None if current_call_price is None else round(current_call_price, 2),
                'current_put_price': None if current_put_price is None else round(current_put_price, 2),
                'call_profit': 0.0,
                'put_profit': 0.0,
                'total_profit': 0.0,
                'balance': round(balance, 2),
                'hours_held': 0.0 if not have_position else round(hours_held, 2)
            }
            results = pd.concat([results, pd.DataFrame([record_row])], ignore_index=True)
            
            # Save results after each iteration
            results.to_csv(filename, index=False, float_format='%.2f')
        
        # Print summary
        print(f"Current balance: ${balance:.2f}")
        print(f"Total trades: {trade_count}")
        print(f"Current position: {'Straddle' if have_position else 'None'}")
        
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
    
    return results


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
    buy_positions = results[results['action'].str.contains('BUY')]
    close_positions = results[results['action'].str.contains('CLOSE')]
    
    if not buy_positions.empty:
        plt.scatter(buy_positions['timestamp'], buy_positions['stock_price'], marker='^', color='purple', s=100, label='Buy Straddle')
    if not close_positions.empty:
        plt.scatter(close_positions['timestamp'], close_positions['stock_price'], marker='X', color='black', s=100, label='Close Position')
    
    plt.title(f"{ticker} - Hull MA ({hull_period}) Straddle Options Strategy")
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot option prices
    plt.subplot(3, 1, 2)
    
    # Plot call option prices
    call_mask = ~results['current_call_price'].isna()
    if call_mask.any():
        plt.plot(results['timestamp'][call_mask], results['current_call_price'][call_mask], label='Call Price', color='green')
    
    # Plot put option prices
    put_mask = ~results['current_put_price'].isna()
    if put_mask.any():
        plt.plot(results['timestamp'][put_mask], results['current_put_price'][put_mask], label='Put Price', color='red')
    
    # Plot entry points
    entries = results[results['action'].str.contains('BUY')]
    if not entries.empty:
        if 'call_entry_price' in entries.columns:
            plt.scatter(entries['timestamp'], entries['call_entry_price'], marker='o', color='green', s=80, label='Call Entry')
        if 'put_entry_price' in entries.columns:
            plt.scatter(entries['timestamp'], entries['put_entry_price'], marker='o', color='red', s=80, label='Put Entry')
    
    # Plot exit points
    exits = results[results['action'].str.contains('CLOSE')]
    if not exits.empty:
        if 'current_call_price' in exits.columns:
            valid_exits = exits[~exits['current_call_price'].isna()]
            if not valid_exits.empty:
                plt.scatter(valid_exits['timestamp'], valid_exits['current_call_price'], marker='X', color='green', s=80, label='Call Exit')
        if 'current_put_price' in exits.columns:
            valid_exits = exits[~exits['current_put_price'].isna()]
            if not valid_exits.empty:
                plt.scatter(valid_exits['timestamp'], valid_exits['current_put_price'], marker='X', color='red', s=80, label='Put Exit')
    
    plt.title('Option Prices')
    plt.xlabel('Time')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot account balance
    plt.subplot(3, 1, 3)
    plt.plot(results['timestamp'], results['balance'], label='Account Balance', color='green')
    
    # Mark trades on the balance chart
    if not buy_positions.empty:
        plt.scatter(buy_positions['timestamp'], buy_positions['balance'], marker='v', color='blue', s=80, label='Buy Straddle')
    if not close_positions.empty:
        plt.scatter(close_positions['timestamp'], close_positions['balance'], marker='^', color='purple', s=80, label='Close Position')
    
    plt.title('Account Balance')
    plt.xlabel('Time')
    plt.ylabel('Balance ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    plot_filename = f"{output_dir}/{ticker}_hullma_options_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved to {plot_filename}")


if __name__ == "__main__":
    # Get user input for simulation parameters
    print("===== Hull MA Options Straddle Trading Simulator =====")
    ticker = input("Enter ticker symbol (default: SPY): ").strip().upper() or "SPY"
    hull_period_str = input("Enter Hull MA period (default: 20): ").strip() or "20"
    interval_minutes_str = input("Enter check interval in minutes (default: 5): ").strip() or "5"
    hold_hours_str = input("Enter maximum holding time in hours (default: 4): ").strip() or "4"
    price_target_str = input("Enter price target percentage (default: 150): ").strip() or "150"
    max_iterations_str = input("Enter maximum iterations to run (default: 100): ").strip() or "100"
    
    try:
        hull_period = int(hull_period_str)
        interval_minutes = int(interval_minutes_str)
        hold_hours = int(hold_hours_str)
        price_target_pct = int(price_target_str)
        max_iterations = int(max_iterations_str)
        
        # Run the simulation
        results = run_real_time_simulation(
            ticker=ticker,
            hull_period=hull_period,
            interval_minutes=interval_minutes,
            hold_hours=hold_hours,
            price_target_pct=price_target_pct,
            max_iterations=max_iterations
        )
        
    except ValueError as e:
        print(f"Error with input parameters: {e}")
    except Exception as e:
        print(f"Error running simulation: {e}")


'''