import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from datetime import datetime, timedelta
import pytz  # For timezone handling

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


def get_price_change_signal(data, price_threshold_percent=1.0):
    """
    Calculate signal based on price movement relative to previous day's close or intraday high/low
    - SELL signal when price goes up by more than threshold% from previous day's close or today's low
    - BUY signal when price goes down by more than threshold% from previous day's close or today's high
    - Only applies during the last hour of trading (after 3:00 PM EST)
    
    Returns:
    signal: 'BUY', 'SELL', or 'HOLD'
    info: Dictionary with price change information
    """
    if data is None or len(data) < 2:
        return "HOLD", None
    
    # Check if we're in the last hour of trading (after 3:00 PM EST)
    eastern = pytz.timezone('US/Eastern')
    now = datetime.now(eastern)
    market_hour = now.hour
    
    # Only apply this strategy in the last hour of trading (after 3:00 PM EST)
    if market_hour > 15:  # Before 3:00 PM EST
        return "HOLD", {"reason": "Not in last trading hour"}
    
    # Get current price
    current_price = float(data['Close'].iloc[-1])
    
    # Get previous day's close
    # For this, we need daily data
    try:
        daily_data = yf.download(data.index.name, period="2d", interval="1d", progress=False)
        if daily_data.empty or len(daily_data) < 2:
            # If we can't get daily data, use yesterday's close from our dataset if available
            prev_day_close = None
        else:
            prev_day_close = float(daily_data['Close'].iloc[-2])
    except Exception as e:
        print(f"Error getting daily data: {e}")
        prev_day_close = None
    
    # Get today's high and low
    today_high = float(data['High'].max())
    today_low = float(data['Low'].min())
    
    # Calculate price changes
    changes = {}
    
    if prev_day_close is not None:
        changes['from_prev_close'] = (current_price - prev_day_close) / prev_day_close * 100
    
    changes['from_today_low'] = (current_price - today_low) / today_low * 100
    changes['from_today_high'] = (current_price - today_high) / today_high * 100
    
    # Determine signal based on price changes
    info = {
        "current_price": current_price,
        "prev_day_close": prev_day_close,
        "today_high": today_high,
        "today_low": today_low,
        "changes": changes
    }
    
    # Check for SELL signal (price went up by threshold%)
    if (prev_day_close is not None and changes['from_prev_close'] >= price_threshold_percent) or \
       (changes['from_today_low'] >= price_threshold_percent):
        return "SELL", info
    
    # Check for BUY signal (price went down by threshold%)
    elif (prev_day_close is not None and changes['from_prev_close'] <= -price_threshold_percent) or \
         (changes['from_today_high'] <= -price_threshold_percent):
        return "BUY", info
    
    # No significant price change
    else:
        return "HOLD", info


def combine_signals(hull_signal, price_change_signal):
    """
    Combine signals from Hull MA and price change methods
    - If signals conflict, return HOLD
    - If one is HOLD, use the other signal
    - Otherwise, use the common signal
    """
    if hull_signal == price_change_signal:
        return hull_signal
    elif hull_signal == "HOLD":
        return price_change_signal
    elif price_change_signal == "HOLD":
        return hull_signal
    else:
        # Signals conflict (one BUY, one SELL)
        return "HOLD"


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


def run_real_time_simulation(ticker, hull_period=20, interval_minutes=5, max_holding_periods=20, max_iterations=100, initial_balance=10000.0, price_threshold_percent=1.0):
    """
    Run a real-time simulation of the improved Hull MA options trading strategy
    with added price change signal
    
    Parameters:
    ticker: Stock ticker symbol
    hull_period: Period for Hull MA calculation
    interval_minutes: Time interval between checks in minutes
    max_holding_periods: Maximum number of periods to hold an option
    max_iterations: Maximum number of iterations to run
    initial_balance: Initial account balance
    price_threshold_percent: Threshold for price change signal (default 1.0%)
    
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
        'timestamp', 'stock_price', 'hma', 'hull_signal', 'price_signal', 'combined_signal', 
        'action', 'position', 'option_type', 'option_strike', 'option_expiry', 
        'entry_price', 'current_price', 'highest_price', 'lowest_price', 
        'profit', 'balance', 'periods_held'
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
    print(f"Price change threshold: {price_threshold_percent}%")
    
    for iteration in range(1, max_iterations + 1):
        timestamp = datetime.now()
        print(f"\nIteration {iteration} - {timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Get the latest stock data
        data = get_latest_data(ticker, period="5d", interval=f"{max(1, interval_minutes)}m")
        
        if data is None:
            print("No data available, skipping iteration")
            time.sleep(60)  # Wait a minute and try again
            continue
        
        # Set the ticker name in the data index for reference when getting daily data
        data.index.name = ticker
        
        current_stock_price = float(data['Close'].iloc[-1])
        print(f"Current stock price: ${current_stock_price:.2f}")
        
        # Initialize values for this iteration
        hma_value = None
        hull_signal = "HOLD"
        price_signal = "HOLD"
        combined_signal = "HOLD"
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
        hull_signal, hma_value = get_hull_ma_signal(data, hull_period)
        
        # Calculate price change signal
        price_signal, price_info = get_price_change_signal(data, price_threshold_percent)
        
        # Combine signals
        combined_signal = combine_signals(hull_signal, price_signal)
        
        # Make sure hma_value is a scalar before formatting
        if hma_value is not None:
            if isinstance(hma_value, (pd.Series, np.ndarray)):
                hma_value = float(hma_value)  # Convert to float if it's a Series or array
            print(f"Hull MA: ${hma_value:.2f}, Hull Signal: {hull_signal}")
        else:
            print(f"Hull MA: N/A, Hull Signal: {hull_signal}")
            
        # Print price signal info
        if price_info is not None and "reason" in price_info:
            print(f"Price Signal: {price_signal} - {price_info['reason']}")
        elif price_info is not None:
            print(f"Price Signal: {price_signal}")
            if "changes" in price_info:
                for change_type, value in price_info["changes"].items():
                    print(f"  {change_type}: {value:.2f}%")
        else:
            print(f"Price Signal: {price_signal}")
            
        print(f"Combined Signal: {combined_signal}")
        # Show current balance and position info
        print(f"Current Balance: ${balance:.2f}")
        if position == 0:
            print("Position: No open position")
        else:
            pos_type = "Call" if position == 1 else "Put"
            print(f"Position: Holding a {pos_type} option - Strike: ${option_info['strike']}, Entry Price: ${entry_price:.2f}, Periods Held: {periods_held}")

        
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
                        price_drop = (entry_price - current_option_price) / entry_price if entry_price > 0 else 0
                        high_drop = (highest_price - current_option_price) / highest_price if highest_price > 0 else 0
                        
                        # Close on signals: big price drop, drop from high, max hold time, or bearish signal
                        exit_condition = (price_drop >= 0.1 or 
                                          high_drop >= 0.2 or 
                                          periods_held >= max_holding_periods or
                                          combined_signal == "SELL")  # Close on bearish signal
                        
                        if exit_condition:
                            # Calculate profit (1 contract = 100 shares)
                            profit = (current_option_price - entry_price) * 100
                            balance += entry_price * 100 + profit  # Add back initial investment + profit
                            
                            # Determine reason for closing
                            if price_drop >= 0.1:
                                action = "CLOSE (PRICE DROP)"
                            elif high_drop >= 0.2:
                                action = "CLOSE (HIGH DROP)"
                            elif combined_signal == "SELL":
                                action = "CLOSE (BEARISH SIGNAL)"
                            else:
                                action = "CLOSE (MAX PERIODS)"
                                
                            print(f"{action}: Profit=${profit:.2f}, New balance=${balance:.2f}")
                            
                            # Record the close action before resetting position
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'hull_signal': hull_signal,
                                'price_signal': price_signal,
                                'combined_signal': combined_signal,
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
                        price_drop = (entry_price - current_option_price) / entry_price if entry_price > 0 else 0
                        low_rise = (current_option_price - lowest_price) / lowest_price if lowest_price > 0 else 0
                        
                        # Close on signals: big price drop, rise from low, max hold time, or bullish signal
                        exit_condition = (price_drop >= 0.1 or 
                                          low_rise >= 0.2 or 
                                          periods_held >= max_holding_periods or
                                          combined_signal == "BUY")  # Close on bullish signal
                        
                        if exit_condition:
                            # Calculate profit (1 contract = 100 shares)
                            profit = (current_option_price - entry_price) * 100
                            balance += entry_price * 100 + profit  # Add back initial investment + profit
                            
                            # Determine reason for closing
                            if price_drop >= 0.1:
                                action = "CLOSE (PRICE DROP)"
                            elif low_rise >= 0.2:
                                action = "CLOSE (LOW RISE)"
                            elif combined_signal == "BUY":
                                action = "CLOSE (BULLISH SIGNAL)"
                            else:
                                action = "CLOSE (MAX PERIODS)"
                                
                            print(f"{action}: Profit=${profit:.2f}, New balance=${balance:.2f}")
                            
                            # Record the close action before resetting position
                            record_row = {
                                'timestamp': timestamp,
                                'stock_price': round(current_stock_price, 2),
                                'hma': None if hma_value is None else round(hma_value, 2),
                                'hull_signal': hull_signal,
                                'price_signal': price_signal,
                                'combined_signal': combined_signal,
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
        time.sleep(60)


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
    hold_periods_str = input("Enter maximum holding periods (default: 20): ").strip() or "20"
    price_target_str = input("Enter price target percentage (default: 150): ").strip() or "150"
    max_iterations_str = input("Enter maximum iterations to run (default: 1440): ").strip() or "1440"  # Default to 24 hours of 1-min checks
    
    try:
        hull_period = int(hull_period_str)
        interval_minutes = int(interval_minutes_str)
        hold_periods = int(hold_periods_str)
        price_target_pct = int(price_target_str)
        max_iterations = int(max_iterations_str)
        
        # Run the simulation
        results = run_real_time_simulation(
            ticker=ticker,
            hull_period=hull_period,
            interval_minutes=interval_minutes,
            max_holding_periods=hold_periods,
            price_threshold_percent=price_target_pct,
            max_iterations=max_iterations
        )
        
    except ValueError as e:
        print(f"Error with input parameters: {e}")
    except Exception as e:
        print(f"Error running simulation: {e}")
