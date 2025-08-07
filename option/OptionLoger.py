import yfinance as yf
import pandas as pd
import numpy as np
import time
import os
import math
from scipy.stats import norm
from datetime import timedelta, datetime as dt

def get_user_input():
    """Get tickers and data checking interval from user"""
    print("\n===== Options Data Logger =====")
    ticker_input = input("Enter comma-separated ticker symbols (e.g., SPY,QQQ,AAPL): ").strip().upper()
    tickers = [ticker.strip() for ticker in ticker_input.split(",")]
    
    interval_minutes = 0
    while interval_minutes <= 0:
        try:
            interval_minutes = int(input("Enter data checking interval in minutes: "))
            if interval_minutes <= 0:
                print("Interval must be a positive number.")
        except ValueError:
            print("Please enter a valid number.")
    
    return tickers, interval_minutes

def get_expiration_days():
    """Get list of expiration days from user"""
    print("\nEnter a comma-separated list of days to expiration (e.g., 0,1,2,4,7,14,30):")
    days_input = input("> ")
    
    try:
        days_list = [int(day.strip()) for day in days_input.split(",")]
        return sorted(days_list)
    except ValueError:
        print("Invalid input. Using default values: 0,1,2,4,7,14,30")
        return [0, 1, 2, 4, 7, 14, 30]

def get_available_expirations(ticker, days_list):
    """
    Get expiration dates based on a list of days from now
    
    Parameters:
    ticker: Stock ticker symbol
    days_list: List of days from today to get expirations for
    
    Returns:
    List of expiration dates
    """
    try:
        stock = yf.Ticker(ticker)
        all_expirations = stock.options
        
        if not all_expirations:
            print(f"No options data available for {ticker}")
            return []
        
        today = dt.now().date()
        
        # Find required expiration dates
        result = []
        
        for days in days_list:
            target_date = today + timedelta(days=days)
            # Find the closest date
            closest = min(all_expirations, key=lambda x: abs(dt.strptime(x, '%Y-%m-%d').date() - target_date))
            if closest not in result:
                result.append(closest)
        
        return result
    except Exception as e:
        print(f"Error getting expirations for {ticker}: {e}")
        return []

def get_nearby_otm_options(ticker, expiration_dates):
    """
    Get nearby OTM options for each expiration date
    
    Parameters:
    ticker: Stock ticker symbol
    expiration_dates: List of expiration dates
    
    Returns:
    Dictionary with nearby OTM call and put options
    """
    stock = yf.Ticker(ticker)
    
    # Get current stock price
    stock_history = stock.history(period='1d')
    if stock_history.empty:
        print(f"No price data available for {ticker}")
        return {}, 0
    
    current_price = round(stock_history['Close'].iloc[-1], 2)
    print(f"\nCurrent price for {ticker}: ${current_price}")
    
    # Dictionary to store OTM options for each expiration
    otm_options = {}
    
    for expiry in expiration_dates:
        try:
            # Get option chain for this expiration
            options = stock.option_chain(expiry)
            
            # Get all available strikes
            all_strikes = sorted(set(list(options.calls.strike) + list(options.puts.strike)))
            
            # Find the strike closest to current price
            closest_idx = min(range(len(all_strikes)), key=lambda i: abs(all_strikes[i] - current_price))
            
            # Get OTM calls (strikes above current price)
            otm_calls = []
            for i in range(closest_idx, min(closest_idx + 5, len(all_strikes))):
                if all_strikes[i] > current_price:
                    call_option = options.calls[options.calls.strike == all_strikes[i]]
                    if not call_option.empty:
                        # Get option price
                        if not pd.isna(call_option.iloc[0].lastPrice):
                            option_price = call_option.iloc[0].lastPrice
                        elif not pd.isna(call_option.iloc[0].bid) and not pd.isna(call_option.iloc[0].ask):
                            option_price = (call_option.iloc[0].bid + call_option.iloc[0].ask) / 2
                        else:
                            option_price = 0
                        
                        otm_calls.append({
                            'strike': all_strikes[i],
                            'price': round(option_price, 2),
                            'type': 'call',
                            'expiry': expiry,
                            'symbol': f"{ticker} {expiry} C{all_strikes[i]}"
                        })
            
            # Get OTM puts (strikes below current price)
            otm_puts = []
            for i in range(max(0, closest_idx - 5), closest_idx):
                if all_strikes[i] < current_price:
                    put_option = options.puts[options.puts.strike == all_strikes[i]]
                    if not put_option.empty:
                        # Get option price
                        if not pd.isna(put_option.iloc[0].lastPrice):
                            option_price = put_option.iloc[0].lastPrice
                        elif not pd.isna(put_option.iloc[0].bid) and not pd.isna(put_option.iloc[0].ask):
                            option_price = (put_option.iloc[0].bid + put_option.iloc[0].ask) / 2
                        else:
                            option_price = 0
                        
                        otm_puts.append({
                            'strike': all_strikes[i],
                            'price': round(option_price, 2),
                            'type': 'put',
                            'expiry': expiry,
                            'symbol': f"{ticker} {expiry} P{all_strikes[i]}"
                        })
            
            # Store OTM options for this expiration
            otm_options[expiry] = {
                'calls': otm_calls,
                'puts': otm_puts
            }
            
        except Exception as e:
            print(f"Error getting options for {ticker} at {expiry}: {e}")
    
    return otm_options, current_price

def select_options_to_track(ticker, otm_options, current_price):
    """
    Let user select which OTM options to track for a specific ticker
    
    Parameters:
    ticker: Stock ticker symbol
    otm_options: Dictionary with nearby OTM call and put options
    current_price: Current stock price
    
    Returns:
    List of options to track
    """
    selected_options = []
    
    print(f"\n===== Available OTM Options for {ticker} =====")
    
    all_options = []
    option_idx = 1
    
    # Display options by expiration
    for expiry, options in otm_options.items():
        expiry_date = dt.strptime(expiry, '%Y-%m-%d').date()
        days_to_expiry = (expiry_date - dt.now().date()).days
        
        print(f"\nExpiration: {expiry} ({days_to_expiry} days from now)")
        
        # Display OTM calls
        if options['calls']:
            print("  OTM Calls:")
            for call in options['calls']:
                print(f"    {option_idx}. Strike: ${call['strike']} (${call['strike'] - current_price:.2f} OTM) - Price: ${call['price']}")
                all_options.append(call)
                option_idx += 1
        
        # Display OTM puts
        if options['puts']:
            print("  OTM Puts:")
            for put in options['puts']:
                print(f"    {option_idx}. Strike: ${put['strike']} (${current_price - put['strike']:.2f} OTM) - Price: ${put['price']}")
                all_options.append(put)
                option_idx += 1
    
    # Let user select options
    print(f"\nEnter comma-separated list of option numbers to track for {ticker} (e.g., 1,3,5):")
    print("Or press Enter to skip this ticker.")
    selection = input("> ")
    
    if not selection.strip():
        print(f"No options selected for {ticker}, skipping.")
        return []
    
    try:
        selected_indices = [int(idx.strip()) for idx in selection.split(",")]
        for idx in selected_indices:
            if 1 <= idx < option_idx:
                selected_options.append(all_options[idx-1])
            else:
                print(f"Option number {idx} is out of range, skipping.")
    except ValueError:
        print("Invalid input. No options selected.")
    
    return selected_options

def calculate_greeks(S, K, T, r, sigma, option_type='call'):
    """
    Calculate option Greeks using Black-Scholes model
    
    Parameters:
    S: Stock price
    K: Strike price
    T: Time to maturity (in years)
    r: Risk-free interest rate
    sigma: Volatility
    option_type: 'call' or 'put'
    
    Returns:
    Dictionary with calculated Greeks
    """
    if T <= 0:
        T = 0.001  # Minimum to avoid division by zero
        
    if sigma <= 0:
        sigma = 0.001  # Minimum to avoid division by zero
    
    # Calculate d1 and d2
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    # Standard normal probability density function
    pdf = lambda x: np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)
    
    # Calculate Greeks for call option
    if option_type.lower() == 'call':
        delta = norm.cdf(d1)
        gamma = pdf(d1) / (S * sigma * np.sqrt(T))
        theta = -(S * sigma * pdf(d1)) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)
        theta = theta / 365.0  # Convert to daily theta
        vega = S * np.sqrt(T) * pdf(d1) * 0.01  # Vega for 1% change in volatility
        rho = K * T * np.exp(-r * T) * norm.cdf(d2) * 0.01  # Rho for 1% change in interest rate
    
    # Calculate Greeks for put option
    else:
        delta = norm.cdf(d1) - 1
        gamma = pdf(d1) / (S * sigma * np.sqrt(T))
        theta = -(S * sigma * pdf(d1)) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)
        theta = theta / 365.0  # Convert to daily theta
        vega = S * np.sqrt(T) * pdf(d1) * 0.01  # Vega for 1% change in volatility
        rho = -K * T * np.exp(-r * T) * norm.cdf(-d2) * 0.01  # Rho for 1% change in interest rate
    
    return {
        'delta': round(delta, 4),
        'gamma': round(gamma, 4),
        'theta': round(theta, 4),
        'vega': round(vega, 4),
        'rho': round(rho, 4)
    }

def get_risk_free_rate(days_to_expiry=30):
    """
    Get the risk-free rate based on days to expiration
    
    Parameters:
    days_to_expiry: Number of days until option expiration
    
    Returns:
    Appropriate risk-free rate as a decimal
    """
    # Simplified yield curve model
    short_rate = 0.0525  # Short-term rate (1-month)
    long_rate = 0.0425   # Long-term rate (10-year)
    curvature = 0.7      # Curvature parameter
    
    # Convert days to years
    years = days_to_expiry / 365.0
    
    # Simple yield curve model: r(t) = short_rate + (long_rate - short_rate) * (1 - exp(-curvature * t))
    rate = short_rate + (long_rate - short_rate) * (1 - math.exp(-curvature * years))
    
    return rate

def get_historical_volatility(ticker, window=30):
    """Calculate historical volatility from price data"""
    try:
        # Get daily historical data
        stock = yf.Ticker(ticker)
        hist = stock.history(period=f"{window+10}d")
        
        if hist.empty or len(hist) < window:
            # Fallback volatility if insufficient history
            return 0.20  # 20% as default
            
        # Calculate daily returns
        hist['return'] = hist['Close'].pct_change()
        
        # Calculate annualized volatility
        daily_vol = hist['return'].dropna().std()  # Drop NaN values
        annual_vol = daily_vol * np.sqrt(252)  # Annualize
        
        if np.isnan(annual_vol) or annual_vol == 0:
            return 0.20  # Default if calculation fails
            
        return annual_vol
    except Exception as e:
        print(f"Error calculating historical volatility: {e}")
        return 0.20  # 20% as default

def collect_options_data(options_by_ticker):
    """
    Collect current data for selected options across multiple tickers
    
    Parameters:
    options_by_ticker: Dictionary mapping tickers to lists of selected options
    
    Returns:
    DataFrame with current options data
    """
    # Initialize data list
    data_list = []
    timestamp = dt.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Collect data for each ticker
    for ticker, selected_options in options_by_ticker.items():
        if not selected_options:
            continue
            
        stock = yf.Ticker(ticker)
        
        # Get current stock price
        stock_history = stock.history(period='1d')
        if stock_history.empty:
            print(f"No price data available for {ticker}")
            continue
        
        current_price = round(stock_history['Close'].iloc[-1], 2)
        
        # Get historical volatility
        historical_volatility = get_historical_volatility(ticker)
        
        # Collect data for each selected option
        for option in selected_options:
            try:
                # Get option chain for this expiration
                options = stock.option_chain(option['expiry'])
                
                # Determine if this is a call or put
                if option['type'] == 'call':
                    option_chain = options.calls
                else:
                    option_chain = options.puts
                
                # Find the option with the specified strike
                option_row = option_chain[option_chain.strike == option['strike']]
                
                if not option_row.empty:
                    option_data = option_row.iloc[0]
                    
                    # Get option price
                    if not pd.isna(option_data.lastPrice):
                        option_price = option_data.lastPrice
                    elif not pd.isna(option_data.bid) and not pd.isna(option_data.ask):
                        option_price = (option_data.bid + option_data.ask) / 2
                    else:
                        option_price = 0
                    
                    # Calculate days to expiry
                    expiry_date = dt.strptime(option['expiry'], '%Y-%m-%d').date()
                    today = dt.now().date()
                    days_to_expiry = (expiry_date - today).days
                    if days_to_expiry < 0:
                        days_to_expiry = 0
                    time_to_expiry = days_to_expiry / 365.0
                    
                    # Get risk-free rate for this expiration
                    risk_free_rate = get_risk_free_rate(days_to_expiry)
                    
                    # Use implied volatility or historical volatility
                    iv = option_data.impliedVolatility if not pd.isna(option_data.impliedVolatility) else 0
                    volatility = iv if iv > 0 else historical_volatility
                    
                    # Calculate Greeks
                    calculated_greeks = calculate_greeks(
                        S=current_price,
                        K=option['strike'],
                        T=max(time_to_expiry, 0.001),
                        r=risk_free_rate,
                        sigma=volatility,
                        option_type=option['type']
                    )
                    
                    # Create data record
                    data_record = {
                        'timestamp': timestamp,
                        'ticker': ticker,
                        'stock_price': current_price,
                        'expiration': option['expiry'],
                        'days_to_expiry': days_to_expiry,
                        'type': option['type'],
                        'strike': option['strike'],
                        'option_symbol': option['symbol'],
                        'option_price': round(option_price, 2),
                        'bid': round(option_data.bid, 2) if not pd.isna(option_data.bid) else None,
                        'ask': round(option_data.ask, 2) if not pd.isna(option_data.ask) else None,
                        'volume': int(option_data.volume) if not pd.isna(option_data.volume) else None,
                        'openInterest': int(option_data.openInterest) if not pd.isna(option_data.openInterest) else None,
                        'impliedVolatility': round(volatility, 4),
                        'delta': calculated_greeks['delta'],
                        'gamma': calculated_greeks['gamma'],
                        'theta': calculated_greeks['theta'],
                        'vega': calculated_greeks['vega'],
                        'rho': calculated_greeks['rho'],
                        'inTheMoney': 'ITM' if ((option['type'] == 'call' and option['strike'] < current_price) or 
                                                (option['type'] == 'put' and option['strike'] > current_price)) else 'OTM'
                    }
                    
                    data_list.append(data_record)
                    
            except Exception as e:
                print(f"Error collecting data for {option['symbol']}: {e}")
    
    # Create DataFrame
    if data_list:
        return pd.DataFrame(data_list)
    else:
        return pd.DataFrame()

def log_options_data(options_by_ticker, interval_minutes):
    """
    Log options data at specified intervals
    
    Parameters:
    options_by_ticker: Dictionary mapping tickers to lists of selected options
    interval_minutes: Data collection interval in minutes
    """
    # Flatten all options for counting
    all_options = []
    for ticker, options in options_by_ticker.items():
        all_options.extend(options)
    
    if not all_options:
        print("No options selected for tracking. Exiting.")
        return
    
    # Create output directory if it doesn't exist
    output_dir = "options_data"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create ticker string for filename
    ticker_str = "_".join(options_by_ticker.keys())
    
    # Initial filename with timestamp
    start_timestamp = dt.now().strftime('%Y%m%d_%H%M%S')
    base_filename = f"{ticker_str}_options_data_{start_timestamp}"
    output_file = os.path.join(output_dir, f"{base_filename}.csv")
    
    print(f"\n===== Starting Options Data Logger =====")
    print(f"Tracking {len(all_options)} options across {len(options_by_ticker)} tickers")
    print(f"Interval: {interval_minutes} minutes")
    print(f"Data will be saved to: {output_file}")
    print("Press Ctrl+C to stop data collection\n")
    
    # Summary of tracked options by ticker
    for ticker, options in options_by_ticker.items():
        if options:
            print(f"Tracking {len(options)} options for {ticker}:")
            for option in options:
                print(f"  - {option['symbol']} (Strike: ${option['strike']}, Type: {option['type'].upper()}, Expiry: {option['expiry']})")
    
    # Log data continuously
    iteration = 1
    try:
        while True:
            print(f"\nIteration {iteration} - {dt.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Collect data
            df = collect_options_data(options_by_ticker)
            
            if not df.empty:
                # Save to file
                if iteration == 1:
                    df.to_csv(output_file, index=False)
                    print(f"Created new data file: {output_file}")
                else:
                    df.to_csv(output_file, mode='a', header=False, index=False)
                    print(f"Appended data to: {output_file}")
                
                # Print current prices by ticker
                print("\nCurrent data:")
                for ticker in options_by_ticker.keys():
                    ticker_data = df[df['ticker'] == ticker]
                    if not ticker_data.empty:
                        print(f"\n{ticker} Price: ${ticker_data.iloc[0]['stock_price']}")
                        for idx, row in ticker_data.iterrows():
                            print(f"{row['option_symbol']}: ${row['option_price']} (IV: {row['impliedVolatility']:.2%}, Delta: {row['delta']:.4f})")
            else:
                print("No data collected in this iteration.")
            
            # Wait for next interval
            print(f"\nWaiting {interval_minutes} minutes until next data collection...")
            iteration += 1
            time.sleep(interval_minutes * 60)
            
    except KeyboardInterrupt:
        print("\n\nData collection stopped by user.")
    except Exception as e:
        print(f"\nError in data collection: {e}")
    finally:
        print(f"\nData collection finished. Data saved to {output_file}")
    
def main():
    """Main function to run the options data logger"""
    # Get user input
    tickers, interval_minutes = get_user_input()
    
    if not tickers:
        print("No valid ticker symbols provided. Exiting.")
        return
    
    # Get expiration days (same for all tickers)
    expiration_days = get_expiration_days()
    
    # Dictionary to store selected options for each ticker
    options_by_ticker = {}
    
    # Process each ticker
    for ticker in tickers:
        print(f"\nProcessing ticker: {ticker}")
        
        # Get available expirations
        expiration_dates = get_available_expirations(ticker, expiration_days)
        
        if not expiration_dates:
            print(f"No valid expiration dates found for {ticker}. Skipping.")
            continue
        
        # Get nearby OTM options
        otm_options, current_price = get_nearby_otm_options(ticker, expiration_dates)
        
        if not otm_options:
            print(f"No options data available for {ticker}. Skipping.")
            continue
        
        # Let user select options to track for this ticker
        selected_options = select_options_to_track(ticker, otm_options, current_price)
        
        # Store selected options for this ticker
        options_by_ticker[ticker] = selected_options
    
    # Start logging data for all selected options
    log_options_data(options_by_ticker, interval_minutes)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram terminated by user.")
    except Exception as e:
        print(f"Error in main program: {e}")