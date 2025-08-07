import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os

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

def backtest_hull_ma_strategy(data, period=20):
    """Run a complete Hull MA backtest"""
    # Create a copy to work with
    df = data.copy()
    
    # Calculate Hull MA
    df['hma'] = simple_hull_ma(df['Close'].values, period)
    
    # Initialize columns
    df['signal'] = 'HOLD'
    df['position'] = 0
    df['entry_price'] = 0.0
    df['highest_price'] = 0.0
    df['lowest_price'] = float('inf')
    df['trade_profit'] = 0.0
    df['balance'] = 10000.0
    df['action'] = 'HOLD'
    
    # Previous signal to track changes
    prev_signal = 'HOLD'
    
    # Iterate through data points
    for i in range(1, len(df)):
        current_price = df.iloc[i]['Close']
        hma_val = df.iloc[i]['hma']
        
        
        # Determine signal based on crossover
        prev_price = df.iloc[i - 1]['Close']
        prev_hma = df.iloc[i - 1]['hma']
        threshold=0.002
        if not np.isnan(hma_val) and not np.isnan(prev_hma):
            if prev_price <= prev_hma and current_price >  hma_val * (1 + threshold) :
                new_signal = 'BUY'
            elif prev_price >= prev_hma and current_price *(1+threshold) < hma_val  :
                new_signal = 'SELL'
            else:
                new_signal = 'HOLD'

            # Signal changes only
            if new_signal != prev_signal:
                df.iloc[i, df.columns.get_loc('signal')] = new_signal
                prev_signal = new_signal


        
        # Trading logic
        position = df.iloc[i-1]['position']
        balance = df.iloc[i-1]['balance']
        entry_price = df.iloc[i-1]['entry_price']
        highest_price = df.iloc[i-1]['highest_price']
        lowest_price = df.iloc[i-1]['lowest_price']
        
        # Copy previous values
        df.iloc[i, df.columns.get_loc('position')] = position
        df.iloc[i, df.columns.get_loc('entry_price')] = entry_price
        df.iloc[i, df.columns.get_loc('highest_price')] = highest_price
        df.iloc[i, df.columns.get_loc('lowest_price')] = lowest_price
        df.iloc[i, df.columns.get_loc('balance')] = balance
        
        # Track highest/lowest price
        if position == 1 and current_price > highest_price:
            df.iloc[i, df.columns.get_loc('highest_price')] = current_price
        elif position == -1 and current_price < lowest_price:
            df.iloc[i, df.columns.get_loc('lowest_price')] = current_price
        
        # Exit conditions for long positions
        if position == 1:
            stop_loss = entry_price * 0.95
            trailing_stop = highest_price * 0.90
            
            if current_price <= min(stop_loss, trailing_stop):
                profit = current_price - entry_price
                df.iloc[i, df.columns.get_loc('position')] = 0
                df.iloc[i, df.columns.get_loc('trade_profit')] = profit
                df.iloc[i, df.columns.get_loc('balance')] = balance + profit
                df.iloc[i, df.columns.get_loc('action')] = 'SELL (STOP)'
                df.iloc[i, df.columns.get_loc('highest_price')] = 0
        
        # Exit conditions for short positions
        elif position == -1:
            stop_loss = entry_price * 1.05
            trailing_stop = lowest_price * 1.10
            
            if current_price >= max(stop_loss, trailing_stop):
                profit = entry_price - current_price
                df.iloc[i, df.columns.get_loc('position')] = 0
                df.iloc[i, df.columns.get_loc('trade_profit')] = profit
                df.iloc[i, df.columns.get_loc('balance')] = balance + profit
                df.iloc[i, df.columns.get_loc('action')] = 'BUY (STOP)'
                df.iloc[i, df.columns.get_loc('lowest_price')] = float('inf')
        
        # Enter new positions
        if position == 0:
            if df.iloc[i]['signal'] == 'BUY':
                df.iloc[i, df.columns.get_loc('position')] = 1
                df.iloc[i, df.columns.get_loc('entry_price')] = current_price
                df.iloc[i, df.columns.get_loc('highest_price')] = current_price
                df.iloc[i, df.columns.get_loc('action')] = 'BUY'
            elif df.iloc[i]['signal'] == 'SELL':
                df.iloc[i, df.columns.get_loc('position')] = -1
                df.iloc[i, df.columns.get_loc('entry_price')] = current_price
                df.iloc[i, df.columns.get_loc('lowest_price')] = current_price
                df.iloc[i, df.columns.get_loc('action')] = 'SELL'
    
    return df
def plot_backtest_results(data, title="Hull MA Trading Strategy Backtest"):
    """Plot the backtest results"""
    plt.figure(figsize=(16, 10))
    
    # Plot price and HMA
    plt.subplot(2, 1, 1)
    plt.plot(data.index, data['Close'], label='Price', color='blue', alpha=0.5)
    plt.plot(data.index, data['HMA'], label='Hull MA', color='red', alpha=0.7)  # Changed 'hma' to 'HMA'
    
    # Plot signals
    buy_signals = data[data['Action'] == 'BUY']  # Changed 'action' to 'Action'
    sell_signals = data[data['Action'] == 'SELL']  # Changed 'action' to 'Action'
    buy_stops = data[data['Action'] == 'SELL (STOP)']  # Changed 'action' to 'Action'
    sell_stops = data[data['Action'] == 'BUY (STOP)']  # Changed 'action' to 'Action'
    
    if not buy_signals.empty:
        plt.scatter(buy_signals.index, buy_signals['Close'], marker='^', color='green', s=100, label='Buy Signal')
    if not sell_signals.empty:
        plt.scatter(sell_signals.index, sell_signals['Close'], marker='v', color='red', s=100, label='Sell Signal')
    if not buy_stops.empty:
        plt.scatter(buy_stops.index, buy_stops['Close'], marker='X', color='purple', s=100, label='Exit Long')
    if not sell_stops.empty:
        plt.scatter(sell_stops.index, sell_stops['Close'], marker='X', color='orange', s=100, label='Exit Short')
    
    plt.title(title)
    plt.ylabel('Price')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot balance
    plt.subplot(2, 1, 2)
    plt.plot(data.index, data['Balance'], label='Account Balance', color='green')  # Changed 'balance' to 'Balance'
    plt.title('Account Balance')
    plt.ylabel('Balance')
    plt.grid(True, alpha=0.3)
    
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig('hull_ma_backtest_results.png', dpi=300)
    plt.close()


def analyze_results(df):
    """Analyze the backtest results"""
    # Filter to trades with profit
    trades = df[(df['Action'] == 'SELL (STOP)') | (df['Action'] == 'BUY (STOP)')]
    
    # Calculate metrics
    total_trades = len(trades)
    winning_trades = len(trades[trades['Trade_Profit'] > 0])
    losing_trades = total_trades - winning_trades
    
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    # Filter wins and losses
    wins = trades[trades['Trade_Profit'] > 0]
    losses = trades[trades['Trade_Profit'] <= 0]
    
    total_profit = trades['Trade_Profit'].sum()
    avg_profit = trades['Trade_Profit'].mean() if total_trades > 0 else 0
    avg_win = wins['Trade_Profit'].mean() if winning_trades > 0 else 0
    avg_loss = losses['Trade_Profit'].mean() if losing_trades > 0 else 0
    
    # Profit factor
    gross_profit = wins['Trade_Profit'].sum() if winning_trades > 0 else 0
    gross_loss = abs(losses['Trade_Profit'].sum()) if losing_trades > 0 else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Final balance
    initial_balance = 10000.0
    final_balance = df.iloc[-1]['Balance']
    total_return = (final_balance - initial_balance) / initial_balance * 100
    
    results = {
        'Total Trades': total_trades,
        'Winning Trades': winning_trades,
        'Losing Trades': losing_trades,
        'Win Rate': win_rate,
        'Total Profit': total_profit,
        'Average Profit': avg_profit,
        'Average Win': avg_win,
        'Average Loss': avg_loss,
        'Profit Factor': profit_factor,
        'Initial Balance': initial_balance,
        'Final Balance': final_balance,
        'Total Return %': total_return
    }
    
    return results


def main(ticker='SPY', start_date='2020-01-01', end_date='2025-04-01', hull_period=20, interval='1d'):
    """Main function to run the Hull MA strategy backtest"""
    print(f"Fetching {ticker} data from {start_date} to {end_date} with interval {interval}...")
    
    # Get stock data
    stock_data = yf.download(ticker, start=start_date, end=end_date, interval=interval)
    
    if stock_data.empty:
        print("No data was loaded. Please check ticker symbol and date range.")
        return
    
    print(f"Loaded {len(stock_data)} bars of {ticker} data.")
    
    # Create a new DataFrame for results
    df = pd.DataFrame(index=stock_data.index)
    # Round Close prices to 2 decimal places
    df['Close'] = stock_data['Close'].round(2)
    
    # Calculate Hull MA
    print(f"Calculating Hull MA with period {hull_period}...")
    
    # Parameters
    price_array = df['Close'].values
    length = len(price_array)
    half_period = int(hull_period / 2)
    sqrt_period = int(np.sqrt(hull_period))
    
    # Calculate WMA manually - step by step to avoid any array dimension issues
    wma_half = np.zeros(length)
    wma_full = np.zeros(length)
    raw_hma = np.zeros(length)
    hull_ma = np.zeros(length)
    
    # Fill first values with NaN
    wma_half[:half_period-1] = np.nan
    wma_full[:hull_period-1] = np.nan
    raw_hma[:hull_period-1] = np.nan
    hull_ma[:hull_period+sqrt_period-2] = np.nan
    
    # Calculate half period WMA
    for i in range(half_period-1, length):
        sum_weight = 0
        sum_value = 0
        for j in range(half_period):
            weight = j + 1
            sum_weight += weight
            sum_value += weight * price_array[i - (half_period-1) + j]
        wma_half[i] = sum_value / sum_weight
    
    # Calculate full period WMA
    for i in range(hull_period-1, length):
        sum_weight = 0
        sum_value = 0
        for j in range(hull_period):
            weight = j + 1
            sum_weight += weight
            sum_value += weight * price_array[i - (hull_period-1) + j]
        wma_full[i] = sum_value / sum_weight
    
    # Calculate raw Hull MA
    for i in range(hull_period-1, length):
        raw_hma[i] = 2 * wma_half[i] - wma_full[i]
    
    # Calculate final Hull MA
    for i in range(hull_period+sqrt_period-2, length):
        sum_weight = 0
        sum_value = 0
        for j in range(sqrt_period):
            weight = j + 1
            sum_weight += weight
            sum_value += weight * raw_hma[i - (sqrt_period-1) + j]
        hull_ma[i] = sum_value / sum_weight
    
    # Store Hull MA in DataFrame, rounded to 2 decimal places
    df['HMA'] = np.round(hull_ma, 2)
    
    # Initialize columns for backtest
    df['Signal'] = 'HOLD'
    df['Position'] = 0
    df['Entry_Price'] = 0.0
    df['Highest_Price'] = 0.0
    df['Lowest_Price'] = float('inf')
    df['Trade_Profit'] = 0.0
    df['Balance'] = 10000.0
    df['Action'] = 'HOLD'
    
    # Generate signals and backtest
    print("Running backtest...")
    prev_signal = 'HOLD'
    
    for i in range(1, len(df)):
        # Get current values
        current_price = df['Close'].iloc[i]
        hma_val = df['HMA'].iloc[i]
        
        # Previous values
        position = df['Position'].iloc[i-1]
        balance = df['Balance'].iloc[i-1]
        entry_price = df['Entry_Price'].iloc[i-1]
        highest_price = df['Highest_Price'].iloc[i-1]
        lowest_price = df['Lowest_Price'].iloc[i-1]
        
        # Initialize with previous values
        df.iloc[i, df.columns.get_loc('Position')] = position
        df.iloc[i, df.columns.get_loc('Entry_Price')] = entry_price
        df.iloc[i, df.columns.get_loc('Highest_Price')] = highest_price
        df.iloc[i, df.columns.get_loc('Lowest_Price')] = lowest_price
        df.iloc[i, df.columns.get_loc('Balance')] = balance
        
        # Update highest/lowest prices if in a position
        if position == 1 and current_price > highest_price:
            df.iloc[i, df.columns.get_loc('Highest_Price')] = current_price
        elif position == -1 and current_price < lowest_price:
            df.iloc[i, df.columns.get_loc('Lowest_Price')] = current_price

        # Generate signal - ONLY if not in a position
        signal = 'HOLD'  # Default signal
        if position == 0:  # Only generate entry signals if flat


            if pd.notna(hma_val) and pd.notna(df['HMA'].iloc[i-1]):
                prev_price = df['Close'].iloc[i-1]
                prev_hma = df['HMA'].iloc[i-1]
                threshold=0.002
                if prev_price <= prev_hma and current_price > hma_val* (1+threshold) :
                    signal = 'BUY'
                    print(f"BUY crossover at {df.index[i]}: prev_price={prev_price}, current_price={current_price}, prev_hma={prev_hma}, hma={hma_val}")
                elif prev_price >= prev_hma and current_price*(1+threshold) < hma_val  :
                    signal = 'SELL'
                    print(f"SELL crossover at {df.index[i]}: prev_price={prev_price}, current_price={current_price}, prev_hma={prev_hma}, hma={hma_val}")

                        
                # Only change signal when it changes
                if signal == prev_signal:
                    signal = 'HOLD'
                    
                df.iloc[i, df.columns.get_loc('Signal')] = signal
                prev_signal = signal if signal != 'HOLD' else prev_signal
        
        # Check for exit conditions
        if position == 1:  # Long position
            stop_loss = entry_price * 0.997
            trailing_stop = highest_price * 0.9985
            
            if current_price <= max(stop_loss, trailing_stop):
                # Exit long position
                profit = current_price - entry_price
                df.iloc[i, df.columns.get_loc('Position')] = 0
                df.iloc[i, df.columns.get_loc('Trade_Profit')] = round(profit, 2)
                df.iloc[i, df.columns.get_loc('Balance')] = round(balance + profit, 2)
                df.iloc[i, df.columns.get_loc('Action')] = 'SELL (STOP)'
                df.iloc[i, df.columns.get_loc('Highest_Price')] = 0
                # Reset prev_signal to allow for new signals
                prev_signal = 'HOLD'
        
        elif position == -1:  # Short position
            stop_loss = entry_price * 1.003
            trailing_stop = lowest_price * 1.0015
            
            if current_price >= min(stop_loss, trailing_stop):
                # Exit short position
                profit = entry_price - current_price
                df.iloc[i, df.columns.get_loc('Position')] = 0
                df.iloc[i, df.columns.get_loc('Trade_Profit')] = round(profit, 2)
                df.iloc[i, df.columns.get_loc('Balance')] = round(balance + profit, 2)
                df.iloc[i, df.columns.get_loc('Action')] = 'BUY (STOP)'
                df.iloc[i, df.columns.get_loc('Lowest_Price')] = float('inf')
                # Reset prev_signal to allow for new signals
                prev_signal = 'HOLD'
        
        # Check for entry signals
        if position == 0:
            if signal == 'BUY':
                # Enter long position
                df.iloc[i, df.columns.get_loc('Position')] = 1
                df.iloc[i, df.columns.get_loc('Entry_Price')] = current_price
                df.iloc[i, df.columns.get_loc('Highest_Price')] = current_price
                df.iloc[i, df.columns.get_loc('Action')] = 'BUY'
            elif signal == 'SELL':
                # Enter short position
                df.iloc[i, df.columns.get_loc('Position')] = -1
                df.iloc[i, df.columns.get_loc('Entry_Price')] = current_price
                df.iloc[i, df.columns.get_loc('Lowest_Price')] = current_price
                df.iloc[i, df.columns.get_loc('Action')] = 'SELL'
    
    # Close any open positions at the end of the simulation
    last_idx = len(df) - 1
    last_position = df.iloc[last_idx]['Position']
    last_price = df.iloc[last_idx]['Close']
    
    if last_position == 1:  # Long position open
        entry_price = df.iloc[last_idx]['Entry_Price']
        profit = last_price - entry_price
        df.iloc[last_idx, df.columns.get_loc('Position')] = 0
        df.iloc[last_idx, df.columns.get_loc('Trade_Profit')] = round(profit, 2)
        df.iloc[last_idx, df.columns.get_loc('Balance')] = round(df.iloc[last_idx]['Balance'] + profit, 2)
        df.iloc[last_idx, df.columns.get_loc('Action')] = 'SELL (END)'
        print(f"Closing long position at end of simulation: Price={last_price}, Profit={round(profit, 2)}")
    
    elif last_position == -1:  # Short position open
        entry_price = df.iloc[last_idx]['Entry_Price']
        profit = entry_price - last_price
        df.iloc[last_idx, df.columns.get_loc('Position')] = 0
        df.iloc[last_idx, df.columns.get_loc('Trade_Profit')] = round(profit, 2)
        df.iloc[last_idx, df.columns.get_loc('Balance')] = round(df.iloc[last_idx]['Balance'] + profit, 2)
        df.iloc[last_idx, df.columns.get_loc('Action')] = 'BUY (END)'
        print(f"Closing short position at end of simulation: Price={last_price}, Profit={round(profit, 2)}")
    
    # Analyze results
    print("Analyzing results...")
    
    # Filter to trades with profit (including end-of-simulation closes)
    trades = df[(df['Action'] == 'SELL (STOP)') | (df['Action'] == 'BUY (STOP)') | 
                (df['Action'] == 'SELL (END)') | (df['Action'] == 'BUY (END)')]
    
    # Calculate metrics
    total_trades = len(trades)
    winning_trades = len(trades[trades['Trade_Profit'] > 0])
    losing_trades = total_trades - winning_trades
    
    win_rate = winning_trades / total_trades if total_trades > 0 else 0
    
    # Filter wins and losses
    wins = trades[trades['Trade_Profit'] > 0]
    losses = trades[trades['Trade_Profit'] <= 0]
    
    total_profit = trades['Trade_Profit'].sum()
    avg_profit = trades['Trade_Profit'].mean() if total_trades > 0 else 0
    avg_win = wins['Trade_Profit'].mean() if winning_trades > 0 else 0
    avg_loss = losses['Trade_Profit'].mean() if losing_trades > 0 else 0
    
    # Profit factor
    gross_profit = wins['Trade_Profit'].sum() if winning_trades > 0 else 0
    gross_loss = abs(losses['Trade_Profit'].sum()) if losing_trades > 0 else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    # Final balance
    initial_balance = 10000.0
    final_balance = df.iloc[-1]['Balance']
    total_return = (final_balance - initial_balance) / initial_balance * 100
    
    # Store results
    results = {
        'Total Trades': total_trades,
        'Winning Trades': winning_trades,
        'Losing Trades': losing_trades,
        'Win Rate': win_rate,
        'Total Profit': total_profit,
        'Average Profit': avg_profit,
        'Average Win': avg_win,
        'Average Loss': avg_loss,
        'Profit Factor': profit_factor,
        'Initial Balance': initial_balance,
        'Final Balance': final_balance,
        'Total Return %': total_return
    }
    
    # Print performance metrics
    print("\n----- Hull MA Strategy Performance -----")
    for key, value in results.items():
        if isinstance(value, float):
            if key in ['Win Rate', 'Total Return %']:
                print(f"{key}: {value:.2%}")
            else:
                print(f"{key}: ${value:.2f}")
        else:
            print(f"{key}: {value}")
    
    # Plot results
    print("\nGenerating plots...")
    
    plt.figure(figsize=(16, 10))
    
    # Plot price and HMA
    plt.subplot(2, 1, 1)
    plt.plot(df.index, df['Close'], label='Price', color='blue', alpha=0.5)
    plt.plot(df.index, df['HMA'], label='Hull MA', color='red', alpha=0.7)
    
    # Plot signals
    buy_signals = df[df['Action'] == 'BUY']
    sell_signals = df[df['Action'] == 'SELL']
    buy_stops = df[(df['Action'] == 'SELL (STOP)') | (df['Action'] == 'SELL (END)')]
    sell_stops = df[(df['Action'] == 'BUY (STOP)') | (df['Action'] == 'BUY (END)')]
    
    if not buy_signals.empty:
        plt.scatter(buy_signals.index, buy_signals['Close'], marker='^', color='green', s=100, label='Buy Signal')
    if not sell_signals.empty:
        plt.scatter(sell_signals.index, sell_signals['Close'], marker='v', color='red', s=100, label='Sell Signal')
    if not buy_stops.empty:
        plt.scatter(buy_stops.index, buy_stops['Close'], marker='X', color='purple', s=100, label='Exit Long')
    if not sell_stops.empty:
        plt.scatter(sell_stops.index, sell_stops['Close'], marker='X', color='orange', s=100, label='Exit Short')
    
    plt.title(f"Hull MA ({hull_period}) Strategy on {ticker}")
    plt.ylabel('Price')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Plot balance
    plt.subplot(2, 1, 2)
    plt.plot(df.index, df['Balance'], label='Account Balance', color='green')
    plt.title('Account Balance')
    plt.ylabel('Balance')
    plt.grid(True, alpha=0.3)
    
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("simulation", exist_ok=True)
    plt.savefig(f'simulation/hull_ma_backtest_results_{start_date}_{end_date}_{interval}_{timestamp}.png', dpi=300)
    print("Plot saved to 'hull_ma_backtest_results.png'")
    plt.close()
    
    # Save results to CSV
    print("Saving results to CSV...")
    df.to_csv(f'simulation/hull_ma_backtest_{ticker}_{start_date}_{end_date}_{interval}_{timestamp}.csv')
    
    # Save performance metrics to text file
    with open(f'hull_ma_performance_{ticker}_{interval}.txt', 'w') as f:
        f.write("----- Hull MA Strategy Performance -----\n")
        for key, value in results.items():
            if isinstance(value, float):
                if key in ['Win Rate', 'Total Return %']:
                    f.write(f"{key}: {value:.2%}\n")
                else:
                    f.write(f"{key}: ${value:.2f}\n")
            else:
                f.write(f"{key}: {value}\n")
    
    print(f"Backtest complete. Results saved to 'hull_ma_backtest_{ticker}_{interval}.csv'")
    print(f"Performance metrics saved to 'hull_ma_performance_{ticker}_{interval}.txt'")
    
    return df, results

if __name__ == "__main__":
    # Example usage
    start_date=input("Starting data = (2025-03-01):") or "2025-03-01"
    end_date=input("Ending data = (2025-04-11):") or "2025-04-11"
    interval=input("five minutes =(5m):") or "5m"
    print(f"start simulation using data from {start_date} to {end_date} with interval {interval}")
    main(ticker='SPY', 
         start_date=start_date, 
         end_date=end_date, 
         hull_period=20, 
         interval=interval)
    
