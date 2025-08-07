import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os

def plot_option_prices(file_path, output_dir='option_plots'):
    """
    Create plots of option price changes over time for different options.
    Includes stock price on secondary axis for comparison.
    
    Parameters:
    file_path: Path to the CSV/TSV file containing options data
    output_dir: Directory to save the plot files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine file type based on extension
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.txt') or file_path.endswith('.tsv'):
        df = pd.read_csv(file_path, sep='\t')
    else:
        print(f"Unsupported file type: {file_path}")
        return
    
    # Check if the dataset is empty
    if df.empty:
        print("The dataset is empty.")
        return
    
    # Print column names for debugging
    print(f"Columns in the dataset: {df.columns.tolist()}")
    
    # Make sure required columns exist
    required_columns = ['timestamp', 'ticker', 'expiration', 'type', 'strike', 'option_price', 'stock_price']
    if not all(col in df.columns for col in required_columns):
        print(f"Missing one or more required columns: {required_columns}")
        return
    
    # Convert timestamp to datetime
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except Exception as e:
        print(f"Error converting timestamp to datetime: {e}")
        print("Using original timestamp format.")
    
    # Create a unique identifier for each option
    df['option_id'] = df['ticker'] + ' ' + df['expiration'] + ' ' + df['type'] + ' ' + df['strike'].astype(str)
    
    # Get unique options
    unique_options = df['option_id'].unique()
    print(f"Found {len(unique_options)} unique options")
    
    # Create a plot for each ticker
    for ticker in df['ticker'].unique():
        ticker_df = df[df['ticker'] == ticker]
        
        # Get unique expiration dates for this ticker
        expirations = sorted(ticker_df['expiration'].unique())
        
        for expiration in expirations:
            # Filter data for this expiration
            exp_df = ticker_df[ticker_df['expiration'] == expiration]
            
            # Separate calls and puts
            calls_df = exp_df[exp_df['type'] == 'call']
            puts_df = exp_df[exp_df['type'] == 'put']
            
            # Plot calls if available
            if not calls_df.empty:
                # Create figure with primary and secondary y-axes
                fig, ax1 = plt.subplots(figsize=(12, 8))
                
                # Get unique call strikes
                call_strikes = sorted(calls_df['strike'].unique())
                
                # Draw option price lines (primary y-axis)
                for strike in call_strikes:
                    # Filter data for this strike
                    strike_df = calls_df[calls_df['strike'] == strike]
                    
                    # Sort by timestamp
                    strike_df = strike_df.sort_values('timestamp')
                    
                    # Plot option price over time
                    ax1.plot(strike_df['timestamp'], strike_df['option_price'], 
                            marker='o', label=f"Strike: {strike}")
                
                # Format primary y-axis
                ax1.set_xlabel('Time')
                ax1.set_ylabel('Option Price ($)', color='blue')
                ax1.tick_params(axis='y', labelcolor='blue')
                
                # Create secondary y-axis for stock price
                ax2 = ax1.twinx()
                ax2.set_ylabel('Stock Price ($)', color='red')
                ax2.tick_params(axis='y', labelcolor='red')
                
                # Get unique stock prices at timestamps for this dataframe
                # First, sort by timestamp
                sorted_calls_df = calls_df.sort_values('timestamp')
                
                # Get unique timestamps and corresponding stock prices
                # We can group by timestamp and take the first stock price for each timestamp
                stock_data = sorted_calls_df.groupby('timestamp')['stock_price'].first().reset_index()
                
                # Plot stock price line
                ax2.plot(stock_data['timestamp'], stock_data['stock_price'], 
                        color='red', linestyle='--', marker='s', label=f"{ticker} Stock Price")
                
                # Add second legend for stock price
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
                
                # Format the plot
                plt.title(f"{ticker} Calls - Expiration: {expiration}")
                plt.grid(True, alpha=0.3)
                
                # Format x-axis dates
                ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
                plt.xticks(rotation=45)
                
                plt.tight_layout()
                
                # Save the plot
                plot_filename = f"{output_dir}/{ticker}_{expiration.replace('/', '-')}_calls.png"
                plt.savefig(plot_filename, dpi=300)
                plt.close()
                
                print(f"Saved plot: {plot_filename}")
            
            # Plot puts if available
            if not puts_df.empty:
                # Create figure with primary and secondary y-axes
                fig, ax1 = plt.subplots(figsize=(12, 8))
                
                # Get unique put strikes
                put_strikes = sorted(puts_df['strike'].unique())
                
                # Draw option price lines (primary y-axis)
                for strike in put_strikes:
                    # Filter data for this strike
                    strike_df = puts_df[puts_df['strike'] == strike]
                    
                    # Sort by timestamp
                    strike_df = strike_df.sort_values('timestamp')
                    
                    # Plot option price over time
                    ax1.plot(strike_df['timestamp'], strike_df['option_price'], 
                            marker='o', label=f"Strike: {strike}")
                
                # Format primary y-axis
                ax1.set_xlabel('Time')
                ax1.set_ylabel('Option Price ($)', color='blue')
                ax1.tick_params(axis='y', labelcolor='blue')
                
                # Create secondary y-axis for stock price
                ax2 = ax1.twinx()
                ax2.set_ylabel('Stock Price ($)', color='red')
                ax2.tick_params(axis='y', labelcolor='red')
                
                # Get unique stock prices at timestamps for this dataframe
                # First, sort by timestamp
                sorted_puts_df = puts_df.sort_values('timestamp')
                
                # Get unique timestamps and corresponding stock prices
                # We can group by timestamp and take the first stock price for each timestamp
                stock_data = sorted_puts_df.groupby('timestamp')['stock_price'].first().reset_index()
                
                # Plot stock price line
                ax2.plot(stock_data['timestamp'], stock_data['stock_price'], 
                        color='red', linestyle='--', marker='s', label=f"{ticker} Stock Price")
                
                # Add second legend for stock price
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax2.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
                
                # Format the plot
                plt.title(f"{ticker} Puts - Expiration: {expiration}")
                plt.grid(True, alpha=0.3)
                
                # Format x-axis dates
                ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
                plt.xticks(rotation=45)
                
                plt.tight_layout()
                
                # Save the plot
                plot_filename = f"{output_dir}/{ticker}_{expiration.replace('/', '-')}_puts.png"
                plt.savefig(plot_filename, dpi=300)
                plt.close()
                
                print(f"Saved plot: {plot_filename}")
    
    # Also create plots that show how delta and IV change over time for specific options
    plot_option_greeks(df, output_dir)
    
    print(f"All plots saved to {output_dir}")

def plot_option_greeks(df, output_dir):
    """Create plots showing how option Greeks change over time with stock price overlay"""
    
    # Check if we have the Greek columns
    greek_columns = ['delta', 'gamma', 'theta', 'vega', 'impliedVolatility']
    if not all(col in df.columns for col in greek_columns):
        print("Missing Greek columns, skipping Greek plots")
        return
    
    # Get the most actively traded options (highest total volume)
    if 'volume' in df.columns:
        # Group by option_id and sum the volume
        option_volume = df.groupby('option_id')['volume'].sum().reset_index()
        # Sort by volume in descending order
        option_volume = option_volume.sort_values('volume', ascending=False)
        # Get the top 5 options by volume
        top_options = option_volume.head(5)['option_id'].tolist()
    else:
        # If volume is not available, just take the first 5 unique options
        top_options = df['option_id'].unique()[:5]
    
    # Plot delta vs. stock price for top options
    if 'stock_price' in df.columns:
        for option_id in top_options:
            option_df = df[df['option_id'] == option_id].sort_values('timestamp')
            
            if option_df.empty or len(option_df) < 2:
                continue
            
            # PLOT 1: Delta and IV with Stock Price
            fig, ax1 = plt.subplots(figsize=(12, 8))
            
            # Plot delta on primary y-axis
            color = 'tab:blue'
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Delta', color=color)
            ax1.plot(option_df['timestamp'], option_df['delta'], color=color, marker='o', label='Delta')
            ax1.tick_params(axis='y', labelcolor=color)
            
            # Plot implied volatility on secondary y-axis (left)
            ax2 = ax1.twinx()
            color = 'tab:red'
            ax2.set_ylabel('Implied Volatility', color=color)
            ax2.plot(option_df['timestamp'], option_df['impliedVolatility'], color=color, marker='x', label='IV')
            ax2.tick_params(axis='y', labelcolor=color)
            
            # Plot stock price on secondary y-axis (right) - create a third axis
            ax3 = ax1.twinx()
            # Offset the third axis to the right
            ax3.spines['right'].set_position(('outward', 60))
            color = 'tab:green'
            ax3.set_ylabel('Stock Price ($)', color=color)
            ax3.plot(option_df['timestamp'], option_df['stock_price'], color=color, 
                    linestyle='--', marker='s', label='Stock Price')
            ax3.tick_params(axis='y', labelcolor=color)
            
            # Add legends
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            lines3, labels3 = ax3.get_legend_handles_labels()
            all_lines = lines1 + lines2 + lines3
            all_labels = labels1 + labels2 + labels3
            ax1.legend(all_lines, all_labels, loc='best')
            
            # Format x-axis dates
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
            plt.xticks(rotation=45)
            
            # Add title and grid
            plt.title(f"Delta, IV, and Stock Price for {option_id}")
            plt.grid(True, alpha=0.3)
            fig.tight_layout()
            
            # Save the plot
            option_id_filename = option_id.replace(' ', '_').replace('/', '-')
            plot_filename = f"{output_dir}/{option_id_filename}_greeks.png"
            plt.savefig(plot_filename, dpi=300)
            plt.close()
            
            print(f"Saved Greek plot: {plot_filename}")
            
            # PLOT 2: Option Price and Stock Price
            fig, ax1 = plt.subplots(figsize=(12, 8))
            
            # Plot option price on primary y-axis
            color = 'tab:purple'
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Option Price ($)', color=color)
            ax1.plot(option_df['timestamp'], option_df['option_price'], color=color, 
                    marker='o', label='Option Price')
            ax1.tick_params(axis='y', labelcolor=color)
            
            # Plot stock price on secondary y-axis
            ax2 = ax1.twinx()
            color = 'tab:green'
            ax2.set_ylabel('Stock Price ($)', color=color)
            ax2.plot(option_df['timestamp'], option_df['stock_price'], color=color, 
                    linestyle='--', marker='s', label='Stock Price')
            ax2.tick_params(axis='y', labelcolor=color)
            
            # Add legends
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
            
            # Format x-axis dates
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
            plt.xticks(rotation=45)
            
            # Add title and grid
            plt.title(f"Option Price vs Stock Price for {option_id}")
            plt.grid(True, alpha=0.3)
            fig.tight_layout()
            
            # Save the plot
            option_id_filename = option_id.replace(' ', '_').replace('/', '-')
            plot_filename = f"{output_dir}/{option_id_filename}_price_vs_stock.png"
            plt.savefig(plot_filename, dpi=300)
            plt.close()
            
            print(f"Saved Price comparison plot: {plot_filename}")

if __name__ == "__main__":
    # Example usage
    file_path = "./options_data/tmp.csv"  # Or your actual file path
    plot_option_prices(file_path)


'''    


import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import os

def plot_option_prices(file_path, output_dir='option_plots'):
    """
    Create plots of option price changes over time for different options.
    
    Parameters:
    file_path: Path to the CSV/TSV file containing options data
    output_dir: Directory to save the plot files
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine file type based on extension
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.txt') or file_path.endswith('.tsv'):
        df = pd.read_csv(file_path, sep='\t')
    else:
        print(f"Unsupported file type: {file_path}")
        return
    
    # Check if the dataset is empty
    if df.empty:
        print("The dataset is empty.")
        return
    
    # Print column names for debugging
    print(f"Columns in the dataset: {df.columns.tolist()}")
    
    # Make sure required columns exist
    required_columns = ['timestamp', 'ticker', 'expiration', 'type', 'strike', 'option_price']
    if not all(col in df.columns for col in required_columns):
        print(f"Missing one or more required columns: {required_columns}")
        return
    
    # Convert timestamp to datetime
    try:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    except Exception as e:
        print(f"Error converting timestamp to datetime: {e}")
        print("Using original timestamp format.")
    
    # Create a unique identifier for each option
    df['option_id'] = df['ticker'] + ' ' + df['expiration'] + ' ' + df['type'] + ' ' + df['strike'].astype(str)
    
    # Get unique options
    unique_options = df['option_id'].unique()
    print(f"Found {len(unique_options)} unique options")
    
    # Create a plot for each ticker
    for ticker in df['ticker'].unique():
        ticker_df = df[df['ticker'] == ticker]
        
        # Get unique expiration dates for this ticker
        expirations = sorted(ticker_df['expiration'].unique())
        
        for expiration in expirations:
            # Filter data for this expiration
            exp_df = ticker_df[ticker_df['expiration'] == expiration]
            
            # Separate calls and puts
            calls_df = exp_df[exp_df['type'] == 'call']
            puts_df = exp_df[exp_df['type'] == 'put']
            
            # Plot calls if available
            if not calls_df.empty:
                fig, ax = plt.figure(figsize=(12, 8)), plt.gca()
                
                # Get unique call strikes
                call_strikes = sorted(calls_df['strike'].unique())
                
                for strike in call_strikes:
                    # Filter data for this strike
                    strike_df = calls_df[calls_df['strike'] == strike]
                    
                    # Sort by timestamp
                    strike_df = strike_df.sort_values('timestamp')
                    
                    # Plot option price over time
                    ax.plot(strike_df['timestamp'], strike_df['option_price'], 
                            marker='o', label=f"Strike: {strike}")
                
                # Format the plot
                plt.title(f"{ticker} Calls - Expiration: {expiration}")
                plt.xlabel('Time')
                plt.ylabel('Option Price ($)')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                # Format x-axis dates
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
                plt.xticks(rotation=45)
                
                plt.tight_layout()
                
                # Save the plot
                plot_filename = f"{output_dir}/{ticker}_{expiration.replace('/', '-')}_calls.png"
                plt.savefig(plot_filename, dpi=300)
                plt.close()
                
                print(f"Saved plot: {plot_filename}")
            
            # Plot puts if available
            if not puts_df.empty:
                fig, ax = plt.figure(figsize=(12, 8)), plt.gca()
                
                # Get unique put strikes
                put_strikes = sorted(puts_df['strike'].unique())
                
                for strike in put_strikes:
                    # Filter data for this strike
                    strike_df = puts_df[puts_df['strike'] == strike]
                    
                    # Sort by timestamp
                    strike_df = strike_df.sort_values('timestamp')
                    
                    # Plot option price over time
                    ax.plot(strike_df['timestamp'], strike_df['option_price'], 
                            marker='o', label=f"Strike: {strike}")
                
                # Format the plot
                plt.title(f"{ticker} Puts - Expiration: {expiration}")
                plt.xlabel('Time')
                plt.ylabel('Option Price ($)')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                # Format x-axis dates
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
                plt.xticks(rotation=45)
                
                plt.tight_layout()
                
                # Save the plot
                plot_filename = f"{output_dir}/{ticker}_{expiration.replace('/', '-')}_puts.png"
                plt.savefig(plot_filename, dpi=300)
                plt.close()
                
                print(f"Saved plot: {plot_filename}")
    
    # Also create plots that show how delta and IV change over time for specific options
    plot_option_greeks(df, output_dir)
    
    print(f"All plots saved to {output_dir}")

def plot_option_greeks(df, output_dir):
    """Create plots showing how option Greeks change over time"""
    
    # Check if we have the Greek columns
    greek_columns = ['delta', 'gamma', 'theta', 'vega', 'impliedVolatility']
    if not all(col in df.columns for col in greek_columns):
        print("Missing Greek columns, skipping Greek plots")
        return
    
    # Get the most actively traded options (highest total volume)
    if 'volume' in df.columns:
        # Group by option_id and sum the volume
        option_volume = df.groupby('option_id')['volume'].sum().reset_index()
        # Sort by volume in descending order
        option_volume = option_volume.sort_values('volume', ascending=False)
        # Get the top 5 options by volume
        top_options = option_volume.head(5)['option_id'].tolist()
    else:
        # If volume is not available, just take the first 5 unique options
        top_options = df['option_id'].unique()[:5]
    
    # Plot delta vs. stock price for top options
    if 'stock_price' in df.columns:
        for option_id in top_options:
            option_df = df[df['option_id'] == option_id].sort_values('timestamp')
            
            if option_df.empty or len(option_df) < 2:
                continue
                
            fig, ax1 = plt.subplots(figsize=(12, 8))
            
            # Plot delta on primary y-axis
            color = 'tab:blue'
            ax1.set_xlabel('Time')
            ax1.set_ylabel('Delta', color=color)
            ax1.plot(option_df['timestamp'], option_df['delta'], color=color, marker='o')
            ax1.tick_params(axis='y', labelcolor=color)
            
            # Plot implied volatility on secondary y-axis
            ax2 = ax1.twinx()
            color = 'tab:red'
            ax2.set_ylabel('Implied Volatility', color=color)
            ax2.plot(option_df['timestamp'], option_df['impliedVolatility'], color=color, marker='x')
            ax2.tick_params(axis='y', labelcolor=color)
            
            # Format x-axis dates
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))
            plt.xticks(rotation=45)
            
            # Add title and grid
            plt.title(f"Delta and IV for {option_id}")
            fig.tight_layout()
            
            # Save the plot
            option_id_filename = option_id.replace(' ', '_').replace('/', '-')
            plot_filename = f"{output_dir}/{option_id_filename}_greeks.png"
            plt.savefig(plot_filename, dpi=300)
            plt.close()
            
            print(f"Saved Greek plot: {plot_filename}")

if __name__ == "__main__":
    # Example usage
    file_path = "./options_data/SPY_QQQ_options_data_20250421_092448.csv"  # Or your actual file path
    plot_option_prices(file_path)

'''