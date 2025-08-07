
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import timedelta

# CONFIGURATION
symbol = 'SPY'
start_date = "2025-03-31"
end_date = "2025-04-05"
intervals = ['60m', '30m', '15m', '5m','1m']  # Exclude 1m due to limitations
thresholds = [0.001, 0.005, 0.01, 0.02, 0.05]  # 0.1%, 0.5%, 1%, etc.

# Daily closes
daily_data = yf.download(
    symbol,
    start=(pd.to_datetime(start_date) - timedelta(days=1)).strftime('%Y-%m-%d'),
    end=end_date,
    interval='1d',
    auto_adjust=False
)
if daily_data.empty:
    print("Failed to download daily data.")
    exit()

# Normalize daily close index to datetime.date for compatibility
daily_closes = daily_data['Close']
daily_closes.index = pd.to_datetime(daily_closes.index)
daily_close_dict = dict(zip(daily_closes.index.date, daily_closes.values))

results = []

for interval in intervals:
    print(f'\nAnalyzing interval: {interval}')
    try:
        data = yf.download(
            symbol, start=start_date, end=end_date, interval=interval,
            progress=False, auto_adjust=False
        )
        if data.empty:
            print(f"No data for interval {interval}, skipping...")
            continue
    except Exception as e:
        print(f"Error downloading data for interval {interval}: {e}")
        continue

    data = data.reset_index()
    data['Date'] = data['Datetime'].dt.date
    grouped = data.groupby('Date')
    dates = list(grouped.groups.keys())

    stats = {thresh: {'inc': [], 'dec': [], 'inc_from_prev_low': [], 'dec_from_prev_high': []} for thresh in thresholds}

    for i in range(1, len(dates)):
        date = dates[i]
        prev_date = dates[i - 1]

        if prev_date not in daily_close_dict:
            continue

        ref_close = daily_close_dict[prev_date]
        day_data = grouped.get_group(date)
        #prices = day_data['Close'].values
        #prices = day_data['Close'].astype(float).to_numpy()
        prices = day_data['Close'].astype(float).to_numpy().flatten()


        # Stats comparing to previous day's close
        inc_counts = {thresh: 0 for thresh in thresholds}
        dec_counts = {thresh: 0 for thresh in thresholds}

        # Stats comparing to previous LOW and HIGH seen during the day
        inc_from_prev_low_counts = {thresh: 0 for thresh in thresholds}
        dec_from_prev_high_counts = {thresh: 0 for thresh in thresholds}

        for j in range(len(prices)):
            forward = prices[j:]

            for thresh in thresholds:
                target_inc = ref_close * (1 + thresh)
                target_dec = ref_close * (1 - thresh)

                if np.max(forward) - prices[0] >= target_inc - ref_close:
                    inc_counts[thresh] += 1
                if prices[0] - np.min(forward) >= ref_close - target_dec:
                    dec_counts[thresh] += 1

                if thresh == 0.05:
                    if np.max(forward) - prices[0] >= target_inc - ref_close:
                        #print(f"[{date}] 🔼 Increase > 5% from previous CLOSE: {ref_close:.2f} → {np.max(forward):.2f}")
                        #print(f"[{date}] 🔼 Increase > 5% from previous CLOSE: {ref_close:.2f} → {float(np.max(forward)):.2f}")
                        print(f"[{date}] 🔼 Increase > 5% from previous CLOSE: {float(ref_close):.2f} → {float(np.max(forward)):.2f}")


                    if prices[0] - np.min(forward) >= ref_close - target_dec:
                        #print(f"[{date}] 🔽 Decrease > 5% from previous CLOSE: {ref_close:.2f} → {np.min(forward):.2f}")
                        #print(f"[{date}] 🔽 Decrease > 5% from previous CLOSE: {ref_close:.2f} → {float(np.min(forward)):.2f}")
                        print(f"[{date}] 🔽 Decrease > 5% from previous CLOSE: {float(ref_close):.2f} → {float(np.min(forward)):.2f}")




        # Actual logic you want: compare against previous low/high


        for thresh in thresholds:
            prev_low = prices[0]
            prev_high = prices[0]
            for p in prices[1:]:
                # Upward jump from prev low
                increase_ratio = (p - prev_low) / prev_low
                if increase_ratio >= thresh:
                    inc_from_prev_low_counts[thresh] += 1
                    if thresh == 0.05:  # 5% threshold
                        #print(f"[{date}] 🔼 Increase > 5% from previous low: {prev_low:.2f} → {p:.2f} ({increase_ratio*100:.2f}%)")
                        print(f"[{date}] 🔼 Increase > 5% from previous low: {float(prev_low):.2f} → {float(p):.2f} ({increase_ratio*100:.2f}%)")

                    prev_low = p
                elif p < prev_low:
                    prev_low = p

                # Downward drop from prev high
                decrease_ratio = (prev_high - p) / prev_high
                if decrease_ratio >= thresh:
                    dec_from_prev_high_counts[thresh] += 1
                    if thresh == 0.05:  # 5% threshold
                        #print(f"[{date}] 🔽 Decrease > 5% from previous high: {prev_high:.2f} → {p:.2f} ({decrease_ratio*100:.2f}%)")
                        print(f"[{date}] 🔽 Decrease > 5% from previous high: {float(prev_high):.2f} → {float(p):.2f} ({decrease_ratio*100:.2f}%)")

                    prev_high = p
                elif p > prev_high:
                    prev_high = p




        
        for thresh in thresholds:
            stats[thresh]['inc'].append(inc_counts[thresh])
            stats[thresh]['dec'].append(dec_counts[thresh])
            stats[thresh]['inc_from_prev_low'].append(inc_from_prev_low_counts[thresh])
            stats[thresh]['dec_from_prev_high'].append(dec_from_prev_high_counts[thresh])

    # Summarize
    for thresh in thresholds:
        for stat_type, label in zip(
            ['inc', 'dec', 'inc_from_prev_low', 'dec_from_prev_high'],
            ['Increase from prev close', 'Decrease from prev close', 'Increase from previous low', 'Decrease from previous high']
        ):
            data_list = stats[thresh][stat_type]
            if not data_list:
                continue
            results.append({
                'Interval': interval,
                'Threshold': f'{thresh*100:.1f}%',
                'Type': label,
                'Min': int(np.min(data_list)),
                'Max': int(np.max(data_list)),
                'Average': round(float(np.mean(data_list)), 1)

            })

# Output
result_df = pd.DataFrame(results)
print(result_df)
result_df.to_csv("spy_movement_stats_full.csv", index=False)
print("Saved to spy_movement_stats_full.csv")
print(f"\n✅ Total trading days analyzed: {len(dates)-1}")


exit(0)


import yfinance as yf
import pandas as pd
import numpy as np

# PARAMETERS
symbol = 'SPY'
days = 5  # number of trading days to analyze
intervals = ['60m', '30m', '15m', '5m', '1m']
thresholds = [0.001, 0.005, 0.01, 0.02, 0.05]  # % thresholds: 0.1%, 0.5%, etc.

# Fetch daily closes to get reference close prices
daily_data = yf.download(symbol, period=f'{days + 1}d', interval='1d')
daily_closes = daily_data['Close'].values

results = []

for interval in intervals:
    print(f'\nAnalyzing interval: {interval}')
    data = yf.download(symbol, period=f'{days + 1}d', interval=interval)
    data = data.reset_index()

    # Group by day
    data['Date'] = data['Datetime'].dt.date
    grouped = data.groupby('Date')

    # Skip the first day as we need previous day's close
    prev_close_list = daily_closes[:-1]
    dates = list(grouped.groups.keys())[1:]

    stats = {thresh: {'inc': [], 'dec': []} for thresh in thresholds}

    for i, date in enumerate(dates):
        day_data = grouped.get_group(date)
        ref_close = prev_close_list[i]
        inc_counts = {thresh: 0 for thresh in thresholds}
        dec_counts = {thresh: 0 for thresh in thresholds}

        for j in range(len(day_data)):
            window = day_data.iloc[j:]
            prices = window['Close'].values

            for k, thresh in enumerate(thresholds):
                target_inc = ref_close * (1 + thresh)
                target_dec = ref_close * (1 - thresh)

                # from low to high
                if np.max(prices) - prices[0] >= target_inc - ref_close:
                    inc_counts[thresh] += 1
                # from high to low
                if prices[0] - np.min(prices) >= ref_close - target_dec:
                    dec_counts[thresh] += 1

        for thresh in thresholds:
            stats[thresh]['inc'].append(inc_counts[thresh])
            stats[thresh]['dec'].append(dec_counts[thresh])

    # Summarize statistics
    for thresh in thresholds:
        inc_list = stats[thresh]['inc']
        dec_list = stats[thresh]['dec']
        results.append({
            'Interval': interval,
            'Threshold': f'{thresh*100:.1f}%',
            'Type': 'Increase',
            'Min': np.min(inc_list),
            'Max': np.max(inc_list),
            'Average': np.mean(inc_list)
        })
        results.append({
            'Interval': interval,
            'Threshold': f'{thresh*100:.1f}%',
            'Type': 'Decrease',
            'Min': np.min(dec_list),
            'Max': np.max(dec_list),
            'Average': np.mean(dec_list)
        })

# Display result
result_df = pd.DataFrame(results)

# Display result
result_df = pd.DataFrame(results)
print(result_df)

# Optionally save to CSV
result_df.to_csv("spy_movement_stats.csv", index=False)
print("Saved to spy_movement_stats.csv")



exit(0)



import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_spy_price_movements(start_date, end_date, intervals=None):
    """
    Analyze SPY price movements at different time intervals.
    
    Parameters:
    -----------
    start_date : str
        Start date in 'YYYY-MM-DD' format
    end_date : str
        End date in 'YYYY-MM-DD' format
    intervals : list, optional
        List of time intervals in minutes to analyze. Default is [60, 30, 15, 5, 1]
    
    Returns:
    --------
    dict
        Dictionary containing analysis results for each interval
    """
    if intervals is None:
        intervals = [60, 30, 15, 5, 1]
    
    results = {}
    
    for interval in intervals:
        try:
            # Convert interval to yfinance format
            if interval == 1:
                yf_interval = "1m"
            elif interval == 5:
                yf_interval = "5m"
            elif interval == 15:
                yf_interval = "15m"
            elif interval == 30:
                yf_interval = "30m"
            elif interval == 60:
                yf_interval = "1h"
            else:
                continue
            
            print(f"Fetching data for {yf_interval} interval...")
            
            # Check data limitations
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            now = datetime.now()
            
            # Check limitations based on interval
            if yf_interval == "1m" and (now - start_dt).days > 30:
                print(f"Warning: 1m data is only available for the last 30 days. Adjusting start date.")
                start_dt = max(start_dt, now - timedelta(days=30))
                if start_dt >= end_dt:
                    print(f"Skipping {yf_interval} - requested date range is outside available data window")
                    continue
            elif yf_interval in ["5m", "15m", "30m"] and (now - start_dt).days > 60:
                print(f"Warning: {yf_interval} data is only available for the last 60 days. Adjusting start date.")
                start_dt = max(start_dt, now - timedelta(days=60))
                if start_dt >= end_dt:
                    print(f"Skipping {yf_interval} - requested date range is outside available data window")
                    continue
            
            # Fetch intraday data
            data = None
            if yf_interval == "1m":
                # For 1m, we need to fetch in chunks
                all_data = []
                chunk_size = timedelta(days=7)
                chunk_start = start_dt
                
                while chunk_start < end_dt:
                    chunk_end = min(chunk_start + chunk_size, end_dt)
                    try:
                        chunk_data = yf.download(
                            "SPY", 
                            start=chunk_start.strftime('%Y-%m-%d'),
                            end=chunk_end.strftime('%Y-%m-%d'),
                            interval=yf_interval
                        )
                        if not chunk_data.empty:
                            all_data.append(chunk_data)
                    except Exception as e:
                        print(f"Error downloading chunk: {e}")
                    
                    chunk_start = chunk_end
                
                if all_data:
                    data = pd.concat(all_data)
                else:
                    print(f"No {yf_interval} data available")
                    continue
            else:
                # For other intervals, download in one go
                data = yf.download(
                    "SPY", 
                    start=start_dt.strftime('%Y-%m-%d'),
                    end=end_dt.strftime('%Y-%m-%d'),
                    interval=yf_interval
                )
            
            if data.empty:
                print(f"No {yf_interval} data available")
                continue
                
            # Get daily data for reference
            daily_data = yf.download(
                "SPY", 
                start=start_date, 
                end=end_date, 
                interval="1d"
            )
            
            if daily_data.empty:
                print("No daily reference data available")
                continue
                
            # Extract date from datetime index
            data = data.reset_index()
            data['Date'] = data['Datetime'].dt.date
            
            # Calculate price ranges for each bar (simple approach)
            data['PriceRange'] = data['High'] - data['Low']
            
            # Initialize results storage
            interval_results = {
                'increase': {0.1: [], 0.5: [], 1.0: [], 2.0: [], 5.0: []},
                'decrease': {0.1: [], 0.5: [], 1.0: [], 2.0: [], 5.0: []}
            }
            
            # Process each date
            for date, group in data.groupby('Date'):
                try:
                    # Find previous day's close
                    date_ts = pd.Timestamp(date)
                    prev_days = daily_data.index[daily_data.index < date_ts]
                    
                    if len(prev_days) == 0:
                        continue  # Skip if no previous day
                        
                    prev_day = prev_days[-1]
                    prev_close = daily_data.loc[prev_day, 'Close']
                    
                    # Handle if prev_close is a Series
                    if isinstance(prev_close, pd.Series):
                        prev_close = prev_close.iloc[0]
                        
                    # Simply count occurrences for each threshold
                    for pct in [0.1, 0.5, 1.0, 2.0, 5.0]:
                        threshold = prev_close * (pct / 100)  # Convert percentage to decimal
                        # Option 2: Correct calculation from percentage to decimal

                        
                        # For each bar, check if price range exceeds threshold
                        range_exceeds_threshold = (group['PriceRange'] > threshold).sum()
                        
                        # Store the count
                        interval_results['increase'][pct].append(range_exceeds_threshold)
                        interval_results['decrease'][pct].append(range_exceeds_threshold)
                        
                except Exception as e:
                    print(f"Error processing date {date}: {e}")
                    continue
            
            # Calculate statistics
            stats = {'increase': {}, 'decrease': {}}
            
            for direction in ['increase', 'decrease']:
                for threshold, counts in interval_results[direction].items():
                    if counts:
                        stats[direction][threshold] = {
                            'min': min(counts),
                            'max': max(counts),
                            'avg': sum(counts) / len(counts),
                            'median': np.median(counts),
                            'std': np.std(counts),
                            'count': len(counts)
                        }
                    else:
                        stats[direction][threshold] = {
                            'min': 0, 'max': 0, 'avg': 0, 'median': 0, 'std': 0, 'count': 0
                        }
            
            results[interval] = {
                'stats': stats,
                'raw_data': interval_results
            }
            
        except Exception as e:
            print(f"Error analyzing {interval}-minute interval: {e}")
            continue
    
    return results

def display_results(results):
    """
    Display the analysis results in a readable format.
    
    Parameters:
    -----------
    results : dict
        Analysis results returned by analyze_spy_price_movements
    """
    if not results:
        print("No results to display")
        return
        
    for interval, interval_data in results.items():
        print(f"\n{'='*80}")
        print(f"Results for {interval}-minute interval")
        print(f"{'='*80}")
        
        stats = interval_data['stats']
        
        print("\nPrice Increases:")
        print(f"{'Threshold':<10} {'Min':<8} {'Max':<8} {'Avg':<8} {'Median':<8} {'StdDev':<8} {'Days':<8}")
        print("-" * 60)
        
        for threshold in sorted(stats['increase'].keys()):
            threshold_stats = stats['increase'][threshold]
            print(f"{threshold}%{'':<5} {threshold_stats['min']:<8.1f} {threshold_stats['max']:<8.1f} "
                  f"{threshold_stats['avg']:<8.2f} {threshold_stats['median']:<8.1f} "
                  f"{threshold_stats['std']:<8.2f} {threshold_stats['count']:<8}")
        
        print("\nPrice Decreases:")
        print(f"{'Threshold':<10} {'Min':<8} {'Max':<8} {'Avg':<8} {'Median':<8} {'StdDev':<8} {'Days':<8}")
        print("-" * 60)
        
        for threshold in sorted(stats['decrease'].keys()):
            threshold_stats = stats['decrease'][threshold]
            print(f"{threshold}%{'':<5} {threshold_stats['min']:<8.1f} {threshold_stats['max']:<8.1f} "
                  f"{threshold_stats['avg']:<8.2f} {threshold_stats['median']:<8.1f} "
                  f"{threshold_stats['std']:<8.2f} {threshold_stats['count']:<8}")

def plot_results(results):
    """
    Create visualizations of the analysis results.
    
    Parameters:
    -----------
    results : dict
        Analysis results returned by analyze_spy_price_movements
    """
    if not results:
        print("No results to plot")
        return
        
    try:
        # Set up the plot data
        intervals = list(results.keys())
        thresholds = [0.1, 0.5, 1.0, 2.0, 5.0]
        
        # Collect data for plotting
        avg_increases = []
        avg_decreases = []
        
        for interval in intervals:
            inc_avgs = [results[interval]['stats']['increase'][t]['avg'] for t in thresholds]
            dec_avgs = [results[interval]['stats']['decrease'][t]['avg'] for t in thresholds]
            avg_increases.append(inc_avgs)
            avg_decreases.append(dec_avgs)
            
        # Convert to numpy arrays
        avg_increases = np.array(avg_increases).T
        avg_decreases = np.array(avg_decreases).T
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Bar width
        x = np.arange(len(intervals))
        width = 0.15
        
        # Plot increases
        for i, threshold in enumerate(thresholds):
            ax1.bar(x + (i-2)*width, avg_increases[i], width, label=f"{threshold}%")
        
        ax1.set_title('Average Daily Price Increases by Threshold and Time Interval')
        ax1.set_xlabel('Time Interval (minutes)')
        ax1.set_ylabel('Average Count per Day')
        ax1.set_xticks(x)
        ax1.set_xticklabels(intervals)
        ax1.legend(title='Threshold')
        
        # Plot decreases
        for i, threshold in enumerate(thresholds):
            ax2.bar(x + (i-2)*width, avg_decreases[i], width, label=f"{threshold}%")
        
        ax2.set_title('Average Daily Price Decreases by Threshold and Time Interval')
        ax2.set_xlabel('Time Interval (minutes)')
        ax2.set_ylabel('Average Count per Day')
        ax2.set_xticks(x)
        ax2.set_xticklabels(intervals)
        ax2.legend(title='Threshold')
        
        plt.tight_layout()
        plt.savefig('spy_price_movements.png')
        plt.close()
        
    except Exception as e:
        print(f"Error creating plot: {e}")
        
def main():
    """
    Main function to run the analysis.
    """
    # Default parameters for demonstration
    # Adjust these dates as needed
    start_date = '2025-03-01'  # Start date
    end_date = '2025-04-16'    # End date
    
    print(f"Current date: {datetime.now().strftime('%Y-%m-%d')}")
    
    # List of intervals to analyze in minutes
    intervals = [60, 30, 15, 5, 1]
    
    try:
        # Run the analysis
        print(f"Analyzing SPY price movements from {start_date} to {end_date}...")
        results = analyze_spy_price_movements(start_date, end_date, intervals)
        
        if not results:
            print("No results were obtained. Please check data availability or adjust date range.")
            return
        
        # Display the results
        display_results(results)
        
        # Visualize the results if we have data for at least one interval
        if results:
            print("\nGenerating visualizations...")
            try:
                plot_results(results)
            except Exception as e:
                print(f"Error generating visualizations: {e}")
        
        print("\nAnalysis complete!")
    except Exception as e:
        print(f"An error occurred during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()