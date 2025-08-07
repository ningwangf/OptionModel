import pytz
from datetime import datetime, time

# Define Eastern timezone
eastern = pytz.timezone('US/Eastern')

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
# Exit the loop