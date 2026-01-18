

# generate_options_data(spot_5min, futures_5min)
from data_generator import generate_synthetic_data
from options_generator import generate_options_data
import pandas as pd

# 1. Generate / load spot and futures
spot_5min, futures_5min = generate_synthetic_data("data/NIFTY 50_minute.csv")

# 2. Generate options data
generate_options_data(spot_5min, futures_5min)
