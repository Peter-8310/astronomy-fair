from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

data_path = Path(__file__).with_name("earth_mars_data.csv")
plot_path = Path(__file__).with_name("earth_mars_distance.png")
data = pd.read_csv(data_path)

data = data[data["time_s"] <= 24 * 60 * 60*2000]

time_days = data["time_s"] / (24 * 60 * 60)
distance_million_km = data["earth_mars_distance_m"] / 1e9

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_days, distance_million_km)
ax.set(
    title="Earth-Mars Distance Over Time",
    xlabel="Time (days)",
    ylabel="Distance (million km)",
)
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()