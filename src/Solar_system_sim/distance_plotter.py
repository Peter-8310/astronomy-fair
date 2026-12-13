from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

data_path = Path(__file__).with_name("earth_mars_data.csv")
plot_path = Path(__file__).with_name("earth_mars_distance.png")
data = pd.read_csv(data_path)

start_time = pd.Timestamp("2000-01-01 12:00:00")
time = start_time + pd.to_timedelta(data["time_s"], unit="s")
distance_million_km = data["earth_mars_distance_m"]
min_distance = distance_million_km.min()
max_distance = distance_million_km.max()

print(f"Min Earth-Mars distance: {min_distance/1e9} million km")
print(f"Max Earth-Mars distance: {max_distance/1e9} million km")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time, distance_million_km, label="Earth-Mars distance")
ax.plot(
    time,
    np.full(time.shape, min_distance),
    linestyle="--",
    label=f"Minimum: {min_distance/1e9:.2f} million km",
)
ax.plot(
    time,
    np.full(time.shape, max_distance),
    linestyle="--",
    label=f"Maximum: {max_distance/1e9:.2f} million km",
)
ax.set(
    title="Earth-Mars Distances Over Time",
    xlabel="Year",
    ylabel="Distance (m)",
)
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
fig.legend(loc="outside right upper")
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()