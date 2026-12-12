from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

data_path = Path(__file__).with_name("earth_mars_data.csv")
plot_path = Path(__file__).with_name("earth_mars_distance.png")
data = pd.read_csv(data_path)

time_days = data["time_s"] / (24 * 60 * 60)
distance_million_km = data["earth_mars_distance_m"] / 1e9
min_distance = distance_million_km.min()
max_distance = distance_million_km.max()

print(f"Min Earth-Mars distance: {min_distance} million km")
print(f"Max Earth-Mars distance: {max_distance} million km")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_days, distance_million_km, label="Earth-Mars distance")
ax.plot(
    time_days,
    np.full(time_days.shape, min_distance),
    linestyle="--",
    label=f"Minimum: {min_distance:.2f} million km",
)
ax.plot(
    time_days,
    np.full(time_days.shape, max_distance),
    linestyle="--",
    label=f"Maximum: {max_distance:.2f} million km",
)
ax.set(
    title="Earth-Mars Distances Over Time",
    xlabel="Time since year 2000 (days)",
    ylabel="Distance (million km)",
)
fig.legend(loc="outside right upper")
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()