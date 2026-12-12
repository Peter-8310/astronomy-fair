from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

data_path = Path(__file__).with_name("earth_mars_data.csv")
plot_path = Path(__file__).with_name("earth_mars_distance.png")
data = pd.read_csv(data_path)

time_days = data["time_s"] / (24 * 60 * 60)
earth_sun_distance_million_km = data["earth_sun_distance_m"] / 1e9

print(f"Min Earth-Sun distance (Perihelion): {earth_sun_distance_million_km.min()} million km")
print(f"Max Earth-Sun distance (Aphelion): {earth_sun_distance_million_km.max()} million km")

min_distance = earth_sun_distance_million_km.min()
max_distance = earth_sun_distance_million_km.max()

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_days, earth_sun_distance_million_km, label="Earth-Sun")

ax.plot(
    time_days,
    np.full(time_days.shape, min_distance),
    linestyle="--",
    label=f"Perihelion: {min_distance:.2f} million km",
)

ax.plot(
    time_days,
    np.full(time_days.shape, max_distance),
    linestyle="--",
    label=f"Aphelion: {max_distance:.2f} million km",
)
ax.set(
    title="Earth-Mars Distances Over the years 2000 - 2020 from simulation",
    xlabel="Time since year 2000 (days)",
    ylabel="Distance (million km)",
)
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()