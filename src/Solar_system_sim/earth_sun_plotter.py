from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

data_path = Path(__file__).with_name("earth_mars_data.csv")
plot_path = Path(__file__).with_name("earth_mars_distance.png")
data = pd.read_csv(data_path)

time_days = data["time_s"] / (24 * 60 * 60)
earth_sun_distance_million_km = data["earth_sun_distance_m"] / 1e9

print(f"Min Earth-Sun distance: {earth_sun_distance_million_km.min()} million km")
print(f"Max Earth-Sun distance: {earth_sun_distance_million_km.max()} million km")

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(time_days, earth_sun_distance_million_km, label="Earth-Sun")
ax.set(
    title="Earth-Sun and Earth-Mars Distances Over Time",
    xlabel="Time (days)",
    ylabel="Distance (million km)",
)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()