import astropy.units as u
import numpy as np
import pandas as pd
from poliastro.bodies import Sun
from poliastro.iod.izzo import lambert
from poliastro.twobody import Orbit
from tqdm import tqdm

df = pd.read_csv("earth_mars_data.csv")
r_earth = (df[["earth_x", "earth_y", "earth_z"]].values - df[["sun_x", "sun_y", "sun_z"]].values) * u.m
r_mars = (df[["mars_x", "mars_y", "mars_z"]].values - df[["sun_x", "sun_y", "sun_z"]].values) * u.m

v_earth = np.gradient(r_earth.value, 43200.0, axis=0) * (u.m / u.s)
v_mars = np.gradient(r_mars.value, 43200.0, axis=0) * (u.m / u.s)

phase_deg = np.degrees(
    (np.arctan2(r_mars[:, 1].value, r_mars[:, 0].value) - np.arctan2(r_earth[:, 1].value, r_earth[:, 0].value))
    % (2 * np.pi)
)
cand = np.where((phase_deg >= 30) & (phase_deg <= 60))[0]
windows = np.split(cand, np.where(np.diff(cand) > 10)[0] + 1)

results = []
for w_idx, win in tqdm(enumerate(windows, 1), total=len(windows), desc="Calculating windows", unit="task", position=1):
    best_dv = np.inf * (u.m / u.s)
    best = {}

    for i in win[::4]:
        for step in tqdm(range(360, 641, 2), desc="Finding possible windows", unit="window", position=0, leave=False):
            j = i + step
            if j >= len(df):
                break
            tof = (df["time_s"].iloc[j] - df["time_s"].iloc[i]) * u.s

            v1, v2 = next(lambert(Sun.k, r_earth[i], r_mars[j], tof))
            total_dv = np.linalg.norm(v1 - v_earth[i]) + np.linalg.norm(v_mars[j] - v2)

            if total_dv < best_dv:
                orb = Orbit.from_vectors(Sun, r_earth[i], v1)
                sample_times = np.linspace(0.0, tof.to_value(u.s), 500) * u.s
                pts = np.array([orb.propagate(t).r.to_value(u.m) for t in sample_times]) * u.m
                dist = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))

                best_dv = total_dv
                best = {
                    "window": w_idx,
                    "launch_day_j2000": df["days_since_j2000"].iloc[i],
                    "tof_days": tof.to_value(u.day),
                    "total_dv_m/s": total_dv.to_value(u.m / u.s),
                    "distance_m": dist.to_value(u.m),
                    "distance_au": dist.to_value(u.au),
                }

    if "window" in best:
        results.append(best)

values = pd.DataFrame(results)
print(values)
values.to_csv("earth_mars_hohmann.csv", index=False)
