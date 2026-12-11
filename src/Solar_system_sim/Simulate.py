from multiprocessing import process
from pathlib import Path
from math import hypot
import numpy as np
import pandas as pd
from tqdm import tqdm
from packs.astro import AU, DAY, Body, compute_gravity # type: ignore

# Exact J2000.0 (2000-Jan-01 12:00 TDB) Solar System Barycentric State Vectors
# Positions in AU -> converted to meters (* AU)
# Velocities in AU/day -> converted to m/s (* AU / DAY)
# Note: Earth uses Earth-Moon Barycenter (EMB) mass & vectors for 8-planet precision.

bodies: list[Body] = [
    Body(
        "Sun", "#ffff00ff", 1.98847e30, 1392700e3,
        np.array([-0.007139143823155, -0.002792014474393,  0.000206186812945]) * AU,
        np.array([ 0.000005374126483, -0.000007410984863, -0.000000094238867]) * AU / DAY
    ),
    Body(
        "Mercury", "#b7b7b7", 0.33011e24, 4879e3,
        np.array([-0.147867141546078, -0.446696351181909, -0.023139729150226]) * AU,
        np.array([ 0.021174252546141, -0.007105298809702, -0.002522813537433]) * AU / DAY
    ),
    Body(
        "Venus", "#e0c080", 4.8675e24, 12104e3,
        np.array([-0.725769049669422, -0.025295772348288,  0.041377710018083]) * AU,
        np.array([ 0.000518830820656, -0.020313363890032, -0.000307190024943]) * AU / DAY
    ),
    Body(
        "Earth", "#4da6ff", 6.0458e24, 12756e3,  # Earth-Moon Barycenter
        np.array([-0.175664180259217,  0.965991285051660,  0.000202062472512]) * AU,
        np.array([-0.017228571574078, -0.003015071261190, -0.000000055794139]) * AU / DAY
    ),
    Body(
        "Mars", "#ff5533", 0.64171e24, 6792e3,
        np.array([ 1.383221920592259, -0.023801681845873, -0.034411898722845]) * AU,
        np.array([ 0.000752095516724,  0.015186144248086,  0.000299728826797]) * AU / DAY
    ),
    Body(
        "Jupiter", "#d9b38c", 1898.19e24, 142984e3,
        np.array([ 3.996320985086839,  2.932561085199018, -0.101616779407741]) * AU,
        np.array([-0.004558384775101,  0.006439860224322,  0.000075490935613]) * AU / DAY
    ),
    Body(
        "Saturn", "#e8d7a8", 568.34e24, 120536e3,
        np.array([ 6.401427585258080,  6.565258665301508, -0.368923561731317]) * AU,
        np.array([-0.004286299446246,  0.003884969238554,  0.000102568964362]) * AU / DAY
    ),
    Body(
        "Uranus", "#66ccff", 86.813e24, 51118e3,
        np.array([14.423371679799760, -13.738477465900890, -0.237940693253973]) * AU,
        np.array([ 0.002684369974636,  0.002664681906779, -0.000024831572983]) * AU / DAY
    ),
    Body(
        "Neptune", "#3366ff", 102.413e24, 49528e3,
        np.array([16.803619572529350, -24.995443483249030,  0.127462739236324]) * AU,
        np.array([ 0.002584781379396,  0.001776113517488, -0.000096240344522]) * AU / DAY
    ),
]

# IMPORTANT: Compute initial acceleration at t = 0 BEFORE the loop begins!
compute_gravity(bodies, use_1pn=True)

dt = 3600.0  # 1-hour physics time-step (in seconds)
STEPS_PER_RECORD = 12  # Record data every 12 hours (matches your original CSV cadence)
TOTAL_RECORDS = 365 * 20 * 2  # 20 years (Jan 1, 2000 -> Jan 1, 2020)

TIME_ELAPSED = 0.0
records = []

for step_idx in tqdm(range(TOTAL_RECORDS), desc="Simulating Orbits", unit="record"):
    for _ in range(STEPS_PER_RECORD):
        TIME_ELAPSED += dt
        for b in bodies:
            b.update_position(dt)
        compute_gravity(bodies, use_1pn=True)
        for b in bodies:
            b.update_velocity(dt)

    sun, earth, mars = bodies[0], bodies[3], bodies[4]

    record = {
        "time_s": TIME_ELAPSED,
        "days_since_j2000": TIME_ELAPSED / DAY,
        "sun_x": sun.pos[0],
        "sun_y": sun.pos[1],
        "sun_z": sun.pos[2],
        "earth_x": earth.pos[0],
        "earth_y": earth.pos[1],
        "earth_z": earth.pos[2],
        "mars_x": mars.pos[0],
        "mars_y": mars.pos[1],
        "mars_z": mars.pos[2],
        "earth_sun_distance_m": np.linalg.norm(earth.pos - sun.pos),
        "earth_mars_distance_m": np.linalg.norm(earth.pos - mars.pos),
    }
    records.append(record)

df = pd.DataFrame(records)
output_path = Path(__file__).with_name("earth_mars_data.csv")
df.to_csv(output_path, index=False)

min_dist_km = df["earth_mars_distance_m"].min() / 1e3
max_dist_km = df["earth_mars_distance_m"].max() / 1e3
print(f"Saved simulation data to {output_path}")
print(f"2000-2020 Closest Approach: {min_dist_km:,.0f} km (NASA Truth: ~55,758,000 km on Aug 27, 2003)")
print(f"2000-2020 Furthest Distance: {max_dist_km:,.0f} km (NASA Truth: ~401,300,000 km)")
