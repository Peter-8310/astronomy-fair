# all values are in SI units

from packs.astro import AU, Body, compute_gravity
from math import hypot
from pathlib import Path
import pprint
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

bodies:list[Body] = [
    Body("Sun", "#ffff00ff",   1.98847e30, 1392700, [0.0, 0.0],      [0.0, 0.0]),

    Body("Mercury",  '#b7b7b7', 0.33e24,  4879,    [57.9e9, 0.0],   [0.0, 47.4e3]),
    Body("Venus",    '#e0c080', 4.872e24, 12104,   [108.2e9, 0.0],  [0.0, -35.0e3]),
    Body("Earth",    '#4da6ff', 5.972e24, 12756,   [AU, 0.0],       [0.0, 29.78e3]),
    Body("Moon",     "#969696", 0.073e24,  3475,   [AU+384e6,0]  ,  [0.0, 29.78e3+1.022e3]),
    Body("Mars",     '#ff5533', 6.42e24,   6792,   [227.9e9, 0.0],  [0.0, 24.1e3]),
    Body("Jupiter",  '#d9b38c', 1898e24, 142984,   [778.6e9, 0.0],  [0.0, 13.1e3]),
    Body("Saturn",   '#e8d7a8', 568e24,  120536,   [1433.5e9, 0.0], [0.0, 9.7e3]),
    Body("Uranus",   '#66ccff', 96.8e24,  51118,   [2872.5e9, 0.0], [0.0, -6.8e3]),
    Body("Neptune",  '#3366ff', 102e24,   49528,   [4495.1e9, 0.0], [0.0, 5.4e3]),
]


dt_base = 60*60*12
TIME_SCALE = 1.0
TIME_ELAPSED = 0.0  

# Number of physics steps per frame
steps = int(max(1, TIME_SCALE))

# fractional time step preserved for accuracy
dt_frac = TIME_SCALE / steps  

def state():
    global TIME_SCALE, TIME_ELAPSED

    # Number of physics steps per frame
    steps = int(max(1, TIME_SCALE))

    # fractional time step preserved for accuracy
    dt_frac = TIME_SCALE / steps  

    for _ in range(steps):
        dt = dt_base * dt_frac
        TIME_ELAPSED += dt

        for b in bodies: 
            b.update_position(dt)
        compute_gravity(bodies)
        for b in bodies:
            b.update_velocity(dt)

    return [
        {
            "name":b.name,
            "x": float(b.pos[0]),
            "y": float(b.pos[1]),
            "v_x": float(b.v[0]),
            "v_y": float(b.v[1]),
            "v_total": hypot(float(b.v[0]), float(b.v[1])),
            "a_x": float(b.a[0]),
            "a_y": float(b.a[1]),
            "a_total": hypot(float(b.a[0]), float(b.a[1])),
            "d": b.radius * 2,
            "r": max(1, b.radius / 5000),
            "m": b.m,
            "t":TIME_ELAPSED
        }
        for b in [bodies[3], bodies[5]]
    ]

records = []
for _ in range(365*20*2):
    print(f"t: {TIME_ELAPSED}")
    earth, mars = state()
    record = {"time_s": earth["t"]}
    for name, body in (("earth", earth), ("mars", mars)):
        for key, value in body.items():
            if key not in ("name", "t"):
                record[f"{name}_{key}"] = value
    record["earth_mars_distance_m"] = hypot(
        earth["x"] - mars["x"], earth["y"] - mars["y"]
    )
    records.append(record)

output_path = Path(__file__).with_name("earth_mars_data.csv")
pd.DataFrame(records).to_csv(output_path, index=False)
print(f"Saved simulation data to {output_path}")