from pid_rs import PID

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

pid = PID(kp=1.2, ki=0.05, kd=3.5, target=50.0, max_out=100.0, min_out=0.0)

position = 0.0
velocity = 0.0
dt = 0.05

t = 0

def model(dt, inp, pos, vel):
    accel = inp - 9.8
    vel += accel * dt
    pos += vel * dt + 0.5 * accel * (dt ** 2)
    return pos, vel

vals:list[dict[str, float]] = [{
        "PID out":0.0,
        "Time":t,
        "Pos":position,
        "Error":pid.get_error(position)
}]

for i in range(400):
    output = pid.get_pid_error(position, dt)
    position, velocity = model(dt, output, position, velocity)
    vals.append({
        "PID out":output,
        "Time":t,
        "Pos":position,
        "Error":pid.get_error(position)
    })
    t += dt

df = pd.DataFrame(vals)

print(df)
fig, ax = plt.subplots(1, 1)

ax.plot(df["Time"], df["Pos"], label="Height")

ax.plot(df["Time"], np.full(df["Time"].shape, 50), label=f"Target: 50m")

ax.set(
    title = "PID simple gravitational kinematics simulation",
    xlabel = "time (s)",
    ylabel = "height (m)"
)

fig.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
plt.show()