from pid_rs import PID

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

pid = PID(kp=1.2, ki=0.05, kd=3.5, target=50.0, max_out=100.0, min_out=0.0)

def target_at(t: float) -> float:
    return 50.0 + 10.0 * np.sin(2 * np.pi * 0.1 * t)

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
        "Target":target_at(0),
        "Error":pid.get_error(position)
}]

for i in range(1000):
    t += dt
    target = target_at(t)
    pid.set_target(target)

    output = pid.get_pid_error(position, dt)
    position, velocity = model(dt, output, position, velocity)
    
    vals.append({
        "PID out":output,
        "Time":t,
        "Pos":position,
        "Target":target,
        "Error":pid.get_error(position)
    })

df = pd.DataFrame(vals)

print(df)

fig, ax = plt.subplots(2, 1)

ax[0].plot(df["Time"], df["Pos"], label="Height")
ax[0].plot(df["Time"], df["Target"], label="Target")
ax[0].set(
    title = "PID control simple gravitational kinematics simulation",
    xlabel = "time (s)",
    ylabel = "height (m)"
)


ax[1].plot(df["Time"], df["Error"], color="red", label="Error")
ax[1].plot(df["Time"], df["PID out"], color="green", label="PID Output")
ax[1].set(
    xlabel = "time (s)",
    ylabel = "height (m)"
)

ax[0].legend()
ax[1].legend()
ax[0].grid(True, alpha=0.3)
ax[1].grid(True, alpha=0.3)
fig.tight_layout()
plt.show()

fig.savefig(fname="PID control.png")
