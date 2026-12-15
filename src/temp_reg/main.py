from pid_rs import PID #type: ignore

pid = PID(kp=1.2, ki=0.5, kd=0.05, target=50.0, max_out=100.0, min_out=0.0)
current = 20.0
dt = 0.05

for i in range(350):
    output = pid.get_pid_error(current, dt)
    current += (output * dt) - 0.2
    print(f"Iteration: {i} Out: {output:.2f} | Current: {current:.2f}")