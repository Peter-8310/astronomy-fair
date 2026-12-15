from concurrent.futures import ProcessPoolExecutor
from multiprocessing import current_process
from multiprocessing.util import Finalize

import astropy.units as u
import numpy as np
import pandas as pd
from poliastro.bodies import Sun
from poliastro.iod.izzo import lambert
from poliastro.twobody import Orbit
from poliastro.twobody.propagation import propagate
from scipy.integrate import solve_ivp
from tqdm import tqdm

_r_earth: np.ndarray
_r_mars: np.ndarray
_v_earth: np.ndarray
_v_mars: np.ndarray
_time_s: np.ndarray


def _log_worker_finish():
    worker = current_process()
    print(f"{worker.name} (pid={worker.pid}) finished", flush=True)


def _initialize_worker(r_earth, r_mars, v_earth, v_mars, time_s):
    global _r_earth, _r_mars, _v_earth, _v_mars, _time_s
    _r_earth = r_earth
    _r_mars = r_mars
    _v_earth = v_earth
    _v_mars = v_mars
    _time_s = time_s
    worker = current_process()
    print(f"{worker.name} (pid={worker.pid}) started", flush=True)
    Finalize(None, _log_worker_finish, exitpriority=0)


def _solve_candidate(i: int, j: int):
    tof = (_time_s[j] - _time_s[i]) * u.s
    r_earth = _r_earth[i] * u.m
    r_mars = _r_mars[j] * u.m
    v_earth = _v_earth[i] * (u.m / u.s)
    v_mars = _v_mars[j] * (u.m / u.s)

    v1, v2 = next(lambert(Sun.k, r_earth, r_mars, tof))
    total_dv = np.linalg.norm(v1 - v_earth) + np.linalg.norm(v_mars - v2)
    return tof, total_dv, v1


def _evaluate_candidate(i: int, j: int) -> tuple[float, float, float, float]:
    tof, total_dv, v1 = _solve_candidate(i, j)
    r_earth = _r_earth[i] * u.m
    orb = Orbit.from_vectors(Sun, r_earth, v1)
    sample_times = np.linspace(0.0, tof.to_value(u.s), 500) * u.s
    try:
        pts = np.array(
            [
                propagate(orb, t, numiter=1000, rtol=1e-8).r.to_value(u.m)
                for t in sample_times
            ]
        )
    except RuntimeError:
        mu = Sun.k.to_value(u.m**3 / u.s**2)
        initial_state = np.concatenate(
            (orb.r.to_value(u.m), orb.v.to_value(u.m / u.s))
        )

        def two_body_derivative(_, state):
            position = state[:3]
            velocity = state[3:]
            acceleration = np.multiply(
                position, -(mu / np.linalg.norm(position) ** 3)
            )
            return np.concatenate((velocity, acceleration))

        trajectory = solve_ivp(
            two_body_derivative,
            (0.0, tof.to_value(u.s)),
            initial_state,
            t_eval=sample_times.to_value(u.s),
            method="DOP853",
            rtol=1e-9,
            atol=1e-3,
        )
        if not trajectory.success:
            raise RuntimeError(
                f"Trajectory integration failed for launch index {i}, arrival index {j}: "
                f"{trajectory.message}"
            )
        pts = trajectory.y[:3].T
    pts = pts * u.m
    distance = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))

    return (
        tof.to_value(u.day),
        total_dv.to_value(u.m / u.s),
        distance.to_value(u.m),
        distance.to_value(u.au),
    )


def _evaluate_launch(
    i: int,
) -> tuple[int, tuple[float, float, float, float] | None]:
    best_dv = np.inf * (u.m / u.s)
    best_j = None

    for step in range(360, 641, 2):
        j = i + step
        if j >= len(_r_earth):
            break
        _, total_dv, _ = _solve_candidate(i, j)
        if total_dv < best_dv:
            best_dv = total_dv
            best_j = j

    if best_j is None:
        return i, None
    return i, _evaluate_candidate(i, best_j)


def main():
    df = pd.read_csv("earth_mars_data.csv")
    r_earth = (
        df[["earth_x", "earth_y", "earth_z"]].values
        - df[["sun_x", "sun_y", "sun_z"]].values
    )
    r_mars = (
        df[["mars_x", "mars_y", "mars_z"]].values
        - df[["sun_x", "sun_y", "sun_z"]].values
    )

    v_earth = np.gradient(r_earth, 43200.0, axis=0)
    v_mars = np.gradient(r_mars, 43200.0, axis=0)

    phase_deg = np.degrees(
        (
            np.arctan2(r_mars[:, 1], r_mars[:, 0])
            - np.arctan2(r_earth[:, 1], r_earth[:, 0])
        )
        % (2 * np.pi)
    )
    cand = np.where((phase_deg >= 30) & (phase_deg <= 60))[0]
    windows = np.split(cand, np.where(np.diff(cand) > 10)[0] + 1)
    is_window = (phase_deg >= 30) & (phase_deg <= 60)
    window_ids = np.full(len(df), np.nan)
    for window_idx, window in enumerate(windows, 1):
        window_ids[window] = window_idx

    tasks = range(len(df))
    flights = []

    if len(df):
        with ProcessPoolExecutor(
            initializer=_initialize_worker,
            initargs=(
                r_earth,
                r_mars,
                v_earth,
                v_mars,
                df["time_s"].to_numpy(),
            ),
        ) as executor:
            evaluated = executor.map(_evaluate_launch, tasks, chunksize=1)
            for i, best_flight in tqdm(
                evaluated,
                total=len(tasks),
                desc="Evaluating every input date",
                unit="date",
            ):
                tof_days, total_dv, distance_m, distance_au = (
                    best_flight if best_flight is not None else (np.nan,) * 4
                )
                flights.append(
                    {
                        "window": window_ids[i],
                        "launch_day_j2000": df["days_since_j2000"].iloc[i],
                        "tof_days": tof_days,
                        "total_dv_m/s": total_dv,
                        "distance_m": distance_m,
                        "distance_au": distance_au,
                        "is_window": bool(is_window[i]),
                    }
                )

    flights_telem = pd.DataFrame(flights)
    valid_window_flights = flights_telem.loc[
        flights_telem["window"].notna() & flights_telem["total_dv_m/s"].notna()
    ]
    best_windows = valid_window_flights.loc[
        valid_window_flights.groupby("window")["total_dv_m/s"].idxmin(),
        [
            "window",
            "launch_day_j2000",
            "tof_days",
            "total_dv_m/s",
            "distance_m",
            "distance_au",
        ],
    ]

    print(f"Flight records: {len(flights_telem):,}")
    valid_count = flights_telem["total_dv_m/s"].notna().sum()
    print(f"Records with a valid arrival ephemeris: {valid_count:,}")
    print("Best transfer per launch window:")
    print(best_windows.to_string(index=False))
    best_windows.to_csv("earth_mars_hohmann_best.csv", index=False)
    flights_telem.to_csv("earth_mars_hohmann.csv", index=False)
    print(
        "Data saved to the file <earth_mars_hohmann.csv> "
        "and <earth_mars_hohmann_best.csv>"
    )


if __name__ == "__main__":
    main()
