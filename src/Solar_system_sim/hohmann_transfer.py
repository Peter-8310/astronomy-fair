from concurrent.futures import ProcessPoolExecutor
from multiprocessing import current_process
from multiprocessing.util import Finalize

import astropy.units as u
import numpy as np
import pandas as pd
from poliastro.bodies import Sun
from poliastro.iod.izzo import lambert
from poliastro.twobody import Orbit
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


def _evaluate_candidate(i: int, j: int) -> tuple[float, float, float, float]:
    tof = (_time_s[j] - _time_s[i]) * u.s
    r_earth = _r_earth[i] * u.m
    r_mars = _r_mars[j] * u.m
    v_earth = _v_earth[i] * (u.m / u.s)
    v_mars = _v_mars[j] * (u.m / u.s)

    v1, v2 = next(lambert(Sun.k, r_earth, r_mars, tof))
    total_dv = np.linalg.norm(v1 - v_earth) + np.linalg.norm(v_mars - v2)

    orb = Orbit.from_vectors(Sun, r_earth, v1)
    sample_times = np.linspace(0.0, tof.to_value(u.s), 500) * u.s
    pts = np.array([orb.propagate(t).r.to_value(u.m) for t in sample_times]) * u.m
    distance = np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))

    return (
        tof.to_value(u.day),
        total_dv.to_value(u.m / u.s),
        distance.to_value(u.m),
        distance.to_value(u.au),
    )


def _evaluate_launch(
    task: tuple[int, int],
) -> tuple[int, int, list[tuple[float, float, float, float]]]:
    window_idx, i = task
    records = []

    for step in range(360, 641, 2):
        j = i + step
        if j >= len(_r_earth):
            break
        records.append(_evaluate_candidate(i, j))

    return window_idx, i, records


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

    tasks = [
        (window_idx, int(i))
        for window_idx, window in enumerate(windows, 1)
        for i in window[::4]
    ]
    window_results = {
        window_idx: {"best_dv": np.inf, "best": None}
        for window_idx in range(1, len(windows) + 1)
    }
    flights = []

    if tasks:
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
            for window_idx, i, records in tqdm(
                evaluated,
                total=len(tasks),
                desc="Evaluating launch dates",
                unit="launch",
            ):
                window_result = window_results[window_idx]
                launch_day = df["days_since_j2000"].iloc[i]

                for tof_days, total_dv, distance_m, distance_au in records:
                    is_window = total_dv < window_result["best_dv"]
                    flight = {
                        "window": window_idx,
                        "launch_day_j2000": launch_day,
                        "tof_days": tof_days,
                        "total_dv_m/s": total_dv,
                        "distance_m": distance_m,
                        "distance_au": distance_au,
                        "is_window": is_window,
                    }
                    flights.append(flight)

                    if is_window:
                        window_result["best_dv"] = total_dv
                        window_result["best"] = {
                            "window": window_idx,
                            "launch_day_j2000": launch_day,
                            "tof_days": tof_days,
                            "total_dv_m/s": total_dv,
                            "distance_m": distance_m,
                            "distance_au": distance_au,
                        }

    results = [
        result["best"]
        for result in window_results.values()
        if result["best"] is not None
    ]

    best_windows = pd.DataFrame(results)
    flights_telem = pd.DataFrame(flights)

    print("Travel windows: ")
    print(best_windows)
    print("Distances: ")
    print(flights_telem)
    best_windows.to_csv("earth_mars_hohmann_best.csv", index=False)
    flights_telem.to_csv("earth_mars_hohmann.csv", index=False)
    print(
        "Data saved to the file <earth_mars_hohmann.csv> "
        "and <earth_mars_hohmann_best.csv>"
    )


if __name__ == "__main__":
    main()
