from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd

DATA_PATH = Path(__file__).with_name("earth_mars_hohmann.csv")
PLOT_PATH = Path(__file__).with_name("earth_mars_hohmann.png")
J2000_EPOCH = pd.Timestamp("2000-01-01 12:00:00")


def add_window_highlights(ax, data):
    for _, window_data in data.groupby("window", sort=True):
        launch_days = sorted(window_data["launch_day_j2000"].unique())
        if len(launch_days) < 2:
            continue
        highlighted_days = set(
            window_data.loc[window_data["is_window"], "launch_day_j2000"]
        )
        for index, launch_day in enumerate(launch_days):
            if launch_day not in highlighted_days:
                continue
            previous_gap = (
                launch_day - launch_days[index - 1]
                if index > 0
                else launch_days[index + 1] - launch_day
            )
            next_gap = (
                launch_days[index + 1] - launch_day
                if index < len(launch_days) - 1
                else launch_day - launch_days[index - 1]
            )
            column_start = launch_day - previous_gap / 2
            column_end = launch_day + next_gap / 2
            ax.axvspan(
                J2000_EPOCH + pd.to_timedelta(column_start, unit="D"),
                J2000_EPOCH + pd.to_timedelta(column_end, unit="D"),
                color="tab:orange",
                alpha=0.16,
                linewidth=0,
                zorder=0,
            )


def main():
    data = pd.read_csv(DATA_PATH)
    valid_data = data.dropna(
        subset=["tof_days", "total_dv_m/s", "distance_m"]
    )
    launch_dates = J2000_EPOCH + pd.to_timedelta(
        valid_data["launch_day_j2000"], unit="D"
    )
    average_by_launch_date = (
        valid_data.groupby("launch_day_j2000", as_index=False)["total_dv_m/s"]
        .mean()
        .sort_values(by="launch_day_j2000")
    ) # type: ignore
    average_by_window = (
        valid_data.loc[valid_data["window"].notna()]
        .groupby("window")
        .agg(
            launch_day_j2000=("launch_day_j2000", "mean"),
            mean_total_dv_m_s=("total_dv_m/s", "mean"),
        )
        .sort_values("launch_day_j2000")
    ) #type:ignore
    average_dates = J2000_EPOCH + pd.to_timedelta(
        average_by_launch_date["launch_day_j2000"], unit="D"
    )
    average_window_dates = J2000_EPOCH + pd.to_timedelta(
        average_by_window["launch_day_j2000"], unit="D"
    )

    window_highlight = Patch(
        facecolor="tab:orange",
        alpha=0.16,
        label="Launch windows",
    )

    fig, (tof_ax, dv_ax, distance_ax) = plt.subplots(
        nrows=3,
        ncols=1,
        sharex=True,
        figsize=(13, 13),
    )
    fig.suptitle("Earth-Mars Transfer Metrics by Launch Date")
    add_window_highlights(tof_ax, data)
    tof_line, = tof_ax.plot(
        launch_dates,
        valid_data["tof_days"],
        color="tab:blue",
        linewidth=0.8,
        label="Flight time per launch date",
        marker=".",
        zorder=3,
        markersize=0.5
    )

    add_window_highlights(dv_ax, data)
    average_dv_line, = dv_ax.plot(
        average_dates,
        average_by_launch_date["total_dv_m/s"],
        color="tab:orange",
        marker=".",
        linewidth=0.8,
        label="Average Δv per launch date (one candidate per date)",
        zorder=4,
        markersize=0.5
    )

    add_window_highlights(distance_ax, data)
    distance_line, = distance_ax.plot(
        launch_dates,
        valid_data["distance_m"],
        color="tab:green",
        linewidth=0.8,
        label="Transfer path length",
        zorder=3,
        marker=".",
        markersize=0.5
    )

    missing_results = len(data) - len(valid_data)
    last_valid_date = launch_dates.max().strftime("%Y-%m-%d")
    if missing_results:
        print(
            f"Skipping {missing_results:,} launch dates without transfer results; "
            f"latest valid date is {last_valid_date}."
        )
    tof_ax.set(
        title="Time of Flight",
        ylabel="Time of flight (days)",
    )
    dv_ax.set(
        title="Δv",
        ylabel="Net change in velocity, Δv (m/s)",
    )
    distance_ax.set(
        title="Transfer Distance",
        xlabel="Launch date",
        ylabel="Path length (m)",
    )
    tof_ax.legend(
        [window_highlight, tof_line],
        [str(window_highlight.get_label()), str(tof_line.get_label())],
        loc="upper right",
        fontsize=9,
    )
    dv_ax.legend(
        [window_highlight, average_dv_line],
        [
            str(window_highlight.get_label()),
            str(average_dv_line.get_label()),
        ],
        loc="upper right",
        fontsize=9,
    )
    distance_ax.legend(
        [window_highlight, distance_line],
        [str(window_highlight.get_label()), str(distance_line.get_label())],
        loc="upper right",
        fontsize=9,
    )
    tof_ax.grid(True, alpha=0.3)
    dv_ax.grid(True, alpha=0.3)
    distance_ax.grid(True, alpha=0.3)

    dv_ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    distance_ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    fig.autofmt_xdate()
    fig.text(
        0.5,
        0.01,
        f"Orange columns mark is_window=True; {missing_results:,} trailing launch dates have no result.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(str(PLOT_PATH), dpi=180)
    plt.show()


if __name__ == "__main__":
    main()
