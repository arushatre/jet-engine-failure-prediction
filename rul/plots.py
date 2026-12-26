"""Figures for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rul.data import SENSORS
from rul.features import informative_sensors
from rul.metrics import AT_RISK, RUL_CAP, rmse

BLUE, ORANGE, RED, GREY = "#0072B2", "#E69F00", "#D55E00", "#8A8A8A"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def _save(figure, path):
    figure.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)


def plot_sensors(train, path, units=(1, 2, 3)):
    kept = informative_sensors(train)
    figure, axes = plt.subplots(3, 7, figsize=(16, 7), sharex=True, layout="constrained")
    for sensor, axis in zip(SENSORS, axes.flat):
        for unit in units:
            engine = train[train["unit"] == unit]
            axis.plot(engine["RUL"], engine[sensor], linewidth=0.7,
                      color=BLUE if sensor in kept else GREY)
        axis.set_title(sensor if sensor in kept else f"{sensor} (dropped)")
        axis.ticklabel_format(useOffset=False)
        axis.tick_params(labelsize=7)
    axes[0, 0].invert_xaxis()
    figure.supxlabel("Cycles left before failure")
    figure.suptitle(f"{len(kept)} of 21 sensors drift as engines {', '.join(map(str, units))} "
                    "approach failure", fontweight="bold")
    _save(figure, path)


def plot_predictions(true, predicted, cutoff, path):
    at_risk, alert = true < AT_RISK, predicted < cutoff
    groups = [("Healthy, no alert", ~at_risk & ~alert, GREY, "o"),
              ("At risk, caught", at_risk & alert, BLUE, "o"),
              ("At risk, missed", at_risk & ~alert, RED, "X"),
              ("False alarm", ~at_risk & alert, ORANGE, "^")]
    figure, axis = plt.subplots(figsize=(7.5, 6), layout="constrained")
    limit = max(true.max(), RUL_CAP) + 5
    axis.plot([0, RUL_CAP, limit], [0, RUL_CAP, RUL_CAP], color="black", linewidth=1,
              label=f"Perfect prediction (capped at {RUL_CAP})")
    axis.axhline(cutoff, color=RED, linestyle="--", linewidth=1,
                 label=f"Alert below {cutoff} predicted cycles")
    for label, rows, color, marker in groups:
        axis.scatter(true[rows], predicted[rows], s=38, color=color, marker=marker,
                     edgecolor="white", linewidth=0.5, label=f"{label} ({rows.sum()})", zorder=3)
    axis.set(xlim=(0, limit), ylim=(0, RUL_CAP + 10), xlabel="True cycles left",
             ylabel="Predicted cycles left")
    error = rmse(true.clip(upper=RUL_CAP), predicted)
    axis.set_title(f"{len(true)} test engines: RMSE {error:.1f} cycles", fontweight="bold")
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    _save(figure, path)
