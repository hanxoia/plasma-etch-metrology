"""Reproducible plots. All markers correspond to observations in the survey."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from .spatial import FIVE, NINE, TARGETS

INK, SLATE, TEAL = "#102d39", "#496572", "#00796d"
PALETTE = ["#00796d", "#754db7", "#db5b29", "#2c6ea8", "#ac3c64", "#536e14", "#8c6937"]
HEIGHT = LinearSegmentedColormap.from_list("height", ["#23365c", "#246786", "#11968e", "#78caae", "#efe882"])
ERROR = LinearSegmentedColormap.from_list("error", ["#fff2d0", "#f9be62", "#ed743a", "#af2540", "#511b47"])
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.edgecolor": "#afc1c8",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
    "legend.frameon": False, "axes.titleweight": "bold",
})


def finish(fig, path):
    fig.savefig(path, dpi=155, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def wafer_axes(ax):
    ax.set_aspect("equal")
    ax.add_patch(Circle((0, 0), 100, color="#f1f6f7", ec="#a1b5bd", lw=1.1, zorder=-1))
    ax.set(xlim=(-109, 109), ylim=(-109, 109), xticks=[-95, 0, 95], yticks=[-95, 0, 95])
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)


def sampling(out):
    fig, ax = plt.subplots(figsize=(6, 5))
    wafer_axes(ax)
    for points, marker, color, name in [
        (TARGETS, "o", "#adc4ca", "80 shared targets"),
        (FIVE, "s", TEAL, "5 core inputs"),
        (NINE[5:], "D", "#d97439", "4 added inputs"),
    ]:
        ax.scatter(*zip(*points), s=94, c=color, marker=marker, label=name)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)")
    ax.set_title("Fixed site selection    /    200 mm wafer", fontsize=14, pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, columnspacing=1, handletextpad=.3)
    finish(fig, out / "sampling.png")


def maps(a, worst, path):
    df = a[(a.model == "A1") & (a.experiment_key == worst["experiment_key"])]
    heights = df[["true", "pred"]].to_numpy()
    scale = Normalize(heights.min(), heights.max())
    err = Normalize(0, df.abs_error.max())
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2))
    fig.subplots_adjust(left=.05, right=.985, bottom=.19, top=.82, wspace=.22)
    fig.text(.025, .966, "Step height reconstruction", weight="bold", fontsize=19)
    fig.text(.976, .97, f'A1    /    9-site ridge    /    Lot {worst["lot"]:02}    /    {worst["experiment_key"]}',
             ha="right", fontsize=11, color=TEAL, weight="bold")
    for ax, field, title in zip(axes, ["true", "pred", "abs_error"],
                                ["Measured", "Predicted", "Absolute error"]):
        wafer_axes(ax)
        error = field == "abs_error"
        artist = ax.scatter(df.x_mm, df.y_mm, s=143, c=df[field],
                            cmap=ERROR if error else HEIGHT, norm=err if error else scale,
                            linewidths=.4, edgecolor="#23364322")
        ax.scatter(*zip(*NINE), marker="s", facecolors="white", edgecolor=INK, s=61, lw=1.4)
        ax.set_title(title, pad=5, fontsize=13)
        if error:
            ax.scatter(worst["x_mm"], worst["y_mm"], facecolors="none", edgecolor="#c63440",
                       linewidths=1.7, s=299)
        rect = ax.get_position()
        cax = fig.add_axes([rect.x0 + .008, .119, rect.width - .016, .021])
        bar = fig.colorbar(artist, cax=cax, orientation="horizontal")
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=9, pad=5)
        bar.set_ticks(np.linspace(artist.norm.vmin, artist.norm.vmax, 5),
                      labels=[f"{x:.2f}" for x in np.linspace(artist.norm.vmin, artist.norm.vmax, 5)])
    fig.text(.025, .007, "Squares = inputs     /     Circles = 80 scored sites     /     X, Y in mm     /     Colour scales in µm",
             fontsize=10, color=SLATE)
    fig.text(.977, .007, f'Peak error   {worst["abs_error"]:.4f} µm    at    ({worst["x_mm"]}, {worst["y_mm"]}) mm',
             ha="right", size=10, weight="bold", color="#ad343c")
    finish(fig, path)


def stages(signals, out):
    one = signals[signals.experiment_key == signals.experiment_key.min()]
    frame = one[one.time_s.between(25, 55)]
    t = frame.time_s.to_numpy()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11.6, 4.6))
    fig.subplots_adjust(hspace=.3, top=.80)
    for ax in axes:
        for phase, color in [("etch", "#d6f3ea"), ("pass", "#ffead6")]:
            mask = frame.phase.eq(phase).to_numpy()
            ax.fill_between(t, 0, 1, where=mask, step="mid", color=color,
                            transform=ax.get_xaxis_transform())
        ax.set_xlim(25, 55)
        ax.set_ylabel("Raw reading")
        ax.spines["left"].set_visible(False)
    axes[0].plot(t, frame.Gas5Flow, color=TEAL, lw=1.8, label="Gas5Flow")
    axes[0].plot(t, frame.Gas4Flow, color="#bf5423", lw=1.8, label="Gas4Flow")
    axes[1].plot(t, frame.SourceRFLoadPower, color=INK, lw=1.7, label="SourceRFLoadPower")
    axes[1].set_xlabel("Time since first sample (s)")
    for ax in axes:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.text(.115, .94, "Process signals", weight="bold", fontsize=17)
    fig.text(.115, .87, f"{one.experiment_key.iloc[0]}    /    Phase proxies from gas flows and source power", color=SLATE)
    for x, color, name in [(.68, TEAL, "Etch"), (.77, "#bf5423", "Passivation"), (.92, SLATE, "Other")]:
        fig.text(x, .93, name, weight="bold", color=color)
    finish(fig, out / "stages.png")


def scatter(b, path):
    labels = ["Training mean", "Entire log", "Active samples", "Separate phases"]
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 4.7))
    fig.subplots_adjust(wspace=.32, top=.75, bottom=.24, left=.055, right=.98)
    fig.text(.026, .954, "Mean silicon etch depth", weight="bold", fontsize=18)
    lots = sorted(b.lot.unique())
    handles = [Line2D([0], [0], marker="o", color=c, ls="", markersize=8, label=f"Lot {lot}")
               for lot, c in zip(lots, PALETTE)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.99, 1.015),
               ncol=len(lots), columnspacing=.8, handletextpad=.25)
    fig.text(.025, .866, "Dashed line = perfect prediction     /     Ring = largest error per model     /     Each panel uses the full prediction range",
             color=SLATE, fontsize=10.5)
    for i, ax in enumerate(axes):
        df = b[b.model == f"B{i}"]
        xlim = (df.true.min() - .1, df.true.max() + .1)
        ylim = min(xlim[0], df.pred.min() - .15), max(xlim[1], df.pred.max() + .15)
        ax.set(xlim=xlim, ylim=ylim, xlabel="Measured (µm)")
        if not i:
            ax.set_ylabel("Estimated (µm)")
        ax.tick_params(length=0, pad=6)
        ax.set_title(f"B{i}    {labels[i]}", loc="left", pad=10, fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(color="#e1e9eb")
        ax.plot(xlim, xlim, "--", color=SLATE, lw=1.2)
        for lot, color in zip(lots, PALETTE):
            part = df[df.lot == lot]
            ax.scatter(part.true, part.pred, s=38, c=color, ec="white", lw=.6, zorder=3)
        worst = df.nlargest(1, "abs_error").iloc[0]
        ax.scatter(worst.true, worst.pred, s=120, edgecolor=INK, facecolor="none", lw=1.4,
                   zorder=4, clip_on=False)
        left = ax.get_position().x0
        fig.text(left, .065, f"MAE   {df.abs_error.mean():.4f} µm", color=TEAL, weight="bold", fontsize=11)
        fig.text(left, .009, f"Max   {worst.abs_error:.3f} µm   /   {worst.experiment_key}", color=SLATE, fontsize=9.4)
    finish(fig, path)


def paired(a, b, path):
    """One dot per wafer. Each row compares the exact same measurements."""
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 5.7), sharex=True)
    fig.subplots_adjust(hspace=.64, top=.83, bottom=.13, left=.095, right=.98)
    fig.text(.022, .968, "Where does the error fall?", weight="bold", fontsize=18)
    fig.text(.975, .975, "23 held-out wafers   /   error before − after   /   µm",
             ha="right", fontsize=11, color=SLATE)
    for ax, scores, base, new, title in [
        (axes[0], a, "A1", "A5", "A    Step height   ·   80-site MAE"),
        (axes[1], b, "B2", "B4", "B    Etch depth   ·   absolute error"),
    ]:
        table = scores.groupby(["lot", "experiment_key", "model"]).abs_error.mean().unstack()
        gain = (table[base] - table[new]).to_numpy()
        x = np.arange(len(table))
        colors = np.where(gain > 0, TEAL, "#c24920")
        ax.axhline(0, lw=1, color=INK)
        ax.vlines(x, 0, gain, linewidth=2.2, colors=colors)
        ax.scatter(x, gain, c=colors, s=46, zorder=3)
        ax.set_ylabel("Gain (µm)")
        ax.set_xlim(-.6, len(gain) - .4)
        ax.set_ylim(min(gain.min()*1.2, -gain.max()*.14), gain.max()*1.25)
        ax.set_title(f"{title}    /    {base} → {new}", loc="left", fontsize=12, pad=9)
        ax.set_title(f"{(gain > 0).sum()} of {len(gain)} improved", loc="right",
                     fontsize=11, color=TEAL, pad=9)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4eced")
        lots = table.index.get_level_values("lot")
        for lot in lots.unique():
            where = x[lots == lot]
            if lot != lots[0]:
                ax.axvline(where.min() - .5, color="#9db1bb", lw=.8, ls="--")
            if ax == axes[1]:
                ax.text(where.mean(), -.31, f"Lot {lot}", ha="center",
                        transform=ax.get_xaxis_transform(), weight="bold")
        ax.set_xticks(x, [key[-2:] for _, key in table.index], fontsize=9)
    finish(fig, path)
