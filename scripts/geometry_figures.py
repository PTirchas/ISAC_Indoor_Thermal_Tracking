"""Draw original IEEE-sized geometry diagrams and replay-backed result figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np


INK = "#172b41"
MUTED = "#41546a"
BLUE = "#21618c"
ORANGE = "#aa4b22"
TEAL = "#167166"
PALE_BLUE = "#e8f2f8"
PALE_ORANGE = "#faeee5"
PALE_TEAL = "#e7f2ef"
GRAY = "#c2cbd4"

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.025, metadata={"Creator": "Geometry ISAC manuscript", "CreationDate": None, "ModDate": None})
    plt.close(fig)


def node(ax, x, y, width, height, face, edge, title, caption):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.02,rounding_size=.065",
                                edgecolor=edge, facecolor=face, linewidth=.85))
    ax.text(x + width / 2, y + height * .70, title, ha="center", va="center", fontsize=7.8, weight="bold")
    ax.text(x + width / 2, y + height * .32, caption, ha="center", va="center", fontsize=6.7, color=MUTED,
            linespacing=1.2)


def arrow(ax, start, end, color=INK):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, linewidth=1.15, color=color,
                                 shrinkA=1.2, shrinkB=1.2))


def system(path):
    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    ax.set(xlim=(0, 10.1), ylim=(0, 2.93), aspect="auto")
    ax.axis("off")
    ax.text(.05, 2.80, "Indoor scene and transmitter", color=BLUE, fontsize=9, weight="bold")
    ax.text(8.28, 2.80, "Edge receiver", color=TEAL, fontsize=9, weight="bold")
    ax.plot([8.02, 8.02], [.22, 2.78], color=GRAY, lw=.7, ls=":")
    y, h, link = 1.65, .83, 2.06
    items = ((.06, 1.60, PALE_BLUE, BLUE, "Indoor scene", "Walls, partition,\npassive occupant"),
             (2.03, 1.52, PALE_BLUE, BLUE, "Thermal head", "8×8 temperatures\nand pixel mask"),
             (3.91, 1.74, PALE_BLUE, BLUE, "Surveyed report", "Local Z1 or XY1,\nor full thermal frame"),
             (6.02, 1.63, PALE_ORANGE, ORANGE, "OFDM attempt", "Protected report and\nknown preamble"),
             (8.39, 1.58, PALE_TEAL, TEAL, "Edge decision", "Vacancy, zone,\nor unresolved"))
    for x, w, fill, border, title, caption in items:
        node(ax, x, y, w, h, fill, border, title, caption)
    for (x, w, *_), (next_x, *_) in zip(items, items[1:]):
        arrow(ax, (x + w, link), (next_x, link), BLUE if next_x < 6 else ORANGE if next_x < 8 else TEAL)
    node(ax, 6.02, .26, 1.63, .76, PALE_ORANGE, ORANGE, "Preamble CSI", "Allowed attempts only")
    node(ax, 8.39, .26, 1.58, .76, PALE_TEAL, TEAL, "RF fallback", "On payload loss")
    arrow(ax, (6.83, y), (6.83, 1.02), ORANGE)
    arrow(ax, (7.65, .64), (8.39, .64), ORANGE)
    arrow(ax, (9.18, 1.02), (9.18, y), TEAL)
    ax.plot([.83, .83, 5.85], [y, 1.29, 1.29], color=ORANGE, ls="--", lw=.9)
    arrow(ax, (5.83, 1.29), (6.27, y), ORANGE)
    ax.text(2.85, 1.36, "Scene-dependent propagation", ha="center", fontsize=7.4, color=ORANGE)
    save(fig, path)


def projection(path):
    fig, (profile, plan) = plt.subplots(2, 1, figsize=(3.42, 3.53), height_ratios=(1, 1.26), gridspec_kw={"hspace": .32})
    for ax in (profile, plan):
        ax.axis("off")
    profile.set(xlim=(0, 6), ylim=(-.12, 3.48))
    profile.text(.02, 3.35, "(a) Viewing geometry", fontsize=8.5, weight="bold")
    profile.add_patch(Polygon([[2.02, 3.01], [.08, .02], [4.76, .02]], color=PALE_BLUE, zorder=-1))
    profile.plot([.1, 5.86], [.05, .05], color=INK, lw=1.0)
    profile.plot([.12, 5.87], [1.1, 1.1], color=BLUE, ls="--", lw=.9)
    profile.text(5.85, 1.20, "1.10 m plane", color=BLUE, ha="right", fontsize=7.1)
    profile.plot([2.02, 3.57], [3.01, 1.10], color=ORANGE, lw=1.35)
    profile.add_patch(Rectangle((1.83, 2.94), .38, .14, color=BLUE, zorder=5))
    profile.text(2.24, 2.98, "Surveyed head", va="center", fontsize=7.3)
    profile.plot([3.57, 3.57], [.05, 1.1], ls="--", color=ORANGE, lw=.95)
    profile.scatter([3.57], [1.1], marker="o", c=ORANGE, s=12, zorder=5)
    profile.add_patch(Rectangle((4.58, .05), .13, 2.07, color="#758391"))
    profile.text(4.79, 2.0, "Partition", fontsize=7.2, va="center")
    profile.text(2.65, .25, "Floor location", color=ORANGE, fontsize=7.1, ha="right")
    profile.annotate("Centroid ray", xy=(2.91, 1.91), xytext=(.54, 2.15), fontsize=7.2, color=ORANGE,
                     arrowprops={"arrowstyle": "-", "color": ORANGE, "linewidth": .7})
    plan.set(xlim=(0, 6), ylim=(-.2, 3.83))
    plan.text(.02, 3.73, "(b) Physical zones", fontsize=8.5, weight="bold")
    plan.add_patch(Rectangle((.2, .08), 5.6, 3.38, edgecolor=INK, facecolor="#f9fbfc", lw=.9))
    plan.add_patch(Polygon([[.54, .4], [.90, 2.57], [3.12, 3.06], [5.06, 1.99], [4.16, .40]],
                           facecolor=PALE_BLUE, edgecolor=BLUE, linewidth=.7, linestyle=":", alpha=.93))
    plan.plot([3, 3], [.08, 3.46], color=MUTED, lw=.7, ls="--")
    plan.plot([.20, 5.80], [1.77, 1.77], color=MUTED, lw=.7, ls="--")
    plan.plot([4.56, 4.56], [2.28, 3.15], color="#758391", lw=2.1)
    for x, y, label in ((.42, .30, "1"), (5.54, .30, "2"), (.42, 3.24, "3"), (5.54, 3.24, "4")):
        plan.text(x, y, label, fontsize=9, ha="center", va="center", weight="bold")
    plan.scatter([3.84], [1.25], color=ORANGE, s=20, zorder=4)
    plan.annotate("Projected into Zone 2", xy=(3.84, 1.25), xytext=(2.16, .58), fontsize=7.2, color=ORANGE,
                  arrowprops={"arrowstyle": "-", "color": ORANGE, "linewidth": .7})
    plan.text(.66, 2.86, "Example visible area", fontsize=7, color=BLUE)
    save(fig, path)


def frames(path):
    fig, ax = plt.subplots(figsize=(3.42, 1.53))
    names = ("RF probe (0 B)", "Z1 / XY1 (1 B)", "FULL (72 B)")
    y = np.arange(3)[::-1]
    sections = (([16.] * 3, BLUE, "Preamble"), ([1.6] * 3, GRAY, "Guard"),
                ([3.2, 6.4, 22.4], TEAL, "Data"), ([.8, 1.6, 5.6], ORANGE, "Data CP"))
    left = np.zeros(3)
    for values, color, label in sections:
        ax.barh(y, values, height=.42, left=left, color=color, edgecolor="white", linewidth=.4, label=label)
        left += values
    for pos, total in zip(y, left, strict=True):
        ax.text(total + .85, pos, f"{total:.1f}", va="center", fontsize=7.3)
    ax.set(xlim=(0, 52), yticks=y, yticklabels=names, xlabel=r"Modeled forward airtime per attempt ($\mu$s)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e4e9ee", lw=.65)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(.50, 1.02), frameon=False, ncol=4, fontsize=7,
              handlelength=1, columnspacing=.7)
    save(fig, path)


def methodology(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    system(directory / "system_architecture.pdf")
    projection(directory / "surveyed_projection.pdf")
    frames(directory / "packet_accounting.pdf")


def accuracy_airtime(metric, path):
    styles = (
        ("Z1", "Z1 / XY1", BLUE, "D"),
        ("PCA1", "PCA1", "#52698a", "^"),
        ("DCT1", "DCT1", "#7d5192", "v"),
        ("RF-PROBE", "RF-PROBE", "#595f64", "x"),
        ("FULL-GEOM", "FULL-GEOM", ORANGE, "s"),
        ("FULL-FUSE", "FULL-FUSE", TEAL, "o"),
        ("Z1-thermal", "Z1-thermal", BLUE, "P"),
        ("FULL-GEOM-thermal", "FULL-GEOM-thermal", ORANGE, "X"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.10, 2.8), sharex=True, sharey=True,
                             gridspec_kw={"wspace": .25}, layout="constrained")
    fields = ("conservative_ba", "zone_accuracy")
    upper = max(float(metric["M00", "pooled", method][field + "_high"]) * 100
                for method, *_ in styles for field in fields)
    top = min(100, max(50, int(np.ceil((upper + 5) / 10)) * 10))
    for ax, field, title in zip(axes, fields,
                                ("(a) Five-class balanced accuracy", "(b) True-present zone accuracy"), strict=True):
        for method, _, color, marker in styles:
            row = metric["M00", "pooled", method]
            x = float(row["airtime_us"])
            y = float(row[field]) * 100
            ax.hlines(y, float(row["airtime_us_low"]), float(row["airtime_us_high"]), color=color, lw=.9)
            ax.vlines(x, float(row[field + "_low"]) * 100, float(row[field + "_high"]) * 100, color=color, lw=.9)
            ax.plot(x, y, marker=marker, markersize=4.5, color=color, ls="none")
        ax.set(title=title, ylim=(0, top), xlabel=r"Forward airtime per scheduled row ($\mu$s)",
               yticks=np.arange(0, top + 1, 10 if top <= 70 else 20))
        ax.grid(axis="both", alpha=.20)
    axes[0].set_ylabel("Accuracy (%)")
    handles = [Line2D([], [], color=color, marker=marker, markersize=4.5, ls="none", label=label)
               for _, label, color, marker in styles]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, frameon=False, handletextpad=.3,
               columnspacing=1.2)
    save(fig, path)


def observability(metric, visibility, path):
    fig, (optical, spatial) = plt.subplots(1, 2, figsize=(7.10, 2.7), sharey=True,
                                          gridspec_kw={"wspace": .22}, layout="constrained")
    strata = ("visible", "partial", "occluded", "outside")
    records = [visibility["M00", "pooled", "Z1", level] for level in strata]
    names = [f"{level.title()}\n({int(row['occupied_rows']):,})" for level, row in zip(strata, records, strict=True)]
    styles = (("Z1", BLUE, "D", -.22), ("RF-PROBE", "#595f64", "x", 0), ("FULL-GEOM", ORANGE, "s", .22))
    for method, color, marker, shift in styles:
        for i, level in enumerate(strata):
            row = visibility["M00", "pooled", method, level]
            if int(row["occupied_rows"]):
                optical.plot(i + shift, float(row["occupied_accuracy_row_weighted"]) * 100,
                             color=color, marker=marker, markersize=4.5, ls="none")
        row = metric["M00", "pooled", method]
        for i in range(5):
            field = f"recall_{i}"
            spatial.vlines(i + shift, float(row[field + "_low"]) * 100, float(row[field + "_high"]) * 100,
                           color=color, lw=1.)
            spatial.plot(i + shift, float(row[field]) * 100, marker=marker, markersize=4.5, color=color, ls="none")
    optical.set(title="(a) Occupied accuracy by rendered visibility", xticks=range(4), xticklabels=names,
                xlabel="Visibility stratum (occupied rows)", ylabel="Correct decisions (%)", xlim=(-.48, 3.48),
                ylim=(0, 100))
    spatial.set(title="(b) Conservative recall by true class", xticks=range(5),
                xticklabels=("Vacant", "Zone 1", "Zone 2", "Zone 3", "Zone 4"), xlim=(-.48, 4.48))
    for ax in (optical, spatial):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25)
        ax.tick_params(axis="x", labelsize=7.8)
    handles = [Line2D([], [], color=color, marker=marker, markersize=4.5, ls="none", label=method)
               for method, color, marker, _ in styles]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False, handletextpad=.4)
    save(fig, path)


def spatial_confusion(counts, path):
    fig, axes = plt.subplots(1, 3, figsize=(7.10, 2.85), sharey=True, layout="constrained")
    columns = (0, 1, 2, 3, 4, -1)
    class_names = ("Vac.", "1", "2", "3", "4")
    for ax, method in zip(axes, ("Z1", "FULL-GEOM", "RF-PROBE"), strict=True):
        counts_by_class = np.array([[counts["M00", "pooled", method, str(true), str(decision)]["count"]
                                     for decision in columns] for true in range(5)], dtype=int)
        percentages = 100 * counts_by_class / counts_by_class.sum(axis=1, keepdims=True)
        chart = ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (row, column), value in np.ndenumerate(percentages):
            ax.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=7.6,
                    color="white" if value >= 55 else INK)
        ax.set(title=method, xticks=range(6), xticklabels=(*class_names, "Unres."),
               yticks=range(5), yticklabels=class_names, xlabel="Decision")
        ax.tick_params(length=0)
    axes[0].set_ylabel("True class")
    fig.colorbar(chart, ax=axes, location="bottom", fraction=.085, pad=.025, shrink=.55,
                 label="Rows in true class (%)")
    save(fig, path)


def mismatch(scenarios, metric, contrasts, path):
    x = np.arange(len(scenarios))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7.2, 4.12), gridspec_kw={"hspace": .18})
    for ax, field, ylabel in zip(axes[:2], ("zone_accuracy", "recall_0"),
                                 ("Occupied zone (%)", "Vacancy recall (%)"), strict=True):
        for name, color, style in (("Z1", BLUE, "-"), ("FULL-GEOM", ORANGE, "--")):
            y = [float(metric[c, "pooled", name][field]) * 100 for c in scenarios]
            ax.plot(x, y, linestyle=style, lw=1.05, color=color, label=name)
        threshold = 25 if field == "zone_accuracy" else 50
        ax.axhline(threshold, color=MUTED, alpha=.7, ls=":", lw=.8)
        ax.set_ylim(0, 100)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(loc="upper right", frameon=False, ncol=2)
    data = np.array([[float(contrasts[c, "pooled", "Z1", "FULL-GEOM", "zone_accuracy"][k]) * 100
                      for k in ("estimate", "low", "high")] for c in scenarios])
    axes[-1].fill_between(x, data[:, 1], data[:, 2], color=PALE_BLUE)
    axes[-1].plot(x, data[:, 0], color=BLUE, lw=1.15)
    axes[-1].axhline(-2, color=ORANGE, lw=.8, ls="--")
    axes[-1].axhline(0, color=MUTED, lw=.6)
    axes[-1].set_ylabel("Paired zone (pp)")
    ticks = [0, *(int(k) for k in x[3:-3:3]), len(x) - 1]
    ticks = sorted(set(ticks))
    axes[-1].set_xticks(ticks, [scenarios[k] for k in ticks], rotation=50, ha="right", fontsize=7.2)
    axes[-1].set_xlabel("Registered scenario order (all cases plotted)")
    for ax in axes:
        ax.margins(x=.012)
    save(fig, path)


def mechanisms(parts, aggregate, path):
    panels = (("conservative_ba", "Five-class BA (pp)", 100), ("zone_accuracy", "Occupied zone (pp)", 100),
              ("airtime_saved_us", r"Forward airtime saved ($\mu$s)", 1))
    fig, axes = plt.subplots(1, 3, figsize=(7.18, 2.02), gridspec_kw={"wspace": .49})
    for ax, (field, title, factor) in zip(axes, panels, strict=True):
        if factor == 1:
            terms = ("first_attempt_length", "retry_length_on_short_route", "retry_incidence_at_full_length", "total")
            names = ("First", "Retry size", "Retry count", "Total")
        else:
            terms = ("thermal_delivery", "rf_fallback", "total")
            names = ("Thermal", "RF fallback", "Total")
        y = np.arange(len(terms))[::-1]
        for interval, label, color, marker, shift in ((parts, "Nominal", BLUE, "o", .13), (aggregate, "Adverse mean", ORANGE, "s", -.13)):
            item = np.array([[float(interval[field, term][k]) * factor for k in ("estimate", "low", "high")] for term in terms])
            h = y + shift
            ax.hlines(h, item[:, 1], item[:, 2], color=color, lw=1.)
            ax.vlines(item[:, 1], h-.04, h+.04, color=color, lw=.7)
            ax.vlines(item[:, 2], h-.04, h+.04, color=color, lw=.7)
            ax.plot(item[:, 0], h, color=color, marker=marker, markersize=3, ls="none", label=label)
        ax.set(yticks=y, yticklabels=names, title=title, ylim=(-.36, len(terms)-.65))
        ax.tick_params(axis="y", length=0, labelsize=7)
        ax.axvline(0, color=MUTED, alpha=.8, lw=.65)
        ax.grid(axis="x", alpha=.24)
    handles = [Line2D([], [], color=BLUE, marker="o", ls="none", label="Nominal"),
               Line2D([], [], color=ORANGE, marker="s", ls="none", label="Adverse mean")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, 1.18), ncol=2, frameon=False)
    save(fig, path)
