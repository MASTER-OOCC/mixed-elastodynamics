"""
Style of the figures of the paper. Only the scripts that draw use this file.

Every figure has the same size and a square frame, so that two of them fit side by side in a page.
With LuaLaTeX installed the text is typeset by LaTeX; otherwise matplotlib imitates its font.
"""
import shutil
from pathlib import Path
import matplotlib

LATEX = shutil.which("lualatex") is not None
matplotlib.use("pgf" if LATEX else "Agg")
import matplotlib.pyplot as plt                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                # noqa: E402

ORANGE, PURPLE, TEAL, AMBER, RED = "#EA7600", "#8C4799", "#00A499", "#EAAA00", "#C8102E"
FIELD = LinearSegmentedColormap.from_list("field", ["#002F6C", PURPLE, ORANGE, AMBER, "#FEDD00"])

plt.rcParams.update({"font.family": "serif", "axes.labelsize": 11, "legend.fontsize": 9.5,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "savefig.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.8, "lines.markersize": 6})
if LATEX:
    plt.rcParams.update({"text.usetex": True, "pgf.texsystem": "lualatex", "pgf.rcfonts": False,
                         "pgf.preamble": r"\usepackage{amsmath}"})
else:
    plt.rcParams.update({"font.serif": ["cmr10", "DejaVu Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True})


def new_figure():
    """Figure of 3.5 x 4.1 in with a square frame of 2.7 in and room for the legend below."""
    fig = plt.figure(figsize=(3.5, 4.1))
    ax = fig.add_axes([0.20, 0.315, 2.7 / 3.5, 2.7 / 4.1])
    ax.grid(True, which="major", linestyle=":", linewidth=0.5)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name, legend=True):
    """Writes figures/name.png and figures/pdf/name.pdf."""
    if legend:
        fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(0.53, 0.19), ncol=2, frameon=False, columnspacing=1.4,
                   handlelength=2.0)
    Path("figures/pdf").mkdir(parents=True, exist_ok=True)
    fig.savefig(f"figures/{name}.png")
    fig.savefig(f"figures/pdf/{name}.pdf")
    plt.close(fig)
    print("figures/" + name)
