import matplotlib as mpl
C = ["#4a4a4a", "#2f6db5", "#d1782a", "#2f9e6e", "#8e5bb5"]  # neutral, blue, orange, green, purple
INK, INK2, GRIDC = "#222222", "#555555", "#d9d9d9"
mpl.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "pdf.fonttype": 42})


def tidy(a):
    a.spines[["top", "right"]].set_visible(False)
    a.grid(True, color=GRIDC, lw=0.5, alpha=0.6); a.set_axisbelow(True)
