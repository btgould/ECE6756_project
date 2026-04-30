import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "text.latex.preamble": r"\usepackage{amsmath}",
    }
)


def plot_iso_cost(ax, Q, title):
    grid_lim = 3.0
    n = 400
    xs = np.linspace(-grid_lim, grid_lim, n)
    ys = np.linspace(-grid_lim, grid_lim, n)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X, Y], axis=-1)
    Z = np.einsum("...i,ij,...j->...", pts, Q, pts)

    levels = np.array([0.5, 1.0, 2.0, 4.0, 8.0])
    cs = ax.contour(X, Y, Z, levels=levels, cmap="viridis")
    ax.clabel(cs, inline=True, fontsize=9, fmt=r"$%.1f$")

    eigvals, eigvecs = np.linalg.eigh(Q)
    colors = ["tab:red", "tab:orange"]
    legend_handles = []
    for i in range(2):
        v = eigvecs[:, i] * eigvals[i]
        ax.annotate(
            "",
            xy=(v[0], v[1]),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=colors[i], lw=2),
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=colors[i],
                lw=2,
                marker=r"$\rightarrow$",
                markersize=10,
                label=rf"$\lambda_{i + 1} = {eigvals[i]:.2f}$",
            )
        )

    pad = 0.3
    ax.set_xlim(-grid_lim - pad, grid_lim + pad)
    ax.set_ylim(-grid_lim - pad, grid_lim + pad)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x_1$", fontsize=16)
    ax.set_ylabel(r"$x_2$", fontsize=16)
    ax.set_title(title, fontsize=16, pad=20)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", lw=0.5)
    ax.axvline(0, color="black", lw=0.5)
    ax.legend(handles=legend_handles, loc="lower right", fontsize=12, framealpha=0.9)


Q_iso = np.eye(2)

theta = np.deg2rad(30.0)
V = np.array(
    [
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ]
)
Lambda = np.diag([1.0, 3.0])
Q_aniso = V @ Lambda @ V.T


def matrix_title(Q):
    return (
        r"$Q = {\setlength{\arraycolsep}{20pt}\begin{bmatrix} "
        rf"{Q[0, 0]:.2f} & {Q[0, 1]:.2f} \\ "
        rf"{Q[1, 0]:.2f} & {Q[1, 1]:.2f} "
        r"\end{bmatrix}}$"
    )


fig, axes = plt.subplots(1, 2, figsize=(11, 5))
plot_iso_cost(axes[0], Q_iso, matrix_title(Q_iso))
plot_iso_cost(axes[1], Q_aniso, matrix_title(Q_aniso))
fig.suptitle(r"Iso-cost Lines of $x^\top Q x$", fontsize=20)
fig.tight_layout()
fig.savefig("iso_cost.svg")
