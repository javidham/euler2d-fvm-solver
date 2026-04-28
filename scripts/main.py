import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FuncAnimation
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from eulerSolver import Euler2DSolver as E2DS
from eulerSystem import Euler2D

import os
import numpy as np
import matplotlib.pyplot as plt

def make_movie(solver, snapshots, filename="flow.mp4"):
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.animation import FuncAnimation

    gamma = solver.gamma

    triang = mtri.Triangulation(
        solver.coords[:, 0],
        solver.coords[:, 1],
        triangles=solver.triNodeIdxs
    )

    def get_fields(W):
        rho = W[:, 0]
        u = W[:, 1] / rho
        v = W[:, 2] / rho
        E = W[:, 3]

        p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        c = np.sqrt(gamma * p / rho)
        M = np.sqrt(u**2 + v**2) / c

        return rho, p, M

    rho0, p0, M0 = get_fields(snapshots[0])

    fields_all = [
        [get_fields(W)[0] for W in snapshots],
        [get_fields(W)[1] for W in snapshots],
        [get_fields(W)[2] for W in snapshots],
    ]

    names = ["Density", "Pressure", "Mach number"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 15))
    plots = []

    for ax, field_seq, name in zip(axes, fields_all, names):
        vmin = min(np.min(f) for f in field_seq)
        vmax = max(np.max(f) for f in field_seq)

        tpc = ax.tripcolor(
            triang,
            facecolors=field_seq[0],
            shading="flat",
            vmin=vmin,
            vmax=vmax
        )

        fig.colorbar(tpc, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        plots.append(tpc)

    def update(frame):
        for tpc, field_seq, name, ax in zip(plots, fields_all, names, axes):
            tpc.set_array(field_seq[frame])
            ax.set_title(f"{name}, frame={frame}")

        return plots

    anim = FuncAnimation(
        fig,
        update,
        frames=len(snapshots),
        interval=50,
        blit=False
    )

    anim.save(filename, writer="ffmpeg", dpi=200)
    plt.close(fig)

def plot_solution(solver, filename=None, title_prefix=""):
    W = solver.W
    gamma = solver.gamma

    rho = W[:, 0]
    u = W[:, 1] / rho
    v = W[:, 2] / rho
    E = W[:, 3]

    p = (gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
    c = np.sqrt(gamma * p / rho)
    M = np.sqrt(u**2 + v**2) / c

    x = solver.triCenters[:, 0]
    y = solver.triCenters[:, 1]

    fields = [
        (rho, "Density"),
        (p, "Pressure"),
        (M, "Mach number"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12, 15))

    for ax, (field, title) in zip(axes, fields):
        tpc = ax.tripcolor(x, y, field, shading="gouraud")
        fig.colorbar(tpc, ax=ax)

        if title_prefix:
            ax.set_title(f"{title_prefix} - {title}")
        else:
            ax.set_title(title)

        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()

    if filename is not None:
        os.makedirs("images", exist_ok=True)
        plt.savefig(f"images/{filename}", bbox_inches="tight", dpi=300)

    plt.show()

def main():
    gamma = 1.4
    R = 287.0
    gas_properties = [gamma, R]

    M_inf = 2.0
    p_inf = 1e5
    T_inf = 300.0
    free_stream = [M_inf, p_inf, T_inf]

    cfl = 0.9
    tol = 1e-3
    max_iter = 10000

    mesh_fname = "meshes/ramp_channel.msh"   # change this

    solver = E2DS(mesh_fname, gas_properties, free_stream, cfl)

    res0 = None

    snapshots = []

    for it in range(max_iter):
        solver.advance()

        if it % 10 == 0:   # store every N steps (adjust for speed/memory)
            snapshots.append(solver.W.copy())

        if res0 is None:
            res0 = solver.res

        rel_res = solver.res / res0

        if rel_res < tol:
            break

    make_movie(solver, snapshots, filename="flow.mp4")

    # ---------- Postprocess ----------
    # plot_solution(
    # solver,
    # filename="final_solution.png",
    # title_prefix=f"Final, iter={it}, t={solver.time:.3e}")

if __name__ == "__main__":
    main()