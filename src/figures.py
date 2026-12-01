"""Draw figures for the grid geometry, sensitivity, and branch comparisons."""

import json

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .experiment_data import write_csv
from .general_grid import FourVertexGrid, example_points
from .geometry import BOUNDARY, HINGES, make_sheet
from .kinematics import local_multipliers

POINT = "#8e305d"
ZERO_LINE = "#756a7c"

INDIGO = "#514084"
OLIVE = "#616d24"


def draw_skew_layout(folder):
    points = np.array(example_points("skew"))
    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    ax.fill(*points[:4].T, color="#e9e7f3")
    boundary = list(BOUNDARY) + [BOUNDARY[0]]
    ax.plot(*points[boundary].T, color="#424242", linewidth=1.25)
    for a, b in HINGES:
        ax.plot(*points[[a, b]].T, color=INDIGO, linewidth=1.1)
    for index, name in enumerate(("A", "B", "C", "D", "A3", "A4", "B3", "B4",
                                  "C3", "C4", "D3", "D4")):
        offset = (0, 7) if index < 4 else (0, -12 if points[index, 1] < 0.7 else 5)
        ax.annotate(name, points[index], xytext=offset, textcoords="offset points",
                    ha="center", fontsize=9, annotation_clip=False)
    ax.margins(.13)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(folder / "height-paper-layout.png", dpi=240)
    plt.close(fig)


def draw_straight_span(folder):
    grid = FourVertexGrid(example_points("straight"))
    folds = np.arange(91)
    heights = [grid.placement([30, 0, float(angle), 0])["height_span"] for angle in folds]
    fig, ax = plt.subplots(figsize=(5.8, 2.75), layout="constrained")
    ax.plot(folds, heights, color=INDIGO, linewidth=2)
    ax.scatter([0, 40, 90], [heights[i] for i in (0, 40, 90)], color=INDIGO, s=17)
    ax.set(xlabel="CD fold (degrees), with AB fixed at 30°",
           ylabel="Vertical span (units)", xlim=(-2, 92), ylim=(.45, 1.05))
    ax.grid(alpha=.25)
    fig.savefig(folder / "height-paper-straight.png", dpi=240)

    plt.close(fig)


def draw_skew_configurations(folder):
    grid = FourVertexGrid(example_points("skew"))
    states = sorted(grid.configurations(30)["configurations"], key=lambda s: s["height_span"])
    _, faces = make_sheet([60]*4)
    fig = plt.figure(figsize=(6.2, 3.25), layout="constrained")
    for index, state in enumerate((states[0], states[-1]), 1):
        ax = fig.add_subplot(1, 2, index, projection="3d")
        coords = np.asarray(state["points"])
        for i, face in enumerate(faces):
            fill = "#dcd9ee" if i == 0 else "#e1e8c9"
            ax.add_collection3d(Poly3DCollection([coords[list(face)]], facecolor=fill,
                                                edgecolor="#4a4e64", linewidth=.8))
        ax.plot(*coords[:2].T, color="#252050", linewidth=2.5)
        ax.set(xlim=(-.7, 2.1), ylim=(-.8, 2.1), zlim=(-.7, .7))
        ax.set_box_aspect((2.8, 2.9, 1.4))
        ax.view_init(elev=20, azim=-61)
        ax.set_axis_off()
        ax.set_title(f"Span {state['height_span']:.3f} units", y=.93, fontsize=11)
    fig.savefig(folder / "height-paper-skew.png", dpi=240)
    plt.close(fig)


def save_grid_figures(folder):
    draw_skew_layout(folder)
    draw_straight_span(folder)
    draw_skew_configurations(folder)


def draw_sensitivity(folder, beta):
    rows = []
    for offset in (-1,-.5,-.25,0,.25,.5,1):
        perturbed = list(beta)
        perturbed[3] += offset
        product = np.prod(local_multipliers(perturbed,np.array([1,1,-1,-1])))
        returned = np.degrees(2*np.arctan(product*np.tan(np.radians(10))))
        estimate = -np.sin(np.radians(20))*offset / np.cos(np.radians(beta[3]))
        rows.append(dict(D_offset_deg=offset, signed_error_deg=returned-20,
                         linear_prediction_deg=estimate))
    write_csv(folder/"sensitivity.csv",rows)
    fig, ax = plt.subplots(figsize=(6,4),layout="constrained")
    for key, style, label, color in (
        ("signed_error_deg", "o", "Exact", INDIGO),
        ("linear_prediction_deg", "--", "Linear approximation", OLIVE),
    ):
        ax.plot([r["D_offset_deg"] for r in rows],[r[key] for r in rows], style, label=label, color=color)
    ax.set(xlabel="Change at D (degrees)",ylabel="Returned AB angle minus 20° (degrees)",title="Sensitivity of mode ++--")
    ax.legend()
    fig.savefig(folder/"sensitivity.png",dpi=200)
    plt.close(fig)


def witness_geometry(count=10):
    """Reconstruct the convex witness from its fold gains and strip depths."""
    from scipy.optimize import brentq
    from sympy import Rational

    from .convex_reversals import DESIGNS

    design = DESIGNS[count]
    a = np.array([float(Rational(v)) for v in design.first])
    def angles(t):
        b = np.array([t if v is None else float(Rational(v)) for v in design.second])
        p,n = (np.roll(g,1)/g for g in (a,b))
        alpha = np.arccos(-(1+p*n)/(p+n))
        beta = np.arctan2(np.sin(alpha), (1-p*n)/(p+n))
        return a,b,alpha,beta
    t = brentq(lambda t: sum(angles(t)[2])-2*np.pi,*map(float,design.cd_bounds),xtol=1e-15)
    a,b,alpha,beta = angles(t)
    headings = np.r_[0,np.cumsum(np.pi-alpha[1:])]
    normals = np.column_stack((np.sin(headings),-np.cos(headings)))
    corners = [np.linalg.solve(normals[[i-1,i]],np.ones(2)) for i in range(4)]
    depths = .01*np.array([float(Rational(v)) for v in design.depths])
    points = list(corners)
    for i in range(4):
        for ray,depth in ((alpha[i]+beta[i],depths[i-1]),(np.pi+beta[i],depths[i])):
            turn = headings[i]+ray
            points.append(corners[i]+depth/np.sin(beta[i])*np.array([np.cos(turn),np.sin(turn)]))
    return FourVertexGrid(points), (a,b), depths


def draw_branch_thresholds(folder):
    """Plot the certified ten reversals and the paired-family threshold."""
    from sympy import Rational

    grid, gains, depths = witness_geometry()
    qs = np.geomspace(.012,75,4000)
    spans = []
    for g in gains:
        z = 2*depths[:,None]*g[:,None]*qs/(1+(g[:,None]*qs)**2)
        height = z.max(axis=0)-z.min(axis=0)
        for j in range(0,len(qs),35):
            sample = grid.placement(np.degrees(2*np.arctan(g*qs[j])))
            if sample["max_corner_error"]>1e-12 or abs(sample["height_span"]-height[j])>1e-12:
                raise ValueError("Independent panel reconstruction disagrees.")
        spans.append(height)
    result = json.loads((folder / "convex_reversals.json").read_text())["10"]
    roots = [np.sqrt(float((Rational(row["x_lower"])+Rational(row["x_upper"]))/2))
             for row in result["root_brackets"]]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(8.6,3.35),layout="constrained")
    relative_gap = (spans[0]-spans[1])/(spans[0]+spans[1])
    ax.semilogx(qs,relative_gap,color=INDIGO)
    ax.axhline(0,lw=.7,color=ZERO_LINE)
    ax.scatter(roots,np.zeros(len(roots)),s=17,color=POINT,zorder=3)
    ax.set(xlabel="Input q = tan(AB / 2)",ylabel="Height difference / sum of heights",
           title="Ten exchanges on one sheet")
    zoom = ax.inset_axes([.12,.59,.48,.33])
    zoom.plot(qs,relative_gap,color=INDIGO,linewidth=1)
    zoom.axhline(0,color=ZERO_LINE,linewidth=.6)
    zoom.scatter(roots[3:6],np.zeros(3),s=9,color=POINT,zorder=3)
    zoom.set(xlim=(.86,1.11),ylim=(-.0003,.00024),xticks=[.9,1,1.1],yticks=[])
    zoom.tick_params(labelsize=7)
    zoom.set_title("Near q = 1",fontsize=8,pad=2)
    m=np.linspace(1.4,3.8,1100)
    denom=m**3-m*m-m-1
    bound=np.full(len(m),np.inf)
    good=denom>0
    bound[good]=(m[good]**3+m[good]**2+m[good]-1)/denom[good]
    bx.fill_between(m,m,30,color="#ede0ea")
    bx.fill_between(m,np.maximum(m,np.minimum(bound,30)),30,color="#b8a8dd")
    line=(bound>=m)&(bound<=30)
    bx.plot(m[line],bound[line],color=INDIGO)
    bx.scatter([2],[13],color=POINT,s=23)
    bx.annotate("(2, 13)",(2,13),xytext=(7,-5),textcoords="offset points")
    bx.text(2.78,20,"Two reversals")
    bx.text(1.48,6.5,"Zero reversals")
    bx.set(xlabel="Smaller corner parameter m",ylabel="Larger corner parameter M",
           title="Paired equal-length sheets",xlim=(1.4,3.8),ylim=(1.4,30))
    fig.savefig(folder / "branch_thresholds.png",dpi=210)
    plt.close(fig)
