"""
Ten-storey tower made of container modules: FIGURES
====================================================
Reads data/ and writes figures/*.png, figures/pdf/*.pdf and the files for ParaView in data/paraview/.

Run:      python 8_figures.py                  (after the scripts 0 to 7; Firedrake is not needed)
          python 8_figures.py pictures         (only the pictures of the tower and the files for ParaView)
          python 8_figures.py plots            (only the plots)
Needs:    the package vtk, for the pictures
"""
import csv
import os
import sys
import numpy as np
sys.path.append("..")
from style import plt, new_figure, save, FIELD, ORANGE, PURPLE, TEAL, AMBER     # noqa: E402

if "plots" not in sys.argv:
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

PERCENT = r"\%" if plt.rcParams["text.usetex"] else "%"
NAVY = "#002F6C"
ELEMENTS = {"mixed": (r"$Q_1^3Q_1^3\Lambda^0$ (mixed)", ORANGE, "D"), "q1": (r"$Q_1^3\Lambda^0$", PURPLE, "s"),
            "solsh_b": (r"$Q_1^3E_7^0$ + ANS", AMBER, "o"), "q2": (r"$Q_2^3\Lambda^0$", TEAL, "^")}
g = np.load("data/mesh_1.npz")
STOREYS, HEIGHT, SLAB, LENGTH, WIDTH = 10, float(g["height"]), float(g["slab_thickness"]), float(g["length"]), float(g["slab_width"])
NAMES = ("windows", "blind")                                          # module in each position of the plan


# ====================================================================== pictures
def polydata(points, quads, nodal=None, cellwise=None):
    """Surface of quadrilaterals for VTK, with values in the nodes and in the quadrilaterals."""
    surface, vertices, cells = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
    vertices.SetData(numpy_to_vtk(np.asarray(points, float), deep=1))
    cells.SetData(4, numpy_to_vtkIdTypeArray(np.ascontiguousarray(quads, np.int64).ravel(), deep=1))
    surface.SetPoints(vertices)
    surface.SetPolys(cells)
    for data, fields in ((surface.GetPointData(), nodal or {}), (surface.GetCellData(), cellwise or {})):
        for name, values in fields.items():
            array = numpy_to_vtk(np.ascontiguousarray(values, float), deep=1)
            array.SetName(name)
            data.AddArray(array)
    return surface


def slab_box(X):
    """Quadrilaterals of the outer surface of a slab with nodes X."""
    n = [len(np.unique(np.round(X[:, i], 9))) for i in range(3)]
    node = np.lexsort(np.round(X, 9).T[::-1]).reshape(n)
    faces = [node[0], node[-1], node[:, 0], node[:, -1], node[:, :, 0], node[:, :, -1]]
    return np.vstack([np.column_stack([a[:-1, :-1].ravel(), a[1:, :-1].ravel(), a[1:, 1:].ravel(), a[:-1, 1:].ravel()]) for a in faces])


def surfaces(modules=None, slabs=None, slab_X=None, scale=1.0, cellwise=None):
    """List of (storey, position, surface). The slabs have the position None. modules, slabs: displacements."""
    result = []
    for f in range(STOREYS):
        for b, name in enumerate(NAMES):
            k, j = g[f"nodes_{name}"].T
            X = np.column_stack([g["P"][k], g["z"][j]]) + [0, g["offsets"][b], f * (HEIGHT + SLAB)]
            u = np.zeros(X.shape) if modules is None else modules[b][f]
            result.append((f, b, polydata(X + scale * u, g[f"quads_{name}"], {"displacement": u, "size": np.linalg.norm(u, axis=1)},
                                          {key: values[b][f] for key, values in (cellwise or {}).items()})))
        u = np.zeros(slab_X.shape) if slabs is None else slabs[f]
        X = slab_X + [0, 0, f * (HEIGHT + SLAB) + HEIGHT]
        empty = {key: np.zeros((len(slab_box(slab_X)), *values[0].shape[2:])) for key, values in (cellwise or {}).items()}
        result.append((f, None, polydata(X + scale * u, slab_box(slab_X), {"displacement": u, "size": np.linalg.norm(u, axis=1)}, empty)))
    return result


def paraview(name, parts):
    """One file with all the surfaces."""
    os.makedirs("data/paraview", exist_ok=True)
    append, writer = vtk.vtkAppendPolyData(), vtk.vtkXMLPolyDataWriter()
    for _, _, surface in parts:
        append.AddInputData(surface)
    append.Update()
    writer.SetInputData(append.GetOutput())
    writer.SetFileName(f"data/paraview/{name}.vtp")
    writer.Write()


def rgb(color, factor=1.0):
    return [factor * int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]


class Scene:
    """Off-screen picture. The surfaces have one color, or the color of a field."""

    def __init__(self, focal, position, angle, size):
        self.renderer, self.size = vtk.vtkRenderer(), size
        self.renderer.SetBackground(1, 1, 1)
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*focal), camera.SetPosition(*position), camera.SetViewUp(0, 0, 1), camera.SetViewAngle(angle)

    def add(self, surface, color=None, field=None, cells=False, limits=(0, 1), edges=True, ambient=0.42):
        mapper, actor = vtk.vtkPolyDataMapper(), vtk.vtkActor()
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(surface), normals.ComputePointNormalsOff(), normals.ComputeCellNormalsOn(), normals.ConsistencyOff(), normals.SplittingOff()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor.SetMapper(mapper)
        look = actor.GetProperty()
        look.SetAmbient(ambient), look.SetDiffuse(1 - ambient)
        if field:
            table = vtk.vtkLookupTable()
            table.SetNumberOfTableValues(256)
            for i in range(256):
                table.SetTableValue(i, *FIELD(i / 255))
            mapper.SetLookupTable(table), mapper.SetScalarRange(*limits), mapper.SelectColorArray(field)
            mapper.SetScalarModeToUseCellFieldData() if cells else mapper.SetScalarModeToUsePointFieldData()
        else:
            mapper.ScalarVisibilityOff()
            look.SetColor(*rgb(color))
            back = vtk.vtkProperty()                                  # the inner face of the walls is darker
            back.SetColor(*rgb(color, 0.42)), back.SetAmbient(0.55), back.SetDiffuse(0.5)
            actor.SetBackfaceProperty(back)
        if edges:
            look.EdgeVisibilityOn(), look.SetEdgeColor(0.1, 0.1, 0.1), look.SetLineWidth(edges)
        self.renderer.AddActor(actor)

    def image(self):
        window, grab = vtk.vtkRenderWindow(), vtk.vtkWindowToImageFilter()
        self.window = window                                          # it must exist while project() is used
        window.SetOffScreenRendering(1), window.SetSize(*self.size), window.SetMultiSamples(8), window.AddRenderer(self.renderer)
        self.renderer.ResetCameraClippingRange()
        window.Render()
        grab.SetInput(window), grab.ReadFrontBufferOff(), grab.Update()
        image = grab.GetOutput()
        return vtk_to_numpy(image.GetPointData().GetScalars()).reshape(self.size[1], self.size[0], -1)[::-1]

    def project(self, x):
        """Position of a point in the picture (after image()), in pixels from the upper left corner."""
        self.renderer.SetWorldPoint(*x, 1.0), self.renderer.WorldToDisplay()
        u, v, _ = self.renderer.GetDisplayPoint()
        return u, self.size[1] - v


def frame(scene, name, labels=(), dimensions=()):
    """Saves a picture with labels (text, position in the picture, point) and dimensions (point, point, text, position)."""
    image = scene.image()
    at = lambda x: (scene.project(x)[0] / scene.size[0], 1 - scene.project(x)[1] / scene.size[1])
    fig = plt.figure(figsize=(3.5, 4.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image, extent=(0, 1, 0, 1), aspect="auto", interpolation="none")
    for a, b, text, position in dimensions:
        ax.annotate("", at(a), at(b), arrowprops=dict(arrowstyle="<->", lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=7))
        ax.text(*position, text, fontsize=9.5, ha="center", va="center")
    for text, position, point in labels:
        ax.annotate(text, at(point), position, fontsize=9.5, ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.7, shrinkA=1, shrinkB=0))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    save(fig, name, legend=False)


def pictures():
    modes = np.load("data/modes_mixed.npz")
    slab_X = modes["slab_X"]
    size = (1400, 1640)                                               # pixels of half a page
    middle = np.array([LENGTH / 2, WIDTH / 2, 0])
    rectangle = lambda c: np.array([[-c, -c, -0.02], [LENGTH + c, -c, -0.02], [LENGTH + c, WIDTH + c, -0.02], [-c, WIDTH + c, -0.02]])
    ground = lambda margin: polydata(rectangle(margin), np.array([[0, 1, 2, 3]]))
    colors = (TEAL, AMBER, NAVY, ORANGE, PURPLE)

    # ---------------------------------------------------------------- 1a. tower
    parts = surfaces(slab_X=slab_X, cellwise={"wall": [np.tile(g["wall"][g[f"quad_kj_{name}"][:, 0]], (STOREYS, 1)) for name in NAMES]})
    paraview("tower", parts)
    scene = Scene(middle + [0, 0, 12.6], (-36, -39, 27), 29.5, size)
    scene.add(ground(2.0), "#EDEDEB", edges=False, ambient=0.85)
    for f, b, surface in parts:
        if b is None:
            scene.add(surface, "#D9D9D5", edges=False, ambient=0.65)
        else:
            scene.add(surface, colors[(3 * f + 2 * b) % 5], edges=0.8)
    top = STOREYS * (HEIGHT + SLAB)
    frame(scene, "tower1a_building", dimensions=[
        ((LENGTH + 0.9, -0.0, 0), (LENGTH + 0.9, 0, top), r"$27$ m", (0.75, 0.52)),
        ((0, -1.0, 0), (LENGTH, -1.0, 0), r"$x$: $6.0$ m", (0.65, 0.05)),
        ((-1.0, 0, 0), (-1.0, WIDTH, 0), r"$y$: $4.9$ m", (0.16, 0.065))])

    # ---------------------------------------------------------------- 1b. one storey: the two modules and the slab
    scene = Scene((2.9, 2.75, 1.75), (-10.5, -12.5, 9.5), 29, size)
    for f, b, surface in parts[:3]:
        lift, moved = vtk.vtkTransform(), vtk.vtkTransformFilter()
        lift.Translate(*((0, 0, 1.8) if b is None else (0, 1.5 * b, 0)))
        moved.SetInputData(surface), moved.SetTransform(lift), moved.Update()
        if b is None:
            scene.add(moved.GetOutput(), "#D9D9D5", edges=False, ambient=0.65)
        else:
            scene.add(moved.GetOutput(), (TEAL, AMBER)[b], edges=1.4)
    frame(scene, "tower1b_storey", labels=[
        ("Slab, $0.2$ m", (0.30, 0.93), (1.2, 3.6, 4.5)),
        ("Flat ends, $6$ mm", (0.24, 0.13), (0, 0.15, 0.9)),
        ("Corrugated walls, $3$ mm", (0.72, 0.08), (3.2, 0.04, 0.35)),
        ("Door", (0.09, 0.27), (0, 1.0, 0.75))])

    # ---------------------------------------------------------------- 2. modes
    frequencies = modes["omega"] / (2 * np.pi)
    deformed = {}
    for k in range(8):
        shapes, slabs = [modes[f"shapes_{b}"][k] for b in range(2)], modes["slab_shapes"][k]
        largest = np.linalg.norm(slabs, axis=2).max()
        deformed[k] = surfaces([u / largest for u in shapes], slabs / largest, slab_X, scale=1.2)
        paraview(f"mode_{k + 1}", deformed[k])
    for name, group in (("tower2a_transversal", (0, 2, 4)), ("tower2b_longitudinal", (1, 6, 3))):
        fig = plt.figure(figsize=(3.5, 4.1))
        for column, k in enumerate(group):
            scene = Scene(middle + [0, 0, 12.8], (-36, -39, 27), 29.5, (700, 2160))
            scene.add(ground(0.8), "#EDEDEB", edges=False, ambient=0.85)
            for f, b, surface in deformed[k]:
                scene.add(surface, field="size", edges=False)
            ax = fig.add_axes([column / 3, 0, 1 / 3, 0.88])
            ax.imshow(scene.image(), interpolation="none")
            ax.axis("off")
            fig.text((column + 0.5) / 3, 0.99, f"Mode {k + 1}\n$T = {1 / frequencies[k]:.2f}$ s", ha="center", va="top", fontsize=9.5)
        save(fig, name, legend=False)


def stress_picture():
    """Von Mises stress of the first storey when the base shear is maximum, earthquake in y, mixed formulation."""
    data = np.load("data/direct_mixed.npz")
    slab_X = np.load("data/modes_mixed.npz")["slab_X"]
    for direction in "xy":
        stress = [1e3 * data[f"stress_{direction}_{b}"] for b in range(2)]                      # MPa
        mises = [von_mises(s) for s in stress]
        parts = surfaces([data[f"surface_{direction}_{b}"] for b in range(2)], data[f"slabs_{direction}"], slab_X, 1.0, {"stress_MPa": stress, "von_Mises_MPa": mises})
        paraview(f"earthquake_{direction}", parts)
    limit = 50 * np.ceil(np.percentile(np.concatenate([m[0] for m in mises]), 99.5) / 50)
    scene = Scene((3.0, 2.75, 1.05), (-10.5, -12.5, 9.5), 20, (1400, 1180))
    for f, b, surface in parts[:2]:
        lift, moved = vtk.vtkTransform(), vtk.vtkTransformFilter()
        lift.Translate(0, 1.5 * b, 0)
        moved.SetInputData(surface), moved.SetTransform(lift), moved.Update()
        scene.add(moved.GetOutput(), field="von_Mises_MPa", cells=True, limits=(0, limit), edges=1.0, ambient=0.75)
    fig = plt.figure(figsize=(3.5, 4.1))
    ax = fig.add_axes([0, 0.25, 1, 0.72])
    ax.imshow(scene.image(), interpolation="none")
    ax.axis("off")
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, limit), FIELD), cax=fig.add_axes([0.15, 0.17, 0.7, 0.035]), orientation="horizontal")
    bar.set_label("Von Mises stress [MPa]", fontsize=11)
    save(fig, "tower6a_stress", legend=False)
    print(f"largest von Mises stress of a quadrilateral, earthquake in y: {max(m.max() for m in mises):.0f} MPa")


# ====================================================================== plots
def von_mises(s):
    xx, yy, zz, xy, xz, yz = np.moveaxis(s, -1, 0)
    return np.sqrt(((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2) / 2 + 3 * (xy**2 + xz**2 + yz**2))


def table(name):
    return list(csv.DictReader(open(f"data/{name}.csv")))


def plots():
    present = [e for e in ELEMENTS if os.path.exists(f"data/direct_{e}.npz") and os.path.exists(f"data/modal_{e}.npz")]
    direct, modal = ({e: np.load(f"data/{kind}_{e}.npz") for e in present} for kind in ("direct", "modal"))

    # ---------------------------------------------------------------- 3a. convergence of the first frequency
    rows = table("convergence")
    reference = [float(r["f1_Hz"]) for r in rows if r["level"] == "reference" and r["element"] == "q2"][0]
    fig, ax = new_figure()
    for element, (label, color, marker) in ELEMENTS.items():
        N, f = np.array([(int(r["N"]), float(r["f1_Hz"])) for r in rows if r["element"] == element and r["level"] != "reference"]).T
        ax.loglog(N, 100 * np.abs(f / reference - 1), color=color, marker=marker, label=label)
    ax.axhspan(0.1, 0.5, color="0.9", zorder=0)
    ax.text(0.03, 0.03, "Uncertainty of the reference", transform=ax.transAxes, fontsize=9.5)
    ax.set(xlabel="Degrees of freedom", ylabel=f"Error of the first frequency [{PERCENT}]", ylim=(0.25, 100))
    ax.set_yticks([1, 10, 100], ["1", "10", "100"])
    save(fig, "tower3a_convergence")

    # ---------------------------------------------------------------- 3b. periods of the tower
    fig, ax = new_figure()
    exact = np.array(periods("reference"))
    for i, (element, (label, color, _)) in enumerate(ELEMENTS.items()):
        ax.bar(np.arange(5) + (i - 1.5) * 0.2, 100 * (1 - np.array(periods(element)) / exact), 0.19, color=color, label=label)
    ax.set(ylabel=f"Reduction of the period [{PERCENT}]", xlabel="Mode of the tower", xticks=range(5), ylim=(0, 35))
    ax.set_xticklabels(["1st, $y$", "1st, $x$", "2nd, $y$", "Torsion", "3rd, $y$"], fontsize=8.5)
    ax.grid(False, axis="x")
    save(fig, "tower3b_periods")

    # ---------------------------------------------------------------- 4. histories in the direction y, mixed formulation
    for name, key, factor, storey, label in (("tower4a_roof", "displacement", 1e3, -1, "Displacement of the roof [mm]"), ("tower4b_shear", "shear", 1e6, 0, "Base shear [kN]")):
        fig, ax = new_figure()
        t = direct["mixed"]["t"]
        window = (t >= 6) & (t <= 14)
        ax.plot(t[window], factor * direct["q1"][key][window, storey, 1], color=PURPLE, lw=1.0, label=r"$Q_1^3\Lambda^0$, direct")
        ax.plot(t[window], factor * direct["mixed"][key][window, storey, 1], color=ORANGE, label="Mixed, direct")
        ax.plot(t[window][::20], factor * modal["mixed"][key + "_y"][window, storey][::20], color=TEAL, ls="none", marker="o", ms=3.5, label="Mixed, modal")
        ax.set(xlabel="Time [s]", ylabel=label, xlim=(6, 14))
        save(fig, name)

    # ---------------------------------------------------------------- 5. storeys, direction y
    storeys = np.arange(1, STOREYS + 1)
    drift = lambda u: 1e3 * np.abs(np.diff(u, axis=1, prepend=0)).max(axis=0) / (HEIGHT + SLAB)
    for name, values, spectral, label in (("tower5a_shear", lambda d: 1e6 * np.abs(d["shear"][:, :, 1]).max(axis=0), 1e6 * modal["mixed"]["shear_cqc_y"], "Shear of the storey [kN]"),
                                          ("tower5b_drift", lambda d: drift(d["displacement"][:, :, 1]), 1e3 * modal["mixed"]["drift_cqc_y"], r"Drift of the storey, $\Delta u\,/\,h$ [$10^{-3}$]")):
        fig, ax = new_figure()
        for element in present:
            text, color, marker = ELEMENTS[element]
            line = dict(ls="-") if element in ("mixed", "q1") else dict(ls="none")
            ax.plot(values(direct[element]), storeys, color=color, marker=marker, ms=5, label=text, **line)
        ax.plot(spectral, storeys, "k--", lw=1.1, label="CQC (mixed)")
        ax.set(xlabel=label, ylabel="Storey", yticks=storeys, ylim=(0.5, 10.5))
        ax.set_xlim(left=0)
        save(fig, name)

    # ---------------------------------------------------------------- 6b. vertical stress at the base of the outer wall y = 4.9 m
    k, j = g["quad_kj_blind"].T
    base = (g["wall"][k] == 2) & (j == 0)
    x = (g["P"][k[base], 0] + g["P"][k[base] + 1, 0]) / 2
    fig, ax = new_figure()
    for element in present:
        text, color, marker = ELEMENTS[element]
        sign = np.sign(direct[element]["shear"][direct[element]["instant"][1], 0, 1])
        line = dict(ls="-", lw=1.2) if element in ("mixed", "q1") else dict(ls="none")
        ax.plot(x, sign * 1e3 * direct[element]["stress_y_1"][0][base, 2], color=color, marker=marker, ms=3, label=text, **line)
    ax.set(xlabel="$x$ [m]", ylabel=r"Vertical stress at the base, $\sigma_{zz}$ [MPa]", xlim=(0, 6))
    save(fig, "tower6b_base")

    # ---------------------------------------------------------------- synthetic record (Appendix E)
    r, S = np.genfromtxt("data/record.csv", delimiter=",", names=True), np.genfromtxt("data/spectrum.csv", delimiter=",", names=True)
    fig, ax = new_figure()
    ax.semilogx(S["T_s"], S["record_m_s2"] / 9.81, color=ORANGE, label="Synthetic record")
    ax.semilogx(S["T_s"], S["target_m_s2"] / 9.81, "k--", lw=1.1, label="NCh433, $R^*=1$")
    ax.set(xlabel="Period [s]", ylabel="Spectral acceleration [$g$]", ylim=(0, None), xlim=(0.02, 6))
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    ax.minorticks_off()
    save(fig, "record1a_spectrum")

    fig, ax = new_figure()
    ax.plot(r["t_s"], r["a_m_s2"] / 9.81, color=ORANGE, lw=0.5)
    ax.set(xlabel="Time [s]", ylabel="Acceleration of the ground [$g$]", xlim=(0, 40), ylim=(-0.35, 0.35))
    save(fig, "record1b_acceleration", legend=False)

    fig, ax = new_figure()
    ax.plot(r["t_s"], 100 * r["v_m_s"], color=PURPLE, lw=0.9, label="Velocity [cm/s]")
    ax.plot(r["t_s"], 100 * r["d_m"], color=TEAL, lw=1.6, label="Displacement [cm]")
    ax.set(xlabel="Time [s]", ylabel="Motion of the ground", xlim=(0, 40))
    save(fig, "record2a_motion")

    e = np.genfromtxt("data/matching.csv", delimiter=",", names=True)
    fig, ax = new_figure()
    ax.semilogy(e["iteration"], 100 * e["max_error"], color=ORANGE, marker="D", ms=4)
    ax.set(xlabel="Iteration", ylabel=f"Largest error of the spectrum [{PERCENT}]", xlim=(-0.5, 30.5), ylim=(4, 200))
    ax.set_yticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"])
    ax.minorticks_off()
    save(fig, "record2b_matching", legend=False)


def periods(element):
    """Periods of the first modes: y (1st), x (1st), y (2nd), torsion, y (3rd)."""
    rows = [{key: float(value) for key, value in r.items()} for r in table(f"modes_{element}")][:8]
    torsion = [r for r in rows if abs(r["roof_rotation"]) * LENGTH / 2 > np.hypot(r["roof_ux"], r["roof_uy"])]
    x, y = ([r for r in rows if r not in torsion and r[f"mass_{d}"] > 0.02] for d in "xy")
    return [r["T_s"] for r in (y[0], x[0], y[1], torsion[0], y[2])]


if __name__ == "__main__":
    if "plots" not in sys.argv:
        pictures()
        stress_picture()
    if "pictures" not in sys.argv:
        plots()
