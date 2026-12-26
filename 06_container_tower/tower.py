"""
Ten-storey tower made of container modules: ASSEMBLY AND SOLUTION, module by module
===================================================================================
This file is not a study. It contains the operations with the tower that the scripts 5 to 7 share, and it
reads the matrices of the modules made by the scripts 2 to 4 (paper, Appendix F).

The lower and the upper edges of a module are welded to the slabs. Their displacement is that of the slab
at the same point,  u_edge = N u_slab , where N contains the shape functions of the slab. The unknowns of the
tower are the ones of the slabs and the ones of the modules, except those of the edges.

All the storeys are equal. For  A = c1 M + c2 K  the interior of a module is eliminated with a factorization
that is the same in all of them:

        [ A_II  C ] [ x_I ]   [ r_I ]            y = A_II^-1 r_I
        [ C^T   D ] [ x_s ] = [ r_s ]    =>      (D - C^T W) x_s = r_s - C^T y ,       W = A_II^-1 C
                                                 x_I = y - W x_s

The system of the slabs is the sum of the contributions (D - C^T W) of the modules. The memory needed is that
of one module of each type, and not that of the complete building.

A vector of the tower is an array with the slabs first and then the modules of each position of the plan. In
each block the row  storeys * i + f  is the unknown i of the storey f.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from petsc4py import PETSc


def rayleigh(xi=0.05, modes=(1, 5)):
    """Coefficients alpha_R and beta_R: damping ratio xi in two modes of the mixed formulation."""
    f = np.loadtxt("data/modes_mixed.csv", delimiter=",", skiprows=1, usecols=1)
    a, b = 2 * np.pi * f[[k - 1 for k in modes]]
    return 2 * xi * a * b / (a + b), 2 * xi / (a + b)


def factorize(A):
    """LDL^T factorization of a symmetric sparse matrix with MUMPS. Returns the function b -> A^-1 b (b: several columns)."""
    A = sp.csr_matrix(A)
    A.sort_indices()
    matrix = PETSc.Mat().createAIJ(A.shape, csr=(A.indptr.astype(PETSc.IntType), A.indices.astype(PETSc.IntType), A.data))
    pc = PETSc.PC().create()
    pc.setOperators(matrix)
    pc.setType("cholesky")
    pc.setFactorSolverType("mumps")
    pc.setFactorSetUpSolverType()
    pc.getFactorMatrix().setMumpsIcntl(14, 200)                      # additional memory for the pivots [%]
    pc.setUp()
    factor = pc.getFactorMatrix()

    def solve(b):
        B = PETSc.Mat().createDense(b.shape, array=np.array(b, order="F"))
        X = PETSc.Mat().createDense(b.shape, array=np.zeros(b.shape, order="F"))
        factor.matSolve(B, X)
        x = X.getDenseArray().copy()
        B.destroy(); X.destroy()
        return x
    solve.memory = factor.getMumpsInfog(19)                          # [MB]
    solve.keep = (matrix, pc)
    return solve


def interpolation(points, X, unknowns, z_face, nx, ny):
    """Matrix N: displacement of the face z = z_face of a slab, with nodes X and nx x ny elements, at the points (x, y).
    One column per unknown of the slab. The displacements are the first ones."""
    face = np.flatnonzero(np.abs(X[:, 2] - z_face) < 1e-9)
    grids = [np.unique(np.round(X[face, i], 9)) for i in (0, 1)]
    node = np.empty([len(grid) for grid in grids], int)
    node[tuple(np.searchsorted(grid, np.round(X[face, i], 9)) for i, grid in enumerate(grids))] = face

    def shape(s, grid, n):
        """Nodes and shape functions in one direction, linear or quadratic."""
        degree = (len(grid) - 1) // n
        element = np.clip((s / grid[-1] * n).astype(int), 0, n - 1)
        r = s / grid[-1] * n - element
        values = (1 - r, r) if degree == 1 else ((1 - r) * (1 - 2 * r), 4 * r * (1 - r), r * (2 * r - 1))
        return [(degree * element + i, value) for i, value in enumerate(values)]

    rows = np.arange(len(points))
    N = sum(sp.csr_matrix((vx * vy, (rows, node[ix, iy])), shape=(len(points), len(X)))
            for ix, vx in shape(points[:, 0], grids[0], nx) for iy, vy in shape(points[:, 1], grids[1], ny))
    N = sp.kron(N, sp.identity(3), format="csr")
    N.resize(N.shape[0], unknowns)
    return N


class Tower:
    """element: mixed, q1, q2 or solsh_b.  plan: type of module in each position."""

    def __init__(self, element, level=1, storeys=10, plan=("windows", "blind")):
        data = np.load(f"data/matrices/{element}_{level}.npz")
        g = np.load(f"data/mesh_{level}.npz")
        read = lambda part, key: sp.csr_matrix((data[f"{part}_{key}_data"], data[f"{part}_{key}_indices"], data[f"{part}_{key}_indptr"]),
                                               shape=data[f"{part}_{key}_shape"])
        small = "" if len(plan) == 2 else "_small"
        self.element, self.storeys, self.plan = element, storeys, plan
        self.height, self.thickness = float(g["height"]), float(g["slab_thickness"])
        self.offsets, self.length, self.width = g["offsets"], float(g["length"]), float(g["slab_width" + small])

        X = self.slab_X = data[f"slab{small}_X"]
        self.slab = {key: read(f"slab{small}", key) for key in "KM"}
        ns = self.n_slab = self.slab["K"].shape[0]
        self.start = [0, ns * storeys]                               # first row of each block of a vector

        self.modules = []
        for name, y0 in zip(plan, self.offsets):
            x = data[f"{name}_X"]
            n = data[f"{name}_K_shape"][0]
            edges = [np.flatnonzero(np.abs(x[:, 2] - z) < 1e-9) for z in (0.0, self.height)]
            tied = np.concatenate([(3 * nodes[:, None] + np.arange(3)).ravel() for nodes in edges])
            free = np.setdiff1d(np.arange(n), tied)
            # the lower edge lies on the upper face of the slab below, and the upper edge under the next slab
            T = sp.block_diag([interpolation(x[nodes, :2] + [0, y0], X, ns, z, int(g["slab_nx" + small]), int(g["slab_ny" + small]))
                               for nodes, z in zip(edges, (self.thickness, 0.0))], format="csr")
            touched = np.unique(T.indices)                           # unknowns of both slabs: below, and above + ns
            T = T[:, touched]
            blocks = {}
            for key in "KM":
                A = read(name, key)
                blocks[key] = (A[free][:, free], (A[free][:, tied] @ T).tocsr(), (T.T @ A[tied][:, tied] @ T).tocsr())
            k, j = g[f"nodes_{name}"].T                              # nodes of both faces, to draw the middle surface
            faces = [cKDTree(x).query(np.column_stack([g["P"][k] + side * g["m"][k] / 2, g["z"][j]]))[1] for side in (-1, 1)]
            self.modules.append(dict(name=name, X=x, n=n, free=free, tied=tied, T=T, touched=touched, blocks=blocks,
                                     stress=read(name, "S"), faces=faces))
            self.start.append(self.start[-1] + len(free) * storeys)
        self.size = self.start[-1]

    # -------------------------------------------------------------- vectors
    def block(self, x, b):
        """View of a block: one row per unknown and one column per storey (and per column of x)."""
        return x[self.start[b]:self.start[b + 1]].reshape((self.start[b + 1] - self.start[b]) // self.storeys, -1)

    def around(self, x, columns):
        """Displacements of the slab below and of the slab above each storey. The ground does not move."""
        above = self.block(x, 0)
        below = np.zeros_like(above)
        below[:, columns:] = above[:, :-columns]
        return np.vstack([below, above])

    def add_to_slabs(self, y, r, touched, columns):
        """Adds the forces r of the modules on the slabs below and above."""
        ns, slabs = self.n_slab, self.block(y, 0)
        low = touched < ns
        slabs[touched[low], :-columns or None] += r[low][:, columns:]
        slabs[touched[~low] - ns] += r[~low]

    def unit(self, direction, first=0):
        """Unit displacement in one direction (0, 1, 2) of the storeys from the given one to the top."""
        x = np.zeros((self.size, 1))
        self.block(x, 0)[np.arange(direction, 3 * len(self.slab_X), 3), first:] = 1
        for b, m in enumerate(self.modules):
            is_displacement = m["free"] < 3 * len(m["X"])
            self.block(x, b + 1)[is_displacement & (m["free"] % 3 == direction), first:] = 1
        return x[:, 0]

    def module(self, x, b, storey):
        """All the unknowns of a module, including the displacements of its edges, for a vector x with one column."""
        m, x = self.modules[b], x.reshape(-1, 1)
        full = np.empty(m["n"])
        full[m["free"]] = self.block(x, b + 1)[:, storey]
        full[m["tied"]] = m["T"] @ self.around(x, 1)[m["touched"], storey]
        return full

    def surface(self, x):
        """Displacement of the middle surface of all the modules (list of arrays: storeys, nodes, 3) and of the slabs."""
        modules = []
        for b, m in enumerate(self.modules):
            u = np.array([self.module(x, b, f)[:3 * len(m["X"])].reshape(-1, 3) for f in range(self.storeys)])
            modules.append((u[:, m["faces"][0]] + u[:, m["faces"][1]]) / 2)
        slabs = self.block(x.reshape(-1, 1), 0)[:3 * len(self.slab_X)].T.reshape(self.storeys, -1, 3)
        return modules, slabs

    def stress(self, x):
        """Mean stress (xx, yy, zz, xy, xz, yz) of the quadrilaterals of all the modules (list of arrays: storeys, quads, 6)."""
        return [np.array([m["stress"] @ self.module(x, b, f) for f in range(self.storeys)]).reshape(self.storeys, -1, 6)
                for b, m in enumerate(self.modules)]

    # -------------------------------------------------------------- operators
    def multiply(self, key, x):
        """K x or M x."""
        shape, x = x.shape, x.reshape(self.size, -1)
        columns, y = x.shape[1], np.zeros(x.shape)
        self.block(y, 0)[:] = self.slab[key] @ self.block(x, 0)
        around = self.around(x, columns)
        for b, m in enumerate(self.modules):
            A, C, D = m["blocks"][key]
            interior, slabs = self.block(x, b + 1), around[m["touched"]]
            self.block(y, b + 1)[:] = A @ interior + C @ slabs
            self.add_to_slabs(y, C.T @ interior + D @ slabs, m["touched"], columns)
        return y.reshape(shape)

    def factorize(self, c1, c2, store=True):
        """Factorization of  A = c1 M + c2 K . Returns the function r -> A^-1 r.
        The matrix W is computed once. If it is not stored, x_I is obtained with a second solution (large meshes)."""
        ns, storeys = self.n_slab, self.storeys
        combine = lambda M, K: c1 * M + c2 * K
        every = sp.identity(storeys)
        not_last = sp.diags(np.r_[np.ones(storeys - 1), 0])          # slabs with a storey above
        next_one = sp.diags([np.ones(storeys - 1)], [1], shape=(storeys, storeys))
        S = sp.kron(combine(self.slab["M"], self.slab["K"]), every)
        eliminated, memory = [], 0
        for m in self.modules:
            A, C, D = (combine(M, K).tocsr() for M, K in zip(m["blocks"]["M"], m["blocks"]["K"]))
            solve = factorize(A)
            W, condensed = [], D.toarray()
            for some in np.array_split(np.arange(C.shape[1]), C.shape[1] // 200 + 1):      # groups of columns
                part = solve(C[:, some].toarray())
                condensed[:, some] -= C.T @ part
                W += [part] if store else []
            W = np.hstack(W) if store else None
            eliminated.append((solve, C, W))
            memory += solve.memory + (W.nbytes / 1e6 if store else 0)
            low = m["touched"] < ns
            position = lambda rows: sp.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))), shape=(ns, len(rows)))
            below, above = position(m["touched"][low]), position(m["touched"][~low] - ns)
            S = S + sp.kron(above @ condensed[np.ix_(~low, ~low)] @ above.T, every) + sp.kron(below @ condensed[np.ix_(low, low)] @ below.T, not_last)
            coupling = below @ condensed[np.ix_(low, ~low)] @ above.T
            S = S + sp.kron(coupling, next_one) + sp.kron(coupling.T, next_one.T)
        solve_slabs = factorize(S)

        def solve_tower(r):
            shape, r = r.shape, r.reshape(self.size, -1)
            columns, x = r.shape[1], np.empty(r.shape)
            loads = r[:self.start[1]].copy()                         # forces on the slabs
            interior = []
            for b, (m, (solve, C, _)) in enumerate(zip(self.modules, eliminated)):
                interior.append(solve(self.block(r, b + 1)))
                self.add_to_slabs(loads, -(C.T @ interior[b]), m["touched"], columns)
            x[:self.start[1]] = solve_slabs(loads)
            around = self.around(x, columns)
            for b, (m, (solve, C, W)) in enumerate(zip(self.modules, eliminated)):
                slabs = around[m["touched"]]
                self.block(x, b + 1)[:] = interior[b] - W @ slabs if store else solve(self.block(r, b + 1) - C @ slabs)
            return x.reshape(shape)
        solve_tower.memory = memory + solve_slabs.memory             # [MB]
        return solve_tower
