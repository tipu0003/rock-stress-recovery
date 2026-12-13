"""Three-dimensional trilinear finite elements for volumetric eigenstrain loads."""
import itertools
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.sparse.linalg import splu


# Each row is one vertex in x,y,z order. Displacement DOFs are node-interleaved.
_C = np.indices((2, 2, 2)).reshape(3, -1)[::-1].T.copy()

def _B(point):
    # Engineering strain components xx, yy, zz, yz, xz, xy on [0,1]^3.
    a = np.where(_C, point, 1.0 - point)
    gx, gy, gz = ((2*_C-1) * a[:,[1,2,0]] * a[:,[2,0,1]]).T
    b = np.zeros((6, 24))
    b[0,0::3], b[1,1::3], b[2,2::3] = gx, gy, gz
    b[3,1::3], b[3,2::3] = gz, gy
    b[4,0::3], b[4,2::3] = gz, gx
    b[5,0::3], b[5,1::3] = gy, gx
    return b

def _brick(nu):
    mu = 1.0 / (2*(1+nu))
    lam = 2*mu*nu/(1-2*nu)
    D = np.diag([2*mu]*3+[mu]*3)
    D[:3,:3] += lam
    Q = np.stack([_B(p) for p in 0.5+(_C-0.5)/np.sqrt(3.)])
    K = sum(b.T @ D @ b for b in Q)/8
    K = (K+K.T)/2
    K[np.abs(K)<2e-16] = 0.
    # The centroid gives the exact volume average for a trilinear gradient.
    S = D @ _B(0.5)
    f = S[:3].sum(axis=0)/3.
    return K, S, f

def _assemble(ed, ke, nd):
    i,j = np.nonzero(ke)
    vals = np.tile(ke[i,j], len(ed))
    return sparse.coo_matrix((vals, (ed[:,i].ravel(),ed[:,j].ravel())),
                             shape=(nd,nd)).tocsr()


def group(mask):
    """Permutations on the active cells, including the identity."""
    grid = np.full(mask.shape, -1)
    grid[mask] = np.arange(mask.sum())
    out = []
    for z, y, turn in itertools.product((1, -1), (1, -1), range(4)):
        rotated = np.rot90(grid[::z, ::y, :], turn, axes=(1, 2))
        if not np.array_equal(rotated >= 0, mask):
            raise ValueError("The mask lacks the required grid symmetries")
        out.append(rotated[mask])
    return np.stack(out)


def centred_symmetric(a):
    s = (a + a.T) / 2
    return s - s.mean(0, keepdims=True) - s.mean(1, keepdims=True) + s.mean()


class Elasticity:
    """Free elastic solid with E=1. Cells and volumes are in parent coordinates."""

    def __init__(self, mask, refinement=1, nu=0.25):
        self.mask = mask
        self.r = refinement
        self.cells = self.expand(mask)
        self.ke, self.S, self.f = _brick(nu)
        xyz = np.argwhere(self.cells)[:, ::-1]
        nodes, inverse = np.unique((xyz[:, None, :] + _C).reshape(-1, 3),
                                   axis=0, return_inverse=True)
        self.ed = (3 * inverse.reshape(-1, 8, 1) + np.arange(3)).reshape(-1, 24)
        self.K = _assemble(self.ed, self.ke, 3 * len(nodes))
        # A three-point gauge removes only the six rigid displacements.
        x, y, z = nodes.T
        bottom = np.flatnonzero(z == z.min())
        ym = np.bincount(y[bottom]).argmax()
        row = bottom[y[bottom] == ym]
        a, b = row[x[row].argmin()], row[x[row].argmax()]
        c = bottom[np.argmax(abs(y[bottom] - ym))]
        free = np.ones(len(nodes) * 3, bool)
        free[[3*a, 3*a+1, 3*a+2, 3*b+1, 3*b+2, 3*c+2]] = False
        self.free = free
        k = self.K[free][:, free]
        if self.r == 1:
            self.solve = splu(k.tocsc(), permc_spec="MMD_AT_PLUS_A",
                              diag_pivot_thresh=0.,
                              options={"SymmetricMode": True}).solve
        else:
            # Independent replay of the refined reference with band Cholesky.
            a = sparse.tril(k, format="coo")
            offsets = a.row - a.col
            band = np.zeros((offsets.max()+1, k.shape[0]), order="F")
            band[offsets, a.col] = a.data
            factor = cholesky_banded(band, lower=True, overwrite_ab=True)
            self.solve = lambda b: cho_solve_banded((factor, True), b)

    def expand(self, a):
        return a.repeat(self.r, 0).repeat(self.r, 1).repeat(self.r, 2)

    def response(self, load):
        """Return compression-positive mean stress averaged over each parent."""
        grid = np.zeros(self.mask.shape)
        grid[self.mask] = load
        e = self.expand(grid)[self.cells]
        b = np.bincount(self.ed.ravel(), (e[:, None] * self.f).ravel(),
                        minlength=self.K.shape[0])
        u = np.zeros_like(b)
        u[self.free] = self.solve(b[self.free])
        np.testing.assert_allclose(np.linalg.norm(self.K @ u - b), 0,
                                   atol=1.e-8 * max(1., np.linalg.norm(b)))
        # Use child units internally and normalize the energy to parent volume.
        v = u[self.ed]
        v = v - np.tile(v[:, :3], 8) - e[:, None] * _C.ravel() / 3
        energy = np.sum((v @ self.ke) * v) / (2 * self.r**3)
        stress = np.zeros((*self.cells.shape, 6))
        stress[self.cells] = v @ self.S.T
        z, y, x = self.mask.shape
        r = self.r
        avg = stress.reshape(z, r, y, r, x, r, 6).mean((1, 3, 5))
        out = -avg[self.mask, :3].mean(1)
        np.testing.assert_allclose(load @ out, 2 * energy, atol=1.e-9, rtol=1.e-9)
        return out

    def operator(self):
        """One unit-load solve per symmetry orbit."""
        perm = group(self.mask)
        n = self.mask.sum()
        sums = np.zeros((n, n))
        counts = np.zeros(n)
        for i in np.unique(perm.min(axis=0)):
            source = np.zeros(n)
            source[i] = 1.
            stress = self.response(source)
            for p in perm:
                j = np.argmax(p == i)
                sums[:, j] += stress[p]
                counts[j] += 1
        if counts.min() == 0:
            raise RuntimeError("Incomplete symmetry orbit")
        return centred_symmetric(sums / counts)
