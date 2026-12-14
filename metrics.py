"""Image-text representation compatibility metrics. All inputs/outputs stay on-device; only scalars leave."""
import torch
import torch.nn.functional as F

from gw_distance import gw_from_distances, median_match, pairwise_angular


class Pair:
    """Paired features V (N, Dv) and T (N, Dt) with lazily cached shared intermediates."""

    def __init__(self, V, T, gw_iters=1000):
        self.V, self.T, self.gw_iters = V, T, gw_iters
        self._cache = {}

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def Vc(self):
        return self._get("Vc", lambda: self.V - self.V.mean(0))

    @property
    def Tc(self):
        return self._get("Tc", lambda: self.T - self.T.mean(0))

    @property
    def Dv(self):
        return self._get("Dv", lambda: pairwise_angular(self.V))

    @property
    def Dt(self):
        return self._get("Dt", lambda: pairwise_angular(self.T))


def _ranks(x):
    return x.argsort().argsort().float()


def gw(p: Pair):
    return gw_from_distances(median_match(p.Dv, p.Dt), p.Dt, p.gw_iters).item()


def linear_cka(p: Pair):
    K, L = p.Vc @ p.Vc.T, p.Tc @ p.Tc.T
    n = K.shape[0]
    H = torch.eye(n, device=K.device) - 1.0 / n
    K, L = H @ K @ H, H @ L @ H
    return ((K * L).sum() / (K.norm() * L.norm())).item()


def rsa(p: Pair):
    """Spearman correlation between the upper triangles of the two angular distance matrices."""
    iu = torch.triu_indices(p.Dv.shape[0], p.Dv.shape[0], offset=1, device=p.Dv.device)
    a, b = _ranks(p.Dv[iu[0], iu[1]]), _ranks(p.Dt[iu[0], iu[1]])
    a, b = a - a.mean(), b - b.mean()
    return ((a * b).sum() / (a.norm() * b.norm())).item()


def mutual_knn(p: Pair, k=10):
    """Mean fraction of shared k-nearest neighbours (cosine) between the two spaces."""
    def knn_mask(X):
        Xn = F.normalize(X, dim=-1)
        s = Xn @ Xn.T
        s.fill_diagonal_(-float("inf"))
        idx = s.topk(k, dim=1).indices
        return torch.zeros_like(s, dtype=torch.bool).scatter_(1, idx, True)
    return (knn_mask(p.V) & knn_mask(p.T)).sum(1).float().mean().item() / k


def procrustes(p: Pair):
    """Orthogonal Procrustes similarity: nuclear norm of X^T Y with centred, unit-Frobenius X, Y.
    Equivalent to zero-padding to equal dim; 1 = perfect rotation match."""
    X, Y = p.Vc / p.Vc.norm(), p.Tc / p.Tc.norm()
    return torch.linalg.svdvals(X.T @ Y).sum().item()


def ridge_r2(p: Pair, alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    """Predict text features from image features with ridge regression (dual form).
    70/15/15 train/select-alpha/test split; alpha is relative to mean Gram eigenvalue. Variance-weighted R^2."""
    n = p.V.shape[0]
    perm = torch.arange(n, device=p.V.device)  # pairs are already randomly sampled
    tr, va, te = perm[: int(.7 * n)], perm[int(.7 * n): int(.85 * n)], perm[int(.85 * n):]
    X, Y = p.V.double(), p.T.double()
    mx, my = X[tr].mean(0), Y[tr].mean(0)
    X, Y = X - mx, Y - my

    def fit_score(alpha, ev):
        K = X[tr] @ X[tr].T
        a = alpha * K.diagonal().mean()
        W = X[tr].T @ torch.linalg.solve(K + a * torch.eye(len(tr), device=K.device, dtype=K.dtype), Y[tr])
        err = ((X[ev] @ W - Y[ev]) ** 2).sum()
        return 1 - err / (Y[ev] ** 2).sum()

    best = max(alphas, key=lambda a: fit_score(a, va).item())
    return fit_score(best, te).item()


def svcca(p: Pair, var_keep=0.99):
    """SVCCA: SVD-truncate each view to var_keep variance, then mean canonical correlation."""
    def basis(Xc):
        U, S, _ = torch.linalg.svd(Xc.double(), full_matrices=False)
        e = (S ** 2).cumsum(0) / (S ** 2).sum()
        return U[:, : int((e < var_keep).sum().item()) + 1]  # orthonormal columns
    return torch.linalg.svdvals(basis(p.Vc).T @ basis(p.Tc)).mean().item()


# name -> (fn, higher_is_better)
METRICS = {
    "gw": (gw, False),
    "cka": (linear_cka, True),
    "rsa": (rsa, True),
    "mutual_knn": (mutual_knn, True),
    "procrustes": (procrustes, True),
    "ridge_r2": (ridge_r2, True),
    "svcca": (svcca, True),
}
