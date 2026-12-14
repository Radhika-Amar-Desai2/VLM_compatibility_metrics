"""Gromov-Wasserstein distance between image and text embeddings, following
"Rethinking Model Selection in VLM Through the Lens of Gromov-Wasserstein Distance" (arXiv 2605.01325).

Recipe: angular intra-modal distances -> median-ratio scale matching -> POT conditional-gradient GW
(uniform weights, 1000 iterations). Everything stays on the tensors' device.
"""
import ot
import torch


def pairwise_angular(X: torch.Tensor) -> torch.Tensor:
    """d(x, x') = arccos(cos_sim(x, x')) for an (N, D) matrix."""
    Xn = torch.nn.functional.normalize(X, dim=-1)
    D = torch.arccos((Xn @ Xn.T).clamp(-1.0, 1.0))
    D.fill_diagonal_(0.0)
    return D


def offdiag_median(D: torch.Tensor) -> torch.Tensor:
    n = D.shape[0]
    return D[~torch.eye(n, dtype=torch.bool, device=D.device)].median()


def median_match(D_x: torch.Tensor, D_y: torch.Tensor) -> torch.Tensor:
    """Eq. 3: rescale D_x so its off-diagonal median equals that of D_y."""
    return D_x * (offdiag_median(D_y) / offdiag_median(D_x))


def gw_from_distances(D_x: torch.Tensor, D_y: torch.Tensor, max_iter: int = 1000) -> torch.Tensor:
    """GW discrepancy between two precomputed (already scale-matched) distance matrices."""
    n = D_x.shape[0]
    D_x, D_y = D_x.double(), D_y.double()
    p = torch.full((n,), 1.0 / n, dtype=D_x.dtype, device=D_x.device)
    return ot.gromov.gromov_wasserstein2(D_x, D_y, p, p, "square_loss", max_iter=max_iter)


def gw_distance(X: torch.Tensor, Y: torch.Tensor, max_iter: int = 1000) -> float:
    """X: (N, Dv) image features, Y: (N, Dt) text features (row i of each is a pair)."""
    D_x, D_y = pairwise_angular(X), pairwise_angular(Y)
    return gw_from_distances(median_match(D_x, D_y), D_y, max_iter).item()
