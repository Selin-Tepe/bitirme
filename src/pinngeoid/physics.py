"""Physics terms from a scalar potential network T(x, y, z), differentiated w.r.t. *physical* ECEF
coordinates [m]. Any normalisation lives inside the network, so the chain rule is automatic.

    Laplacian        = trace of the Hessian
    dT/dr            = grad(T) . r_hat,   r = |x| (geocentric)
    gravity anomaly  = -dT/dr - 2T/r      (spherical approximation, 'fundamental equation')
    gravity disturb. = -dT/dr
"""
import torch


def potential_derivatives(model, xyz, laplacian=True):
    """Return T, grad T [N,3] and (optionally) the Laplacian [N] at points xyz [N,3] (float64 advised)."""
    x = xyz.detach().clone().requires_grad_(True)
    t = model(x).reshape(-1)
    (g,) = torch.autograd.grad(t.sum(), x, create_graph=True)
    lap = None
    if laplacian:
        lap = torch.zeros_like(t)
        for i in range(3):
            (gi,) = torch.autograd.grad(g[:, i].sum(), x, create_graph=True)
            lap = lap + gi[:, i]
    return t, g, lap


def gravity_terms(t, g, xyz):
    """Gravity disturbance and anomaly [m s^-2] from T and its gradient at xyz."""
    r = xyz.norm(dim=1)
    dt_dr = (g * xyz).sum(dim=1) / r
    dist = -dt_dr
    anom = -dt_dr - 2.0 * t / r
    return dist, anom


def gravity_terms_rhat(t, g, rhat, r):
    """Same as gravity_terms but with precomputed unit radial vector and radius (float64 constants).

    Lets the network work on small centre-relative coordinates (float32-safe) while the radial
    direction still comes from the absolute position.
    """
    dt_dr = (g * rhat).sum(dim=1)
    return -dt_dr, -dt_dr - 2.0 * t / r
