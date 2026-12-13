"""Training of the residual-potential network (PINN, or DDN with the Laplace weight set to zero).

Data are residual gravity observations (m/s^2): terrestrial -> anomaly, airborne -> disturbance.
Anti-overfitting built in: validation is a *spatial block* hold-out (never GSVS17), early stopping on
the validation data misfit, best weights restored, train/validation gap recorded.
"""
import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from . import coords
from .models.mlp import PotentialNet
from .physics import gravity_terms_rhat, potential_derivatives

DEFAULTS = dict(hidden=128, layers=4, activation="tanh", fourier_sigma=None, fourier_features=64,
                output_scale=10.0,            # m^2/s^2: typical size of the residual potential
                w_g=1.0, w_d=1.0, w_L=1.0,    # PINN. DDN: w_L = 0 (everything else identical)
                w_T=0.0, alpha_T=3.0,         # prior on T itself: mean((T/alpha_T)^2) at collocation points. alpha_T = gamma*0.3 m,
                                              # the a-priori size of the residual geoid after REFB+RTM (NOT fitted on GSVS17)
                alpha_L=1e-8,               # 1/s^2 (10 Eotvos): scale of the Laplacian residual
                lr=1e-3, lr_final=1e-5, steps=6000, batch=4096,
                n_colloc=2048, resample_every=200, val_every=100, patience=12,
                dtype="float32", seed=0, min_steps=3000,
                w_z=0.0, sigma_z=0.03,        # GPS/levelling zeta rows (kind "gpsbm"): weight and noise [m]; off unless rows exist
                weight_decay=0.0)             # decay towards the INITIAL weights, i.e. towards T = 0


@dataclass
class TrainResult:
    state: dict
    cfg: dict
    history: list = field(default_factory=list)
    best_step: int = -1
    train_misfit: float = float("nan")      # data misfit on ALL training points at the best weights
    val_misfit: float = float("nan")
    val_zero: float = float("nan")          # validation misfit of T=0 (REFB+RTM baseline); best < this = real gain
    gap: float = float("nan")               # val / train (1 = no generalisation gap)
    wall_s: float = 0.0
    gpu_mem_mb: float = 0.0
    stopped_early: bool = False
    failed: bool = False
    bias: float = 0.0                       # fitted offset of the terrestrial anomalies [m/s^2]; fit_bias=2: mean over surveys
    bias_vec: list = field(default_factory=list)   # fit_bias=2: offset per group, index = group + 1 (0 = small surveys)


def _prep(df, centre, dtype, device):
    """Constants for one observation set: relative coordinates, radial unit vector, radius, target, kind mask."""
    x, y, z = coords.geodetic_to_ecef(df["lat"].to_numpy(), df["lon"].to_numpy(), df["h_ell"].to_numpy())
    xyz = np.column_stack([x, y, z])
    r = np.linalg.norm(xyz, axis=1)
    to = lambda a, dt=dtype: torch.as_tensor(np.array(a), dtype=dt, device=device)
    zeta = (df["kind"] == "gpsbm").to_numpy()
    gam = np.where(zeta, __import__("pinngeoid.conventions", fromlist=["x"]).normal_gravity_at_height(df["lat"].to_numpy(), df["h_ell"].to_numpy()), 1.0)
    y_ = df["res"].to_numpy() * np.where(zeta, gam, 1.0)          # gpsbm rows: zeta residual [m] -> potential [m^2/s^2]
    return dict(rel=to(xyz - centre), rhat=to(xyz / r[:, None]), r=to(r), y=to(y_), zeta=torch.as_tensor(zeta, device=device),
                gam=to(gam),
                terr=torch.as_tensor((df["kind"] == "terrestrial").to_numpy(), device=device),
                gi=torch.as_tensor(np.clip(df["grp"].to_numpy() + 1, 0, None) if "grp" in df else np.zeros(len(df), int), device=device))


def _data_residuals(model, d, idx, offset=0.0):
    t, g, _ = potential_derivatives(model, d["rel"][idx], laplacian=False)
    dist, anom = gravity_terms_rhat(t, g, d["rhat"][idx], d["r"][idx])
    off = offset[d["gi"][idx]] if torch.is_tensor(offset) and offset.ndim else offset     # fit_bias=2: one per survey
    pred = torch.where(d["terr"][idx], anom + off, dist)
    if "zoff" in d:                                         # GPS/levelling zeta rows: T [m^2/s^2] plus one fitted datum offset
        z = d["zeta"][idx]
        pred = torch.where(z, t.reshape(-1) + d["zoff"], pred)
        # row weight: scale / (sigma_z * gamma), so that after the caller's  / scale  the residual is (T - y) / (sigma_z * gamma)
        w = torch.where(z, d["zw"] / d["gam"][idx], torch.ones_like(pred))
        return (pred - d["y"][idx]) * w
    return pred - d["y"][idx]


def _misfit(model, d, scale, chunk=20000, offset=0.0):
    """RMS of the normalised data residual over the whole set (a number comparable between sets)."""
    n = len(d["y"]); acc = 0.0
    for i in range(0, n, chunk):
        idx = torch.arange(i, min(n, i + chunk), device=d["y"].device)
        acc += float(((_data_residuals(model, d, idx, offset) / scale) ** 2).sum().detach())
    return (acc / n) ** 0.5


def build_features(obs_train, region, mode, dem=None):
    """Smooth local feature fields on a 0.05 deg grid, from TRAINING data and the DEM only.
    mode bit 1 = terrain (DEM smoothed at ~6 and ~35 km), bit 2 = local gravity (Gaussian-weighted mean of the training
    residual gravity at ~17 and ~55 km + data density). Returns (grid [C,H,W] float32, box)."""
    from scipy.ndimage import gaussian_filter
    lat0, lat1 = region["lat"]; lon0, lon1 = region["lon"]
    step = 0.05
    glat = np.arange(lat0, lat1 + 1e-9, step); glon = np.arange(lon0, lon1 + 1e-9, step)
    chans = []
    if mode & 1:
        from scipy.interpolate import RegularGridInterpolator
        z = RegularGridInterpolator((dem["lat"], dem["lon"]), dem["z"], bounds_error=False, fill_value=None)
        Z = z(np.stack(np.meshgrid(glat, glon, indexing="ij"), -1)) / 1000.0
        for sg in (1.0, 6.0):                              # grid cells of 0.05 deg
            chans.append(gaussian_filter(Z, sg, mode="nearest"))
    if mode & 2:
        W = np.zeros((len(glat), len(glon))); S = np.zeros_like(W)
        ii = np.clip(np.round((obs_train["lat"].to_numpy() - lat0) / step).astype(int), 0, len(glat) - 1)
        jj = np.clip(np.round((obs_train["lon"].to_numpy() - lon0) / step).astype(int), 0, len(glon) - 1)
        np.add.at(W, (ii, jj), 1.0); np.add.at(S, (ii, jj), obs_train["res"].to_numpy() * 1e5)   # mGal
        for sg in (3.0, 10.0):
            w = gaussian_filter(W, sg, mode="nearest"); sm = gaussian_filter(S, sg, mode="nearest")
            chans.append(sm / np.maximum(w, 1e-9) * (w > 1e-6)); 
            chans.append(np.log1p(w * 100))
    G = np.stack(chans)
    G = (G - G.mean((1, 2), keepdims=True)) / (G.std((1, 2), keepdims=True) + 1e-9)
    return G.astype(np.float32), (lat0, lat1, lon0 + 0.0, lon0 + step * (len(glon) - 1)), (lat0 + step * (len(glat) - 1))


def train(obs_train, obs_val, region, cfg=None, device="cpu", log=None):
    """region: dict(centre=[3], span=[3], lat=(lo,hi), lon=(lo,hi), h_lo=callable(lat,lon)->m or float, h_hi=float)."""
    c = {**DEFAULTS, **(cfg or {})}
    dtype = getattr(torch, c["dtype"])
    torch.manual_seed(c["seed"]); rng = np.random.default_rng(c["seed"])
    centre = np.asarray(region["centre"], float)
    tr, va = _prep(obs_train, centre, dtype, device), _prep(obs_val, centre, dtype, device)
    has_z = bool((obs_train["kind"] == "gpsbm").any())
    scale = float(obs_train.loc[obs_train["kind"] != "gpsbm", "res"].std())      # fixed data scale alpha_g, from gravity training data only
    zb = None
    if has_z:
        if c.get("lbfgs_iters", 0):
            raise ValueError("lbfgs_iters is not supported together with GPS/levelling (gpsbm) rows")
        zscale = c["sigma_z"] * 9.8
        zb = torch.zeros((), dtype=dtype, device=device, requires_grad=True)   # one datum offset of the zeta rows, in units of sigma_z*gamma
        for d_ in (tr, va):
            d_["zw"] = torch.as_tensor(scale / c["sigma_z"], dtype=dtype, device=device)
            d_["zoff"] = zb * zscale
    fkw = {}
    if c.get("local_feat", 0):
        G, box, lat_hi = build_features(obs_train, region, int(c["local_feat"]), region.get("dem"))
        box = (box[0], lat_hi, box[2], box[3])
        c["feat_shape"], c["feat_box"] = list(G.shape), list(box)
        fkw = dict(feat_shape=G.shape, feat_box=box, abs_centre=centre)
    model = PotentialNet(np.zeros(3), region["span"], hidden=c["hidden"], layers=c["layers"],
                         activation=c["activation"], fourier_sigma=c["fourier_sigma"],
                         fourier_features=c["fourier_features"], output_scale=c["output_scale"],
                         seed=c["seed"], **fkw).to(device=device, dtype=dtype)
    if fkw:
        with torch.no_grad():
            model.feat_grid.copy_(torch.as_tensor(G))
        model.feat_grid.requires_grad_(False)
    # constant offset of the terrestrial anomalies, in units of the data scale (kept at 0 unless fit_bias)
    n_off = int(max(tr["gi"].max(), va["gi"].max())) + 1 if c.get("fit_bias", 0) == 2 else 0
    b = torch.zeros(n_off if n_off else (), dtype=dtype, device=device, requires_grad=bool(c.get("fit_bias", 0)))
    offset = lambda: b * scale
    groups = [dict(params=list(model.parameters()))]
    if c.get("fit_bias", 0):
        groups.append(dict(params=[b], lr=10 * c["lr"]))           # one scalar: Adam moves ~lr per step, so go faster
    if zb is not None:
        groups.append(dict(params=[zb], lr=10 * c["lr"]))
    opt = torch.optim.AdamW(groups, lr=c["lr"], weight_decay=0.0)
    gamma = (c["lr_final"] / c["lr"]) ** (1.0 / max(1, c["steps"]))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    use_phys = c["w_L"] > 0
    lam = {"w_L": float(c["w_L"]), "w_T": float(c["w_T"])}   # effective weights (adaptive weighting updates them)
    h_lo = region["h_lo"]
    res = TrainResult(state={}, cfg=c)
    best_off = None
    best, bad, colloc, tr_sub = float("inf"), 0, None, None
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    n_tr = len(tr["y"])
    res.val_zero = _misfit(model, va, scale)                 # network outputs T=0 here: the REFB+RTM baseline

    def draw_colloc():
        n = c["n_colloc"]
        lat = rng.uniform(*region["lat"], n); lon = rng.uniform(*region["lon"], n)
        lo = h_lo(lat, lon) if callable(h_lo) else np.full(n, float(h_lo))
        h = rng.uniform(lo, region["h_hi"])                  # only above the terrain: mass-free
        x, y, z = coords.geodetic_to_ecef(lat, lon, h)
        return torch.as_tensor(np.column_stack([x, y, z]) - centre, dtype=dtype, device=device)

    for step in range(1, c["steps"] + 1):
        idx = torch.randint(0, n_tr, (min(c["batch"], n_tr),), device=device)
        if zb is not None:
            tr["zoff"] = va["zoff"] = zb * zscale
        r_ = _data_residuals(model, tr, idx, offset()) / scale
        is_t = tr["terr"][idx]
        is_z = tr["zeta"][idx] if zb is not None else torch.zeros_like(is_t)
        is_d = ~is_t & ~is_z
        loss_g = (r_[is_t] ** 2).mean() if is_t.any() else r_.new_zeros(())
        loss_d = (r_[is_d] ** 2).mean() if is_d.any() else r_.new_zeros(())
        loss_z = (r_[is_z] ** 2).mean() if is_z.any() else r_.new_zeros(())
        loss = c["w_g"] * loss_g + c["w_d"] * loss_d + c["w_z"] * loss_z
        loss_L = r_.new_zeros(()); loss_T = r_.new_zeros(())
        if use_phys:
            if colloc is None or step % c["resample_every"] == 1:
                colloc = draw_colloc()
            _, _, lap = potential_derivatives(model, colloc, laplacian=True)
            loss_L = ((lap / c["alpha_L"]) ** 2).mean()
            loss = loss + lam["w_L"] * loss_L
        if c["w_T"] > 0:                                     # gravity only sees gradients of T: this closes the null space
            if colloc is None or step % c["resample_every"] == 1:
                colloc = draw_colloc()
            loss_T = ((model(colloc).reshape(-1) / c["alpha_T"]) ** 2).mean()
            loss = loss + lam["w_T"] * loss_T
        if c.get("adaptive", 0) and (use_phys or c["w_T"] > 0) and step % c.get("adapt_every", 100) == 1:
            # gradient-norm balancing (Wang et al. 2021): physics / prior weights follow max|grad data| / mean|grad term|
            params = [p_ for p_ in model.parameters() if p_.requires_grad]
            def _gn(term):
                gs = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
                return torch.cat([g_.reshape(-1).abs() for g_ in gs if g_ is not None])
            gd = _gn(c["w_g"] * loss_g + c["w_d"] * loss_d)
            for key, term in (("w_L", loss_L if use_phys else None), ("w_T", loss_T if c["w_T"] > 0 else None)):
                if term is not None and term.requires_grad:
                    gt = _gn(term)
                    lam_hat = float(gd.max() / (gt.mean() + 1e-12)) * c.get("adapt_scale", 1.0)
                    lam[key] = 0.9 * lam[key] + 0.1 * lam_hat
        if not torch.isfinite(loss):
            res.failed = True
            if log:
                log(f"step {step}: non-finite loss, run marked failed")
            break
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step(); sched.step()
        if c["weight_decay"] > 0:                            # plain decay to 0 would pull T towards -net0, not 0
            with torch.no_grad():
                for p, p0 in zip(model.net.parameters(), model.net0.parameters()):
                    p.lerp_(p0, sched.get_last_lr()[0] * c["weight_decay"])
        if step % c["val_every"] == 0 or step == c["steps"]:
            v = _misfit(model, va, scale, offset=offset().detach())
            if tr_sub is None:
                _g = torch.Generator().manual_seed(0)
                _i = torch.randperm(n_tr, generator=_g)[:20000].to(device)
                tr_sub = {k: (t[_i] if t.ndim else t) for k, t in tr.items()}
            v_tr = _misfit(model, tr_sub, scale, offset=offset().detach())
            res.history.append(dict(step=step, loss=float(loss.detach()), loss_g=float(loss_g.detach()),
                                    loss_d=float(loss_d.detach()), loss_L=float(loss_L.detach()), val_misfit=v, train_misfit=v_tr, lr=sched.get_last_lr()[0]))
            if log and (step % (c["val_every"] * 10) == 0):
                log(f"step {step}: loss {float(loss.detach()):.4f}  val {v:.4f}")
            if v < best:
                best, bad, res.best_step = v, 0, step
                best_off = offset().detach().clone()
                res.bias = float(best_off.mean()); res.bias_vec = best_off.reshape(-1).tolist() if best_off.ndim else []
                res.state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
            else:
                bad += 1
                if bad >= c["patience"] and step >= c["min_steps"]:
                    res.stopped_early = True
                    break
    if c.get("lbfgs_iters", 0) and res.state and not res.failed:
        # second-order refinement from the best Adam weights; kept only if the validation misfit improves
        model.load_state_dict(res.state)
        fix = torch.randperm(n_tr, generator=torch.Generator().manual_seed(1))[:20000].to(device)
        colloc_f = draw_colloc() if (use_phys or c["w_T"] > 0) else None
        opt2 = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20, history_size=50, line_search_fn="strong_wolfe")
        def closure():
            opt2.zero_grad()
            r2 = _data_residuals(model, tr, fix, best_off if best_off is not None else 0.0) / scale
            t2 = tr["terr"][fix]
            l = c["w_g"] * ((r2[t2] ** 2).mean() if t2.any() else 0.0) + c["w_d"] * ((r2[~t2] ** 2).mean() if (~t2).any() else 0.0)
            if use_phys:
                _, _, lp = potential_derivatives(model, colloc_f, laplacian=True)
                l = l + lam["w_L"] * ((lp / c["alpha_L"]) ** 2).mean()
            if c["w_T"] > 0:
                l = l + lam["w_T"] * ((model(colloc_f).reshape(-1) / c["alpha_T"]) ** 2).mean()
            l.backward()
            return l
        for it in range(max(1, c["lbfgs_iters"] // 20)):
            try:
                opt2.step(closure)
            except Exception:
                break
            v = _misfit(model, va, scale, offset=best_off if best_off is not None else 0.0)
            res.history.append(dict(step=c["steps"] + 20 * (it + 1), val_misfit=v, lbfgs=1))
            if np.isfinite(v) and v < best:
                best, res.best_step = v, c["steps"] + 20 * (it + 1)
                res.state = copy.deepcopy({k: t.detach().cpu() for k, t in model.state_dict().items()})
    res.wall_s = time.time() - t0
    if device != "cpu" and torch.cuda.is_available():
        res.gpu_mem_mb = torch.cuda.max_memory_allocated() / 2 ** 20
    if res.state:
        model.load_state_dict(res.state)
        _o = best_off if best_off is not None else 0.0
        res.train_misfit = _misfit(model, tr, scale, offset=_o)
        res.val_misfit = _misfit(model, va, scale, offset=_o)
        res.gap = res.val_misfit / res.train_misfit
    return res, model


def build_model(result: TrainResult, region, device="cpu"):
    c = result.cfg
    model = PotentialNet(np.zeros(3), region["span"], hidden=c["hidden"], layers=c["layers"],
                         activation=c["activation"], fourier_sigma=c["fourier_sigma"],
                         fourier_features=c["fourier_features"], output_scale=c["output_scale"], seed=c["seed"],
                         **(dict(feat_shape=c["feat_shape"], feat_box=c["feat_box"], abs_centre=region["centre"]) if c.get("feat_shape") else {}))
    model.load_state_dict(result.state)
    return model.to(device=device, dtype=getattr(torch, c["dtype"])).eval()
