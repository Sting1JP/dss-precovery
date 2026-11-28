"""Trailed-image fit for dss-precovery's trail mode (trails.py): the trail model, its fit and the artificial trails that
give its errors. It uses precovery.py's functions for everything else.

  python3 trailfit.py --self-test
  python3 trailfit.py --run <served_plates.csv> <cutout dir> <out.json> <key> [<key> ...]   (kept from development;
                                                     its stored catalogs are reused whatever the cutout's size)

The model is the stars' round Gaussian smeared along a straight segment (Veres et al. 2012). The fit has two position
parameters (and, as a check, the length and the angle); the flux, a flat background and the amplitudes of the Gaia stars
inside the window are linear and are solved exactly at every step, so a star on the trail is fitted with it."""
import datetime as dt, json, math, os, sys

import numpy as np
from scipy.optimize import least_squares
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))  # precovery.py sits beside this file
sys.path.insert(0, HERE)
import precovery as pc  # noqa: E402


def trail_model(xx, yy, x0, y0, L, theta, sigma):
    """unit-flux image of a Gaussian (sigma px) smeared along a segment of length L px at angle theta (radians from +x
    toward +y), centered on x0, y0"""
    c, s = math.cos(theta), math.sin(theta)
    u = (xx - x0) * c + (yy - y0) * s
    v = -(xx - x0) * s + (yy - y0) * c
    if L < 1e-3:
        return np.exp(-(u * u + v * v) / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2)
    a = 1.0 / (sigma * math.sqrt(2.0))
    return np.exp(-v * v / (2 * sigma ** 2)) / (math.sqrt(2 * math.pi) * sigma) * (erf((u + L / 2) * a) - erf((u - L / 2) * a)) / (2 * L)


def trail_moment(xx, yy, x0, y0, L, theta, sigma):
    """the trail weighted by the place along it (-1/2 at the start, +1/2 at the end): the shape that a linear change of
    brightness along the trail adds to the unit-flux trail"""
    c, s = math.cos(theta), math.sin(theta)
    n = max(8, int(L / 0.3))
    out = np.zeros_like(xx)
    for tq in (np.arange(n) + 0.5) / n - 0.5:
        out += tq * np.exp(-((xx - x0 - tq * L * c) ** 2 + (yy - y0 - tq * L * s) ** 2) / (2 * sigma ** 2))
    return out / (n * 2 * math.pi * sigma ** 2)


SLOPE_PRIOR = 0.5     # 1 sigma of the brightness slope along a trail (1 = from half to one and a half times the mean)


def _solve(sub, xx, yy, x0, y0, L, theta, sigma, stars, gradient=False, prior=None, width=1.0):
    """the linear part: flux, background and star amplitudes for a trail at x0, y0 (and, with gradient, a linear change
    of brightness along it, as the last coefficient; prior = pixel noise / (allowed slope x flux) holds that
    coefficient near zero, since on a short trail a slope and a shift look alike). Returns coefficients and residuals."""
    cols = [trail_model(xx, yy, x0, y0, L, theta, sigma * width).ravel(), np.ones(sub.size)]   # width: the trail's own, in star widths
    for sx, sy in stars:
        cols.append(np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sigma ** 2)).ravel())
    if gradient:
        cols.append(trail_moment(xx, yy, x0, y0, L, theta, sigma * width).ravel())
    A = np.column_stack(cols)
    b = sub.ravel()
    if gradient and prior:
        row = np.zeros((1, A.shape[1])); row[0, -1] = prior
        A = np.vstack([A, row]); b = np.append(b, 0.0)
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c, A @ c - b


def trail_fit(r, xp, yp, L, theta, sigma, stars=(), search_px=(0.0, 0.0), free_shape=True, bad=None, max_masked=0.5):
    """fit a trail near the predicted center xp, yp (0-based pixels) with predicted length L (px) and angle theta.
    stars: [(x, y), ...] of catalog stars to fit jointly. search_px: half-ranges (along, across) of a first grid search.
    bad: an image of booleans, True for pixels the fit leaves out (the halos of saturated stars, which a Gaussian of the
    stars' width cannot fit); stars whose center lies on them are left out too. A trail with more than max_masked of
    its light (at the predicted place) on such pixels is not fitted; the share is returned as masked_share.
    Returns a dict (center, flux, formal errors, the fit with length and angle freed) or None."""
    ny, nx = r.shape
    c, s = math.cos(theta), math.sin(theta)
    pad = int(math.ceil(4 * sigma)) + 2
    ext = max(search_px) + L / 2.0
    xa, xb = int(math.floor(xp - abs(c) * ext - abs(s) * search_px[1])) - pad, int(math.ceil(xp + abs(c) * ext + abs(s) * search_px[1])) + pad + 1
    ya, yb = int(math.floor(yp - abs(s) * ext - abs(c) * search_px[1])) - pad, int(math.ceil(yp + abs(s) * ext + abs(c) * search_px[1])) + pad + 1
    if xa < 0 or ya < 0 or xb > nx or yb > ny:
        return None
    sub = r[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb].astype(float)
    st = [(sx, sy) for sx, sy in stars if xa - 2 <= sx <= xb + 2 and ya - 2 <= sy <= yb + 2]
    mshare = 0.0
    if bad is not None:      # the fit uses the other pixels only (as flat arrays: the model works pixel by pixel)
        bsub = bad[ya:yb, xa:xb]
        w0 = trail_model(xx, yy, xp, yp, L, theta, sigma)
        mshare = float((w0 * bsub).sum() / w0.sum()) if w0.sum() > 0 else 1.0
        if mshare > max_masked or (~bsub).sum() < 20:
            return None
        st = [(sx, sy) for sx, sy in st if not (0 <= int(round(sy)) < ny and 0 <= int(round(sx)) < nx and bad[int(round(sy)), int(round(sx))])]
        keep = ~bsub
        sub, xx, yy = sub[keep], xx[keep], yy[keep]
    best = (None, xp, yp)
    if max(search_px) > 0:  # coarse search: the place where a trail of the predicted shape leaves the smallest residual
        for du in np.arange(-search_px[0], search_px[0] + 1e-6, 0.5):
            for dv in np.arange(-search_px[1], search_px[1] + 1e-6, 0.5):
                x0, y0 = xp + du * c - dv * s, yp + du * s + dv * c
                cf, res = _solve(sub, xx, yy, x0, y0, L, theta, sigma, st)
                q = float(res @ res)
                if cf[0] > 0 and (best[0] is None or q < best[0]):
                    best = (q, x0, y0)

    def resid(p):
        return _solve(sub, xx, yy, p[0], p[1], L, theta, sigma, st)[1]
    try:
        f = least_squares(resid, [best[1], best[2]], method="lm", max_nfev=200)
    except Exception:  # noqa
        return None
    cf, res = _solve(sub, xx, yy, f.x[0], f.x[1], L, theta, sigma, st)
    if not f.success or cf[0] <= 0:
        return None
    dof = max(sub.size - 4 - len(st), 1)
    s2 = float(res @ res) / dof
    try:
        cov = np.linalg.inv(f.jac.T @ f.jac) * s2
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    # formal errors along and across the trail
    Rm = np.array([[c, s], [-s, c]])
    ca = Rm @ cov @ Rm.T
    out = dict(x=float(f.x[0]), y=float(f.x[1]), flux=float(cf[0]), bg=float(cf[1]), n_stars=len(st), rms=math.sqrt(s2),
               star_amps=[(float(sx), float(sy), float(a)) for (sx, sy), a in zip(st, cf[2:2 + len(st)])],
               e_along=math.sqrt(max(ca[0, 0], 0)), e_across=math.sqrt(max(ca[1, 1], 0)), window=[xa, xb, ya, yb], masked_share=mshare)
    if L > 2.0 * sigma:
        try:
            pr = math.sqrt(s2) / (SLOPE_PRIOR * cf[0])
            g = least_squares(lambda p: _solve(sub, xx, yy, p[0], p[1], L, theta, sigma, st, gradient=True, prior=pr)[1], [f.x[0], f.x[1]], method="lm", max_nfev=200)
            if g.success:
                cg = _solve(sub, xx, yy, g.x[0], g.x[1], L, theta, sigma, st, gradient=True, prior=pr)[0]
                out.update(uneven_shift=float((g.x[0] - f.x[0]) * c + (g.x[1] - f.x[1]) * s), slope=float(cg[-1] / cg[0]) if cg[0] > 0 else float("nan"))
        except Exception:  # noqa
            pass
    if free_shape and L > 1.0:
        def resid4(p):
            return _solve(sub, xx, yy, p[0], p[1], abs(p[2]), p[3], sigma, st)[1]
        try:
            g = least_squares(resid4, [f.x[0], f.x[1], L, theta], method="lm", max_nfev=400)
            if g.success:
                r4 = g.fun
                c4 = np.linalg.inv(g.jac.T @ g.jac) * float(r4 @ r4) / max(sub.size - 6 - len(st), 1)
                out.update(free_x=float(g.x[0]), free_y=float(g.x[1]), free_L=float(abs(g.x[2])), free_theta=float(g.x[3]),
                           free_L_err=math.sqrt(max(c4[2, 2], 0)), free_theta_err=math.sqrt(max(c4[3, 3], 0)))
        except Exception:  # noqa
            pass
        try:   # the trail's width across the motion, in units of the stars' width (1 for a real image of a moving point)
            g = least_squares(lambda p: _solve(sub, xx, yy, p[0], p[1], L, theta, sigma, st, width=math.exp(p[2]))[1], [f.x[0], f.x[1], 0.0],
                              method="lm", max_nfev=300)
            if g.success and abs(g.x[2]) < 2.0:
                out.update(width=float(math.exp(g.x[2])))
        except Exception:  # noqa
            pass
    return out


def injection_scatter(r, det, flux, L, theta, sigma, rng, avoid=None, n=60):
    """scatter of the fit for artificial trails of the same flux, length and angle put at empty places of this plate:
    68.3% points of |offset| along and across (px) and of the flux error, and how many were recovered"""
    ny, nx = r.shape
    c, s = math.cos(theta), math.sin(theta)
    m = int(L / 2 + 4 * sigma) + 6
    al, ac, fl = [], [], []
    tries = 0
    while len(al) < n and tries < n * 30:
        tries += 1
        x = rng.uniform(m, nx - m); y = rng.uniform(m, ny - m)
        if avoid is not None and math.hypot(x - avoid[0], y - avoid[1]) < L + 12 * sigma:
            continue
        # empty: no detection within 3 sigma + 2 px of the segment
        t = np.clip(((det[:, 0] - 1 - x) * c + (det[:, 1] - 1 - y) * s), -L / 2, L / 2)
        d = np.hypot(det[:, 0] - 1 - (x + t * c), det[:, 1] - 1 - (y + t * s))
        if d.size and d.min() < 3 * sigma + 2:
            continue
        xa, xb, ya, yb = int(x) - m, int(x) + m + 1, int(y) - m, int(y) + m + 1
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(float)
        img = r.copy()
        img[ya:yb, xa:xb] += flux * trail_model(xx, yy, x, y, L, theta, sigma)
        f = trail_fit(img, x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), L, theta, sigma, search_px=(1.5, 1.5), free_shape=False)
        if f is None:
            continue
        dx, dy = f["x"] - x, f["y"] - y
        al.append(dx * c + dy * s); ac.append(-dx * s + dy * c); fl.append(f["flux"] - flux)
    if len(al) < max(12, n // 3):
        return None
    q = lambda v: float(np.percentile(np.abs(np.array(v) - np.median(v)), 68.27))  # noqa: E731
    return dict(along=q(al), across=q(ac), flux=q(fl), n=len(al), bias_along=float(np.median(al)), bias_across=float(np.median(ac)))


def injection_near(r, center, flux, L, theta, sigma, rng, stars=(), radius_px=90.0, n=100, n_free=30, companions=(), bad=None):
    """the fit's scatter for artificial trails of the same flux, length and angle put at random places around the object
    (not only empty ones), fitted jointly with the same stars: 68.3% points of |offset| along and across (px), of the
    flux, of the shift that freeing a brightness slope gives ('uneven', px), and, for the first n_free, of the freed
    length (px), angle (rad) and width (in star widths); and how many were lost. companions: [(dx, dy, amplitude)],
    point sources at those offsets from the trail's center, put in with each artificial trail and fitted with it at
    their true places (as fixed sources seen on other dates are fitted with the real trail). bad: pixels the fits leave
    out, as in trail_fit (the artificial trails meet them wherever they fall)"""
    ny, nx = r.shape
    c, s = math.cos(theta), math.sin(theta)
    m = int(L / 2 + 4 * sigma) + 6 + int(max([math.hypot(dx, dy) for dx, dy, _ in companions], default=0.0))
    al, ac, fl, dl, da, un, wd = [], [], [], [], [], [], []
    tries = lost = 0
    while len(al) + lost < n and tries < n * 40:
        tries += 1
        rho = math.sqrt(rng.uniform((L + 8 * sigma) ** 2, max(radius_px, L + 8 * sigma + 20) ** 2)); phi = rng.uniform(0, 2 * math.pi)
        x = center[0] + rho * math.cos(phi); y = center[1] + rho * math.sin(phi)
        if not (m + 4 <= x < nx - m - 4 and m + 4 <= y < ny - m - 4):
            continue
        xa, xb, ya, yb = int(x) - m, int(x) + m + 1, int(y) - m, int(y) + m + 1
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(float)
        img = r.copy()
        img[ya:yb, xa:xb] += flux * trail_model(xx, yy, x, y, L, theta, sigma)
        comp = []
        for dx, dy, a in companions:
            img[ya:yb, xa:xb] += a * np.exp(-((xx - x - dx) ** 2 + (yy - y - dy) ** 2) / (2 * sigma ** 2))
            comp.append((x + dx, y + dy))
        free = len(dl) < n_free
        f = trail_fit(img, x + rng.uniform(-1, 1), y + rng.uniform(-1, 1), L, theta, sigma, stars=list(stars) + comp, search_px=(1.5, 1.5), free_shape=free, bad=bad)
        if f is None:
            lost += 1; continue
        dx, dy = f["x"] - x, f["y"] - y
        al.append(dx * c + dy * s); ac.append(-dx * s + dy * c); fl.append(f["flux"] - flux)
        if "uneven_shift" in f:
            un.append(f["uneven_shift"])
        if free and "free_L" in f:
            dl.append(f["free_L"] - L); da.append((f["free_theta"] - theta + math.pi / 2) % math.pi - math.pi / 2)
        if free and "width" in f:
            wd.append(f["width"] - 1.0)
    if len(al) < max(15, n // 3):
        return None
    q = lambda v: float(np.percentile(np.abs(np.array(v)), 68.27))  # noqa: E731  (about zero: a bias counts as error)
    return dict(along=q(al), across=q(ac), flux=q(np.array(fl) - np.median(fl)), n=len(al), lost=lost,
                L=q(dl) if len(dl) >= 10 else None, angle=q(da) if len(da) >= 10 else None, n_free=len(dl),
                uneven=q(un) if len(un) >= 10 else None, width=q(wd) if len(wd) >= 10 else None)


def injection_around(r, star, center, flux, L, theta, sigma, rng, stars=(), n=24, bad=None, real_share=None):
    """the fit's scatter for artificial trails in this trail's own place relative to a star beside it (a saturated
    one, or a bright one fitted with it): the trail's offset from the star and its direction turned together by n angles
    around the star, so that each meets the star as the real trail does. The real trail, as fitted (center, flux), is
    taken out of the image first, so placements near it count too. Each is fitted as the real one is (the same stars,
    the same pixels left out); the masked-light gate, which the real trail passed, is not applied again, but a placement
    with more than real_share + 0.2 of its light on masked pixels (another star's halo) is skipped. Returns the 68.3%
    points of |offset| along and across each one's own motion (px), a lost fit counting as beyond them, and how many
    were fitted and lost; None when fewer than 8 were fitted or the 68.3% point falls on a lost one."""
    ny, nx = r.shape
    sx, sy = star
    dx0, dy0 = center[0] - sx, center[1] - sy
    m = int(L / 2 + 4 * sigma) + 6
    base = r.copy()          # the real trail taken out
    xa0, xb0, ya0, yb0 = max(0, int(center[0]) - m), min(nx, int(center[0]) + m + 1), max(0, int(center[1]) - m), min(ny, int(center[1]) + m + 1)
    yy0, xx0 = np.mgrid[ya0:yb0, xa0:xb0].astype(float)
    base[ya0:yb0, xa0:xb0] -= flux * trail_model(xx0, yy0, center[0], center[1], L, theta, sigma)
    al, ac = [], []
    lost = 0
    for k in range(n):
        phi = 2 * math.pi * (k + 0.5) / n
        cp, sp = math.cos(phi), math.sin(phi)
        x, y, th = sx + cp * dx0 - sp * dy0, sy + sp * dx0 + cp * dy0, theta + phi
        c, s = math.cos(th), math.sin(th)
        if not (m + 4 <= x < nx - m - 4 and m + 4 <= y < ny - m - 4):
            continue
        xa, xb, ya, yb = int(x) - m, int(x) + m + 1, int(y) - m, int(y) + m + 1
        yy, xx = np.mgrid[ya:yb, xa:xb].astype(float)
        w = trail_model(xx, yy, x, y, L, th, sigma)
        if bad is not None and real_share is not None and w.sum() > 0 and float((w * bad[ya:yb, xa:xb]).sum() / w.sum()) > real_share + 0.2:
            continue
        img = base.copy()
        img[ya:yb, xa:xb] += flux * w
        f = trail_fit(img, x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5), L, th, sigma, stars=stars, search_px=(1.5, 1.5), free_shape=False, bad=bad, max_masked=1.0)
        if f is None:
            lost += 1; continue
        ddx, ddy = f["x"] - x, f["y"] - y
        al.append(ddx * c + ddy * s); ac.append(-ddx * s + ddy * c)
    if len(al) < 8:
        return None
    q = lambda v: float(np.percentile(np.abs(np.array(list(v) + [np.inf] * lost)), 68.27))  # noqa: E731
    a_, c_ = q(al), q(ac)
    if not (math.isfinite(a_) and math.isfinite(c_)):
        return None
    return dict(along=a_, across=c_, n=len(al), lost=lost)


def measure_plate(key, survey, row, fits_path, cache_dir):
    """one plate of one object: predicted trail from Horizons, plate solution, trail fit, errors from injected trails"""
    from astropy.io import fits
    rng = np.random.default_rng(2026)
    hdu = fits.open(fits_path)[0]
    h = hdu.header; img = hdu.data.astype(float)
    info = pc.plate_info(h)
    t0, exp = info["start"], info["exp_min"]
    cmd = "%s;" % key
    cf = os.path.join(cache_dir, "%s_%s_eph.json" % (key, survey))
    if os.path.exists(cf):
        eph = json.load(open(cf))
    else:
        eph = [pc.horizons_at(cmd, info["site"], pc.jd_from_datetime(t0 + dt.timedelta(minutes=f * exp))) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        json.dump(eph, open(cf, "w"))
    mid = eph[2]
    gf = os.path.join(cache_dir, "%s_%s_gaia.npy" % (key, survey))
    if os.path.exists(gf):
        gcat = np.load(gf)
    else:
        size_deg = max(h["NAXIS1"], h["NAXIS2"]) * h["XPIXELSZ"] * h.get("PLTSCALE", 67.2) / 1000.0 / 3600.0
        gcat = pc.gaia_cone(mid["ra"], mid["dec"], size_deg * 0.75); np.save(gf, gcat)
    gep = pc.gaia_at_epoch(gcat, pc.decyear(info["mid"]))
    det, noise, sig = pc.detect(img, 4.0)
    fit = pc.fit_astrometry(det, h, gep, mid["ra"], mid["dec"])
    if fit is None:
        return dict(survey=survey, status="astrometry failed")
    scale = math.sqrt(abs(fit["cx"][1] * fit["cy"][2] - fit["cx"][2] * fit["cy"][1]))
    px = [pc.invert_astrometry(fit, h, e["ra"], e["dec"]) for e in eph]   # 1-based
    (xs, ys), (xm, ym), (xe, ye) = px[0], px[2], px[4]
    L = math.hypot(xe - xs, ye - ys); theta = math.atan2(ye - ys, xe - xs)
    curve = math.hypot(xm - (xs + xe) / 2, ym - (ys + ye) / 2) * scale       # how far the middle is from the chord's middle
    r = pc.residual_image(img)
    # Gaia stars near the predicted trail, as pixel positions (0-based)
    gxi, geta = pc.tangent(gep[:, 0], gep[:, 1], mid["ra"], mid["dec"])
    near = np.where(np.hypot(gxi, geta) < (L * scale / 2 + 60.0))[0]
    stars = []
    for k in near:
        if gep[k, 2] > 20.7:
            continue
        gx, gy = pc.invert_astrometry(fit, h, gep[k, 0], gep[k, 1])
        stars.append((gx - 1.0, gy - 1.0))
    srch = (12.0 / scale, 10.0 / scale)
    f = trail_fit(r, xm - 1.0, ym - 1.0, L, theta, sig, stars=stars, search_px=srch)
    rate = math.hypot(mid["dra"], mid["ddec"])
    res = dict(survey=survey, plate=info["plate"], label=info["label"], start=t0.isoformat()[:19], mid=info["mid"].isoformat()[:19], exp_min=exp,
               clock_sigma_min=info.get("clock_sigma_min"), time_note=info["time_note"], V=mid["V"], rate=round(rate, 2),
               scale=round(scale, 4), fwhm_arcsec=round(2.3548 * sig * scale, 2), n_ref=fit["n"], rms_arcsec=round(fit["rms"], 3),
               L_pred_arcsec=round(L * scale, 2), curve_arcsec=round(curve, 3), jpl_3sigma=[mid["smaa"], mid["smia"]])
    if f is None:
        res["status"] = "no fit"; return res
    ra_f, dec_f = pc.apply_astrometry(fit, np.array([f["x"] + 1.0]), np.array([f["y"] + 1.0]))
    oxi, oeta = pc.tangent(ra_f, dec_f, mid["ra"], mid["dec"])
    ux, uy = mid["dra"] / rate, mid["ddec"] / rate
    along = float(oxi[0] * ux + oeta[0] * uy); across = float(-oxi[0] * uy + oeta[0] * ux)
    inj = injection_scatter(r, det, f["flux"], L, theta, sig, rng, avoid=(f["x"], f["y"]))
    tr_err = fit["rms"] * math.sqrt(fit["npar"] / max(fit["n"], 1))
    res.update(status="ok", ra=round(float(ra_f[0]), 6), dec=round(float(dec_f[0]), 6), along_arcsec=round(along, 2), across_arcsec=round(across, 2),
               flux=round(f["flux"], 1), n_stars_joint=f["n_stars"], formal_along=round(f["e_along"] * scale, 2), formal_across=round(f["e_across"] * scale, 2),
               transform_err=round(tr_err, 3))
    if inj:
        res.update(sig_along=round(math.hypot(inj["along"] * scale, tr_err), 2), sig_across=round(math.hypot(inj["across"] * scale, tr_err), 2),
                   snr=round(f["flux"] / inj["flux"], 1) if inj["flux"] > 0 else None, n_injected=inj["n"],
                   inj_bias=[round(inj["bias_along"] * scale, 2), round(inj["bias_across"] * scale, 2)])
    if "free_L" in f:
        dth = math.degrees((f["free_theta"] - theta + math.pi / 2) % math.pi - math.pi / 2)
        res.update(L_free_arcsec=round(f["free_L"] * scale, 1), L_free_err=round(f["free_L_err"] * scale, 1), angle_diff_deg=round(dth, 1),
                   angle_err_deg=round(math.degrees(f["free_theta_err"]), 1))
    res["clock_offset_s"] = round(along / rate * 3600.0, 0)     # the along-trail residual read as a time: positive = the trail is ahead
    return res


def self_test():
    """synthetic plate with correlated noise, stars and one trail that crosses a star"""
    from scipy import ndimage
    rng = np.random.default_rng(7)
    ok = True

    def check(name, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("  %s %s: %s" % ("ok  " if cond else "FAIL", name, text))
    n = 260; sigma = 1.6
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    # 1. the model integrates to one and reduces to a star
    m = trail_model(xx, yy, 130.3, 128.6, 30.0, 0.4, sigma)
    check("unit flux", abs(m.sum() - 1) < 1e-3, "sum %.5f" % m.sum())
    m0 = trail_model(xx, yy, 130.0, 128.0, 0.0, 0.4, sigma)
    check("zero length is a star", abs(m0.sum() - 1) < 1e-3 and abs(m0.max() - 1 / (2 * math.pi * sigma ** 2)) / m0.max() < 0.05, "peak %.4f" % m0.max())
    # 2. recovery on correlated noise, with a star on the trail, over many noise draws
    L, th, F = 24.0, 0.55, 2600.0
    al, ac, al1, pulls = [], [], [], []
    for k in range(40):
        noise = ndimage.gaussian_filter(rng.normal(0, 1, (n, n)), 0.9) * 22.0
        x0, y0 = 130 + rng.uniform(-0.5, 0.5), 128 + rng.uniform(-0.5, 0.5)
        sx, sy = x0 + 7.0 * math.cos(th) - 1.2 * math.sin(th), y0 + 7.0 * math.sin(th) + 1.2 * math.cos(th)   # a star 1.2 px off the trail
        img = noise + F * trail_model(xx, yy, x0, y0, L, th, sigma) + 260.0 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2 * sigma ** 2))
        f = trail_fit(img, x0 + rng.uniform(-2, 2), y0 + rng.uniform(-2, 2), L, th, sigma, stars=[(sx, sy)], search_px=(4.0, 4.0), free_shape=(k < 10))
        f1 = trail_fit(img, x0, y0, L, th, sigma, stars=[], search_px=(4.0, 4.0), free_shape=False)
        c, s = math.cos(th), math.sin(th)
        al.append((f["x"] - x0) * c + (f["y"] - y0) * s); ac.append(-(f["x"] - x0) * s + (f["y"] - y0) * c)
        al1.append((f1["x"] - x0) * c + (f1["y"] - y0) * s)
        if "free_L" in f:
            pulls.append((f["free_L"] - L))
    al, ac, al1 = np.array(al), np.array(ac), np.array(al1)
    check("position with the star fitted jointly", abs(np.median(al)) < 0.25 and abs(np.median(ac)) < 0.15,
          "median offset along %+.2f px, across %+.2f px; scatter %.2f, %.2f px" % (np.median(al), np.median(ac), np.std(al), np.std(ac)))
    check("the joint fit is needed", abs(np.median(al1)) > abs(np.median(al)) + 0.3, "without the star in the fit the trail is pulled %+.2f px along" % np.median(al1))
    check("free length", abs(np.median(pulls)) < 1.5, "median length error %+.2f px of %.0f" % (np.median(pulls), L))
    # 3. injected-trail scatter agrees with the scatter over noise draws
    noise = ndimage.gaussian_filter(rng.normal(0, 1, (n, n)), 0.9) * 22.0
    inj = injection_scatter(noise, np.zeros((0, 10)), F, L, th, sigma, rng, n=60)
    check("injected-trail errors", inj is not None and 0.5 < inj["along"] / max(np.std(al), 1e-6) < 2.0 and 0.5 < inj["across"] / max(np.std(ac), 1e-6) < 2.0,
          "injected %.2f, %.2f px against %.2f, %.2f px over noise draws" % (inj["along"], inj["across"], np.std(al), np.std(ac)))
    print("TRAIL SELF-TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        sys.exit(0 if self_test() else 1)
    if len(sys.argv) > 5 and sys.argv[1] == "--run":
        import csv
        served, cut, outp = sys.argv[2:5]
        rows = {r["key"]: r for r in csv.DictReader(open(served))}
        res = json.load(open(outp)) if os.path.exists(outp) else {}
        for key in sys.argv[5:]:
            res[key] = dict(name=rows[key]["name"], plates=[])
            for sv in ("poss1_red", "poss1_blue"):
                try:
                    p = measure_plate(key, sv, rows[key], os.path.join(cut, "%s_%s.fits" % (key, sv)), cut)
                except Exception as e:  # noqa
                    p = dict(survey=sv, status="error: %s" % str(e)[:200])
                res[key]["plates"].append(p)
                print(key, json.dumps(p), flush=True)
            json.dump(res, open(outp, "w"), indent=1)
