"""Trail mode for dss-precovery (from version 1.3.0): a fast-moving object (a near-Earth asteroid) on the red and blue
POSS-I plates of one night. For each plate: the predicted trail from JPL Horizons across the exposure; a search with
the catalog stars taken out; a trailed fit of the peaks nearest the prediction, the one that agrees best with it kept;
errors from artificial trails put around the object; tests of the image's shape, width and brightness; then plates of
other dates (is a fixed source at the trail's place, or on it?), the known objects near the trail, and the same-night
test between the two plates. It sits in tools/ with the modules it uses: precovery.py (plates, times, plate
solutions), trailfit.py (the trail model and the artificial trails) and 1.2.0's magnitudes.py and mpc_report.py.

  python3 trails.py --run <designation> <horizons command> <ra> <dec> <out dir>     measure one object
  python3 trails.py --score <out dir> [--blue-only | --red-if-found]                apply the known-answer criteria
                                       (exit 0: pass, and the pair reportable; 3: pass, not reportable or a single plate; 1: fail)
  python3 trails.py --self-test

The hour-angle check in precovery.plate_info covers the date and the gross time of a plate, not its clock offset."""
import datetime as dt, json, math, os, sys, tempfile, zlib

import numpy as np
from scipy import ndimage, signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import precovery as pc  # noqa: E402
import trailfit as tf   # noqa: E402
import magnitudes       # noqa: E402  (dss-precovery 1.2.0: the calibration the MPC accepted for 2003 OP32)
import mpc_report       # noqa: E402  (dss-precovery 1.2.0's writer: its night rule)

CUT_ARCMIN = 14.0
SEARCH_MIN_ARCSEC = 60.0       # the search circle is never smaller than this
SEARCH_FACTOR = 10.0           # times JPL's 3-sigma semi-major axis (a linear estimate over 50-70 years)
PEAK_MIN = 4.0                 # filter value (in the map's own robust spread) for a peak; not a significance
MAX_CANDIDATES = 12            # peaks fitted per plate, those nearest the prediction first
MAX_TRIES = 40                 # peaks tried for them (failed fits and second peaks of one trail do not count)
MIN_COVERAGE = 0.6             # a place counts only where this share of the trail shape lies on usable pixels
SAT_SHARE = 0.5                # a catalog star is saturated when its measured peak is at least this share of the plate's ceiling
SAT_LINE = 0.7                 # (its ten highest star peaks) and under this share of what its magnitude gives on the plate's own line,
SAT_OVER = 2.0                 # or when the line gives this many times the ceiling, whatever was measured (a core too wide to measure),
SAT_TOP = 0.8                  # or when its measured peak is at least this share of the ceiling (a flat top, wherever the line puts it)
BRIGHT_SHARE = 0.3             # a catalog star fitted with the trail with a peak of at least this share of the ceiling can still pull it:
                               # the trail's error near one comes from artificial trails turned around it
OTHER_MIN_COVER = 0.5          # a plate of another date tests the trail's place when this share of the trail's shape there, and of the
                               # strip searched for point sources, lies outside star masks; it then counts only if it is deeper by
                               # 1/sqrt(share of the trail's shape): a fixed source standing in for the trail, seen on that share of
                               # its pixels, shows that much fainter (for a point source, seen on the strip's own share, this errs strict)
OTHER_FULL_COVER = 0.8         # a plate is reportable only if some counting red or blue plate of another date tests this share of
                               # the trail's shape and of the strip (a source under the masks could not be seen)
N_INJECT = 100                 # artificial trails per plate
NULL_SNR_MAX = 8.0             # audit 5, M3: a POSS-I trail whose peak is under this S/N gets the null control
NULL_PLACES = 20               # ... the search repeated at this many places with no asteroid
NULL_MIN_PLACES = 10           # ... and fewer than this many places on the cutout leaves the trail unconfirmed
NULL_RING_ARCSEC = (120.0, 300.0)   # ... at these distances from the prediction (beyond the trail's own search circle)
OTHER_SURVEYS = ["poss2ukstu_red", "poss2ukstu_blue", "poss2ukstu_ir", "quickv", "phase2_gsc1"]
SOUTH_FLAG = "southern row: date from the Palomar log"
CHI2_3SIGMA_2D = 11.83         # 3 sigma for two coordinates
KNOWN_MAX_V = 21.0             # another known object fainter than this cannot show on a POSS-I plate
KNOWN_MAX_ERR = 100.0          # arcsec (SkyBoT's position error): beyond this only its nominal place is used
KNOWN_NEAR = 15.0              # arcsec between the two paths
SKYBOT_WIDE_ARCSEC = 3600.0    # SkyBoT is asked a second time with a cone this wide: in small cones it leaves out some
                               # near-Earth objects that it lists in wider ones (batch 1, 18 Nov 2026)
SKYBOT_WIDE_ERR = 12.0         # arcsec: the least position error of an object listed only in the wide answer. SkyBoT put the
                               # two such targets 10" and 12" from JPL's place, with stated errors of 1.6" and 10.6"
SKYBOT_SAME_ARCSEC = 30.0      # two entries are one object only with a shared name and within this of each other (one kept
                               # twice is harmless; two merged into one is not)
SLOPE_MAX = 1.0                # the largest brightness slope along a trail allowed for (one end three times the other)
STRIP_END = 1.2                # the strip tested on other dates: the trail, this many star widths (FWHM) past each end,
                               # and to each side as far as the fit's own reach (sources farther out are fitted as sources of their own)
BLEND_RATIO = 0.25             # a fixed source this high, as a share of the trail's ridge on the POSS-I plate, counts
BLEND_FLAG = "blended with a fixed source"
SRC_SNR_ONE = 6.0              # a source on other dates is taken as real at this S/N on one plate,
SRC_SNR_TWO = 4.0              # or at this S/N on two plates at the same place
MERGE_ARCSEC = 2.0             # the same source on two plates
BLEND_REACH = 1.0              # a plate is reportable only if some plate of another date shows sources on the trail this faint (share of the ridge)
SRC_POS_ERR = 0.5              # arcsec: a fixed source's place carried from another date (centroid, plate solution, motion)
DEPTH_POINT = 0.5              # a plate of another date is a test only if it would show (at 4 sigma) a point source with this
                               # share of the candidate's whole light, as a fixed source taken for the object would have
MIN_SNR = 4.0                  # a measurement below this is not a detection
MAX_SIG_ALONG = 3.0            # arcsec: a position with a larger fit error (clock apart) is not a measurement
MAX_SIG_ACROSS = 1.0
WIDTH_FLOOR = 0.15             # the smallest 1-sigma taken for the width (in star widths)
MAG_TOL = 1.5                  # mag between the measured and the expected brightness
V5 = {"red": 19.5, "blue": 20.0}   # effective V of S/N 5 (ten development plates, scatter 0.3-0.4 mag)
CURVE_LIMIT = 0.5              # arcsec between the chord's middle and the mid-exposure place: beyond it, not reportable
POS_KEYS = ("ra", "dec", "ra_chord_middle", "dec_chord_middle", "rms_ra", "rms_dec", "rms_corr", "rms_ra_with_clock", "rms_dec_with_clock",
            "rms_corr_with_clock", "sig_along", "sig_across", "tot_along", "tot_across", "along", "across", "clock_offset_s", "snr", "cov", "_ends")


def robust_sd(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def trail_loss(L, fwhm):
    """magnitudes lost to trailing (the usual survey formula), L and fwhm in the same unit"""
    x = L / fwhm
    return 1.25 * math.log10(1 + 0.761 * x * x / (1 + 1.162 * x))


def star_scale(r, stars, sig, noise):
    """the measured amplitude of each catalog star [(x, y, G)] and the plate's own line log10(amplitude) = c0 G + c1
    for unsaturated stars, with its scatter in dex. The line is None when too few stars carry it."""
    ny, nx = r.shape
    meas = np.array([pc.forced_amp(r, x, y, sig) if (6 <= x < nx - 6 and 6 <= y < ny - 6) else np.nan for x, y, g in stars])
    g = np.array([s[2] for s in stars], float) if stars else np.zeros(0)
    ok = np.isfinite(meas) & (meas > 5 * noise) & (g > 15) & (g < 20.5)
    if ok.sum() < 8:
        return meas, None, None
    c = np.polyfit(g[ok], np.log10(meas[ok]), 1); keep = np.ones(ok.sum(), bool)
    for _ in range(2):
        res = np.log10(meas[ok]) - np.polyval(c, g[ok]); keep = np.abs(res) < 2.5 * max(robust_sd(res), 0.05)
        if keep.sum() >= 8:
            c = np.polyfit(g[ok][keep], np.log10(meas[ok][keep]), 1)
    res = np.log10(meas[ok]) - np.polyval(c, g[ok])
    if c[0] >= -0.02:      # brighter stars must be higher
        return meas, None, None
    return meas, c, max(robust_sd(res), 0.05)


MASK_LEVELS = (15.0, 60.0, 250.0)     # star amplitude in pixel noise on the POSS-I plate for a mask of 3, 5 and 8 star widths


def remove_stars(r, stars, sig, noise, cap=True, mask_g=None):
    """the catalog stars taken out of the image. With cap (the plate that may carry the trail) a star is subtracted with
    its measured amplitude but never more than the plate's line allows for its magnitude (2 sigma of the line's own
    scatter, at least 1.5 times), so that the light of a trail lying over a faint star is not taken for the star.
    Pixels around bright stars are masked: by the star's amplitude in pixel noise (MASK_LEVELS), or, with mask_g (the
    three G magnitudes at which the POSS-I plate masks), by magnitude, so that a deeper plate of another date masks the
    same stars as the POSS-I plate and no more. Returns the image, the mask (True = not usable) and the line
    (c, scatter, the G magnitudes of MASK_LEVELS on this plate)."""
    ny, nx = r.shape
    meas, c, sd = star_scale(r, stars, sig, noise)
    g = np.array([s[2] for s in stars], float) if stars else np.zeros(0)
    pred = 10 ** np.polyval(c, g) if c is not None else np.full(len(stars), np.nan)
    capf = max(1.5, 10 ** (2.0 * sd)) if c is not None else 1.5
    out = r.copy(); mask = np.zeros(r.shape, bool)
    for (x, y, gm), am, ap in zip(stars, meas, pred):
        if not np.isfinite(am) or am <= 0:
            continue
        use = min(am, capf * ap) if (cap and np.isfinite(ap)) else am
        ref = ap if (cap and np.isfinite(ap)) else am
        if mask_g is not None:
            rad = sig * ((3.0 if gm < mask_g[0] else 0.0) + (2.0 if gm < mask_g[1] else 0.0) + (3.0 if gm < mask_g[2] else 0.0))
        else:
            rad = sig * ((3.0 if ref > MASK_LEVELS[0] * noise else 0.0) + (2.0 if ref > MASK_LEVELS[1] * noise else 0.0) + (3.0 if ref > MASK_LEVELS[2] * noise else 0.0))
        m = int(math.ceil(max(4 * sig, rad))) + 1
        xa, xb, ya, yb = max(0, int(x) - m), min(nx, int(x) + m + 1), max(0, int(y) - m), min(ny, int(y) + m + 1)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        out[ya:yb, xa:xb] -= use * np.exp(-d2 / (2 * sig ** 2))
        if rad > 0:
            mask[ya:yb, xa:xb] |= d2 <= rad * rad
    gl = tuple(float((math.log10(k * noise) - c[1]) / c[0]) for k in MASK_LEVELS) if c is not None else None
    return out, mask, (c, sd, gl)


def saturated_stars(r, stars, sig, noise):
    """the catalog stars whose cores are saturated on this plate, and the pixels their light still lies on. A star is
    saturated when the plate's own line gives it SAT_OVER times the plate's ceiling (the median of its ten highest star
    peaks) or more, whatever was measured (a flat core wider than the box of forced_amp reads low or below zero; a star
    at the cutout's edge has no measurement), when its measured peak is at least SAT_TOP of the ceiling (a flat top),
    or when it is at least SAT_SHARE of the ceiling and under SAT_LINE of the line's value. Its pixels reach out to where the median of a 1 px ring around it falls under the
    detection noise (that of the smoothed image, below the raw pixel noise, so the radius errs large; at least 3 star
    sigmas, at most 40 px). A Gaussian of the stars' width cannot fit such a star, so the trail fit leaves these
    pixels out and the star with them. Returns (mask, [(x, y, G, radius in px)], {(x, y): measured peak / ceiling})."""
    ny, nx = r.shape
    mask = np.zeros(r.shape, bool); out = []; rel = {}
    if not stars:
        return mask, out, rel
    meas, c, _ = star_scale(r, stars, sig, noise)
    fin = meas[np.isfinite(meas)]
    if c is None or fin.size < 10:
        return mask, out, rel
    ceiling = float(np.median(np.sort(fin)[-10:]))
    rel = {(x, y): float(am / ceiling) for (x, y, _), am in zip(stars, meas) if np.isfinite(am)}
    pred = 10 ** np.polyval(c, np.array([s_[2] for s_ in stars], float))
    R = 40
    for (x, y, gm), am, ap in zip(stars, meas, pred):
        if not ((np.isfinite(ap) and ap >= SAT_OVER * ceiling) or (np.isfinite(am) and am >= SAT_TOP * ceiling)
                or (np.isfinite(am) and am >= SAT_SHARE * ceiling and am < SAT_LINE * ap)):
            continue
        xa, xb, ya, yb = max(0, int(x) - R), min(nx, int(x) + R + 2), max(0, int(y) - R), min(ny, int(y) + R + 2)
        yy, xx = np.mgrid[ya:yb, xa:xb]
        d = np.hypot(xx - x, yy - y); sub = r[ya:yb, xa:xb]
        rad = float(R)
        for k in range(R):
            ring = sub[(d >= k) & (d < k + 1)]
            if ring.size and float(np.median(ring)) < noise:
                rad = float(k); break
        rad = max(rad, 3.0 * sig)
        mask[ya:yb, xa:xb] |= d <= rad
        out.append((float(x), float(y), float(gm), rad))
    return mask, out, rel


def trail_kernel(L, theta, sig):
    half = int(math.ceil(L / 2.0 + 4 * sig))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    return tf.trail_model(xx, yy, 0.0, 0.0, L, theta, sig)


def filter_maps(r, valid, L, theta, sig):
    """matched filter for a trail of the given shape (a star for L near 0), with unusable pixels left out: at every pixel
    the least-squares flux of the shape over a flat background, using only the usable pixels under its footprint.
    Returns the map in units of its own robust spread, the share of the shape that lay on usable pixels, and the flux."""
    k = trail_kernel(L, theta, sig)
    foot = (k > 3e-4 * k.max()).astype(float)
    w = valid.astype(float); rw = np.where(valid, r, 0.0)
    cc = lambda a, b: signal.fftconvolve(a, b[::-1, ::-1], mode="same")  # noqa: E731
    N = cc(w, foot); Sk = cc(w, k * foot); Skk = cc(w, k * k * foot); Sr = cc(rw, foot); Skr = cc(rw, k * foot)
    den = N * Skk - Sk ** 2
    good = (den > 1e-9 * np.nanmax(den)) & (N > 0.3 * foot.sum())
    num = N * Skr - Sk * Sr
    z = np.where(good, num / np.sqrt(np.where(good, den * N, 1.0)), 0.0)   # same variance wherever enough pixels are usable
    flux = np.where(good, num / np.where(good, den, 1.0), 0.0)
    cover = Sk / float((k * foot).sum())
    edge = k.shape[0] // 2 + 2
    inner = np.zeros(r.shape, bool); inner[edge:-edge, edge:-edge] = True
    ref = z[good & inner & (cover > 0.9)]
    S = (z - np.median(ref)) / robust_sd(ref)
    S[~(good & inner)] = 0.0
    return S, cover, flux


def analyse(r, det, sig, noise, stars, pred, radius_px, rank_sig=None):
    """one plate, in pixels (0-based). stars: catalog stars [(x, y, G)]; pred: (xs, ys, xe, ye), the predicted start and
    end of the trail; rank_sig: (along, across) in px, the prediction's own uncertainty, for ordering the peaks.
    Returns the candidates (the peaks nearest the prediction, each fitted) and what the search saw."""
    xs, ys, xe, ye = pred
    L = math.hypot(xe - xs, ye - ys); theta = math.atan2(ye - ys, xe - xs)
    cx, cy = (xs + xe) / 2.0, (ys + ye) / 2.0
    c, s = math.cos(theta), math.sin(theta)
    clean, mask, rel = remove_stars(r, stars, sig, noise)
    bad, sat, relpeak = saturated_stars(r, stars, sig, noise)
    mask = mask | bad                                   # no peak is looked for on a saturated star's halo either
    S, cover, _ = filter_maps(clean, ~mask, L, theta, sig)
    Sc = np.where(cover >= MIN_COVERAGE, S, 0.0)       # a peak is looked for only among the places that are covered
    pk = (Sc == ndimage.maximum_filter(Sc, size=int(2 * sig) * 2 + 3)) & (Sc >= PEAK_MIN)
    py, px = np.nonzero(pk)
    inside = np.hypot(px - cx, py - cy) <= radius_px
    sa, sc = rank_sig if rank_sig else (1.0, 1.0)
    sa, sc = math.hypot(sa, L / 4.0 + sig), math.hypot(sc, sig)

    def q0(x, y):
        return (((x - cx) * c + (y - cy) * s) / sa) ** 2 + ((-(x - cx) * s + (y - cy) * c) / sc) ** 2
    peaks = sorted([(q0(x, y), float(Sc[y, x]), int(x), int(y)) for x, y in zip(px[inside], py[inside])])
    order = {(x, y): k for k, (_, x, y) in enumerate(sorted([(-p[1], p[2], p[3]) for p in peaks]))}   # rank by height, for the record
    satset = {(x_, y_) for x_, y_, _, _ in sat}
    cat = [(x, y) for x, y, g in stars if (x, y) not in satset]     # every catalog star to the catalog's limit, the saturated ones apart
    sx = np.array([s_[0] for s_ in stars]) if stars else np.zeros(0); sy = np.array([s_[1] for s_ in stars]) if stars else np.zeros(0)
    extras = []          # plate detections that the catalog does not list
    for x, y in det[:, :2] - 1.0:
        if (not len(sx) or np.min(np.hypot(sx - x, sy - y)) > 2.5) and not (0 <= int(round(y)) < r.shape[0] and 0 <= int(round(x)) < r.shape[1] and bad[int(round(y)), int(round(x))]):
            extras.append((float(x), float(y)))
    cands = []
    for _, s0, x, y in peaks[:MAX_TRIES]:
        if len(cands) >= MAX_CANDIDATES:
            break

        def joint_for(x0, y0):   # catalog stars, and the detections farther than 2 star widths from the trail centered at x0, y0,
            def clear(e):        # its ends included: nearer ones are taken for the trail itself (a long, bright trail is often
                t = max(-L / 2, min(L / 2, (e[0] - x0) * c + (e[1] - y0) * s))     # detected in pieces), so that a trail longer than
                return math.hypot(e[0] - (x0 + t * c), e[1] - (y0 + t * s)) > 2 * sig + 2.0   # predicted shows in the freed length; a
            return cat + [e for e in extras if clear(e)]                     # source there that other dates show is fitted as a blend
        joint0 = joint_for(x, y)
        f0 = tf.trail_fit(r, float(x), float(y), L, theta, sig, stars=joint0, search_px=(2.0, 2.0), bad=bad)
        # the peak can sit away from the trail's middle: judge "on the trail" again from the fitted trail and refit, until
        # the sources fitted with it stop changing; if they go round, do not settle within three refits, or the trail is
        # lost, the first fit stands
        f, joint, hist, how = f0, joint0, [joint0], None
        while f is not None:
            j2 = joint_for(f["x"], f["y"])
            if j2 == joint:
                break
            if any(j2 == h_ for h_ in hist):
                how = "the list went round"
            elif len(hist) > 3:
                how = "the list did not settle in three refits"
            else:
                f2 = tf.trail_fit(r, f["x"], f["y"], L, theta, sig, stars=j2, search_px=(1.0, 1.0), bad=bad)
                if f2 is not None:
                    f, joint = f2, j2; hist.append(j2); continue
                how = "the trail was lost on a refit"
            f, joint = f0, joint0; break
        if f is not None:
            f["refit"] = ("first fit kept: %s" % how) if how else ("settled after %d refits" % (len(hist) - 1))
            f["refit_fallback"] = how is not None
        if f is not None and not any(math.hypot(f["x"] - o["x"], f["y"] - o["y"]) < 1.0 for o in cands):   # two peaks of one trail give one candidate
            f.update(peak_snr=s0, rank=order[(x, y)], joint=joint, d_along=(f["x"] - cx) * c + (f["y"] - cy) * s, d_across=-(f["x"] - cx) * s + (f["y"] - cy) * c)
            cands.append(f)
    yi, xi = int(round(cy)), int(round(cx))
    inimg = 0 <= yi < S.shape[0] and 0 <= xi < S.shape[1]
    return dict(L=L, theta=theta, cx=cx, cy=cy, cands=cands, n_peaks=len(peaks), at_pred=float(S[yi, xi]) if inimg else float("nan"),
                cover_at_pred=float(cover[yi, xi]) if inimg else 0.0, rel=rel, bad=bad, saturated=sat, relpeak=relpeak)


def pick(cands, s_al, s_ac, skip=()):
    """the candidate that agrees best with the prediction: smallest (along/s_al)^2 + (across/s_ac)^2, in pixels, where the
    two sigmas hold the prediction's own uncertainty, the clock and a first guess of the fit's error for that candidate"""
    best = None
    for f in cands:
        f["q"] = float((f["d_along"] / s_al(f)) ** 2 + (f["d_across"] / s_ac(f)) ** 2)
        if id(f) not in skip and (best is None or f["q"] < best["q"]):
            best = f
    return best


CATALOG_CACHES = ("%s_gaia.npy", "%s_gaia_color.npy", "%s_gaia_faint.npy")   # each fetched for the plate's cutout


def drop_catalog_caches(out, survey):
    """remove the Gaia catalogs stored for a plate's cutout, before the cutout is fetched (again): one fetched larger
    would otherwise keep the catalogs of the smaller one (dev5 check, minor). Returns the files removed."""
    gone = []
    for pat in CATALOG_CACHES:
        f = os.path.join(out, pat % survey)
        if os.path.exists(f):
            os.remove(f); gone.append(os.path.basename(f))
    return gone


def dra_deg(a, b):
    """RA difference a - b in degrees, in [-180, 180): right across RA 0h"""
    return (a - b + 180.0) % 360.0 - 180.0


FOLDER_PLACE_DEG = 3.5   # a POSS-I plate is 6.5 degrees square: a place on it is within 3.25 degrees of its center each way
FOLDER_POLE_DEC = 84.5   # beyond it east and north at the plate center say little about the plate's edges


def step_arcsec(a, b, cd):
    """place a minus place b on the sky in arcsec (east, north), the RA difference taken right across 0h; cd is the
    cosine of the declination to use"""
    return dra_deg(a["ra"], b["ra"]) * cd * 3600.0, (a["dec"] - b["dec"]) * 3600.0


def plate_header(survey, ra, dec, out):
    """the plate's header: the one stored in the run folder, else fetched and stored. A stored header whose plate center
    is more than FOLDER_PLACE_DEG from the place given, east-west or north-south on the sky, belongs to another run
    (for a plate centered beyond FOLDER_POLE_DEC, whose edges can lie at any angle to north: more than that times
    sqrt(2), the corner's distance, in any direction): refused, so a folder is never measured
    with the plates of another place or object"""
    from astropy.io import fits
    hp = os.path.join(out, "%s_header.fits" % survey)
    if not os.path.exists(hp):
        return pc.fetch_dss(survey, ra, dec, 1.0, path=hp).header
    h0 = fits.getheader(hp)
    c = pc.plate_center(h0)
    if c is None or not (math.isfinite(c[0]) and math.isfinite(c[1])):
        raise RuntimeError("the %s header stored in the folder gives no plate center, so the plate cannot be tied to the place given" % survey)
    if not (math.isfinite(ra) and math.isfinite(dec) and abs(dec) <= 90.0):
        raise RuntimeError("the place given (%s, %s) is not a place on the sky" % (ra, dec))
    cosd = math.sin(math.radians(c[1])) * math.sin(math.radians(dec)) + \
        math.cos(math.radians(c[1])) * math.cos(math.radians(dec)) * math.cos(math.radians(ra - c[0]))
    sep = math.degrees(math.acos(max(-1.0, min(1.0, cosd))))                                # the place from the plate center
    ok = sep <= FOLDER_PLACE_DEG * math.sqrt(2.0)
    if ok and abs(c[1]) <= FOLDER_POLE_DEC:
        xi, eta = pc.tangent(np.array([float(ra)]), np.array([float(dec)]), c[0], c[1])
        ok = max(abs(float(xi[0])), abs(float(eta[0]))) / 3600.0 <= FOLDER_PLACE_DEG
    if not ok:
        raise RuntimeError("the folder holds the header of a %s plate of another place (the place given is %.1f deg from its center): "
                           "use a new folder, or check the place" % (survey, sep))
    return h0


def measure(survey, cmd, ra, dec, out):
    """one plate: header, times, prediction, cutout centered on the prediction, plate solution, candidates"""
    from astropy.io import fits
    h0 = plate_header(survey, ra, dec, out)
    info = pc.plate_info(h0)
    t0, exp = info["start"], info["exp_min"]
    ef = os.path.join(out, "%s_eph.json" % survey)
    tag = dict(command=cmd, site=info["site"], start=t0.isoformat(), exp_min=exp)
    eph = None
    if os.path.exists(ef):
        old = json.load(open(ef))
        if isinstance(old, dict) and old.get("for") == tag:      # a stored prediction is used only for the same times
            eph = old["points"]
    if eph is None:
        eph = [pc.horizons_at(cmd, info["site"], pc.jd_from_datetime(t0 + dt.timedelta(minutes=f * exp))) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        json.dump({"for": tag, "points": eph}, open(ef, "w"))
    mid = eph[2]
    rate = math.hypot(mid["dra"], mid["ddec"])
    res = dict(survey=survey, plate=info["plate"], label=info["label"], start=t0.isoformat(timespec="milliseconds"), mid=info["mid"].isoformat(timespec="milliseconds"),
               exp_min=exp, time_note=info["time_note"], flag=info["flag"], reportable=bool(info["reportable"]), clock_sigma_min=info.get("clock_sigma_min"),
               hour_angle_diff_min=info.get("hour_angle_diff_min"), V=mid["V"], rate=round(rate, 2), dra=mid["dra"], ddec=mid["ddec"],
               jpl_3sigma=[mid["smaa"], mid["smia"], mid["theta"]], target=mid.get("target", ""), site=info["site"], status="started")
    cov_jpl, _ = pc.ellipse_cov(dict(smaa=mid["smaa"], smia=mid["smia"], theta=mid["theta"], ra3=mid["ra3"], dec3=mid["dec3"]))
    if cov_jpl is None:
        return dict(res, status="no uncertainty from Horizons for the prediction"), None
    cd = math.cos(math.radians(mid["dec"]))
    L_arc = math.hypot(dra_deg(eph[4]["ra"], eph[0]["ra"]) * cd, eph[4]["dec"] - eph[0]["dec"]) * 3600.0
    radius_arc = max(SEARCH_MIN_ARCSEC, SEARCH_FACTOR * mid["smaa"])
    # room for the artificial trails beside a long trail too: they lie at least L + 8 star sigmas from it, each wholly on
    # the cutout, so the half-size needs about 1.5 L plus 12 sigmas and a margin (audit 4, m3; only trails over about
    # 200" get a cutout larger than CUT_ARCMIN from this)
    size = min(60.0, max(CUT_ARCMIN, 2.0 * max(radius_arc + L_arc / 2.0 + 150.0, 1.5 * L_arc + 120.0) / 60.0))
    path = os.path.join(out, "%s.fits" % survey)
    # a cutout kept from an earlier run is used only if it is as large as this one needs (follow-up check, finding 6)
    if pc.cutout_covers(path, np.array([mid["ra"]]), np.array([mid["dec"]]), size * 60.0 / 2.0 * 0.95):
        hdu = fits.open(path)[0]
    else:
        drop_catalog_caches(out, survey)        # catalogs kept for an older, smaller cutout would not cover this one
        hdu = pc.fetch_dss(survey, mid["ra"], mid["dec"], size, path=path)
    if hdu is None:
        return dict(res, status="no cutout at the predicted place"), None
    h = hdu.header; img = hdu.data.astype(float)
    if pc.plate_info(h)["plate"] != info["plate"]:
        return dict(res, status="the archive serves another plate (%s) at the predicted place" % pc.plate_info(h)["plate"]), None
    gf = os.path.join(out, "%s_gaia.npy" % survey)
    if os.path.exists(gf):
        gcat = np.load(gf)
    else:
        size_deg = max(h["NAXIS1"], h["NAXIS2"]) * h["XPIXELSZ"] * h.get("PLTSCALE", 67.2) / 1000.0 / 3600.0
        gcat = pc.gaia_cone(mid["ra"], mid["dec"], size_deg * 0.75); np.save(gf, gcat)
    gep = pc.gaia_at_epoch(gcat, pc.decyear(info["mid"]))
    det, noise, sig = pc.detect(img, 4.0)
    fit = pc.fit_astrometry(det, h, gep, mid["ra"], mid["dec"])
    if fit is None:
        return dict(res, status="astrometry failed"), None
    scale = math.sqrt(abs(fit["cx"][1] * fit["cy"][2] - fit["cx"][2] * fit["cy"][1]))
    px = [pc.invert_astrometry(fit, h, e["ra"], e["dec"]) for e in eph]
    (xs, ys), (xe, ye) = px[0], px[4]
    r = pc.residual_image(img)
    ny, nx = r.shape
    radius = radius_arc / scale
    cx, cy = (xs + xe) / 2 - 1.0, (ys + ye) / 2 - 1.0
    marg = radius + math.hypot(xe - xs, ye - ys) / 2 + 4 * sig + 4
    fwhm = 2.3548 * sig * scale
    band = "red" if survey.endswith("red") else "blue"
    snr_exp = 5.0 * 10 ** (0.4 * (V5[band] - (mid["V"] + trail_loss(L_arc, fwhm)))) if np.isfinite(mid["V"]) else float("nan")
    if fit.get("crowded"):
        res["astrometry_crowded"] = True    # solved with the crowded-field rule (precovery._astrometry_pairs)
    res.update(scale=round(scale, 4), fwhm_arcsec=round(fwhm, 2), n_ref=fit["n"], rms_arcsec=round(fit["rms"], 3),
               L_pred_arcsec=round(math.hypot(xe - xs, ye - ys) * scale, 2), search_radius_arcsec=round(radius_arc, 1), astCat="Gaia3",
               snr_expected=round(snr_exp, 1) if np.isfinite(snr_exp) else None)
    if not (marg <= cx < nx - marg and marg <= cy < ny - marg):
        return dict(res, status="the search circle leaves the cutout"), None
    stars = []
    if fit.get("crowded"):      # audit 5, M4: about 100,000 stars on a crowded plate, inverted at once
        gxs, gys = pc.invert_astrometry_many(fit, h, gep[:, 0], gep[:, 1])
        for gx, gy, g in zip(gxs, gys, gep[:, 2]):
            if 0 <= gx - 1 < nx and 0 <= gy - 1 < ny:
                stars.append((float(gx) - 1.0, float(gy) - 1.0, float(g)))
    else:
        for k in range(len(gep)):
            gx, gy = pc.invert_astrometry(fit, h, gep[k, 0], gep[k, 1])
            if 0 <= gx - 1 < nx and 0 <= gy - 1 < ny:
                stars.append((gx - 1.0, gy - 1.0, float(gep[k, 2])))
    u = np.array([mid["dra"], mid["ddec"]]) / rate; n = np.array([-u[1], u[0]])     # east, north: along and across the motion
    clock = (info.get("clock_sigma_min") or 0.6) / 60.0 * rate
    j_al, j_ac = math.sqrt(float(u @ cov_jpl @ u)), math.sqrt(float(n @ cov_jpl @ n))
    A = analyse(r, det, sig, noise, stars, (xs - 1.0, ys - 1.0, xe - 1.0, ye - 1.0), radius,
                rank_sig=(math.hypot(j_al, clock) / scale, j_ac / scale))
    # the chord's middle on the sky (what a straight trail's center is near), and where the object was at mid-exposure
    ra_c, dec_c = pc.apply_astrometry(fit, np.array([A["cx"] + 1.0]), np.array([A["cy"] + 1.0]))
    ra_c, dec_c = float(ra_c[0]), float(dec_c[0])
    cE, cN = pc.tangent(np.array([mid["ra"]]), np.array([mid["dec"]]), ra_c, dec_c)
    mc = np.array([float(cE[0]), float(cN[0])])
    ctx = dict(h=h, fit=fit, scale=scale, sig=sig, r=r, A=A, u=u, n=n, clock=clock, cov_jpl=cov_jpl, info=info, mid=mid, rate=rate, tried=set(),
               det=det, gep=gep, gcat=gcat, out=out, survey=survey,
               s_al=lambda f: math.hypot(math.hypot(fit["rms"], clock) / scale, math.hypot(j_al / scale, (A["L"] / 2 + 2 * sig) / max(f["peak_snr"], 1.0))),
               s_ac=lambda f: math.hypot(fit["rms"] / scale, math.hypot(j_ac / scale, 2 * sig / max(f["peak_snr"], 1.0))),
               chord=(ra_c, dec_c), mc=mc, snr_exp=snr_exp,
               noise=noise, stars=stars, pred=(xs - 1.0, ys - 1.0, xe - 1.0, ye - 1.0), radius_px=radius, marg=marg,
               rank_sig=(math.hypot(j_al, clock) / scale, j_ac / scale))
    best = pick(A["cands"], ctx["s_al"], ctx["s_ac"])

    def sky(f):     # a candidate's offset from the predicted chord middle, along and across the motion on the sky
        a_, d_ = pc.apply_astrometry(fit, np.array([f["x"] + 1.0]), np.array([f["y"] + 1.0]))
        e_, n_ = pc.tangent(a_, d_, ra_c, dec_c)
        v = np.array([float(e_[0]), float(n_[0])])
        return round(float(v @ u), 2), round(float(v @ n), 2)
    res.update(n_peaks=A["n_peaks"], filter_snr_at_prediction=round(A["at_pred"], 1), usable_share_at_prediction=round(A["cover_at_pred"], 2),
               chord_ra=ra_c, chord_dec=dec_c, mid_minus_chord=[round(float(mc[0]), 3), round(float(mc[1]), 3)],
               candidates=[dict(peak_snr=round(f["peak_snr"], 1), rank=f["rank"], along=sky(f)[0], across=sky(f)[1], q=round(f["q"], 1)) for f in A["cands"]])
    if best is None:
        return dict(res, status="no peak in the search circle"), ctx
    return res, ctx


def null_control(p, ctx, places=None, seed=None, offsets=None):
    """audit 5, M3: can noise on this plate match the trail? The same search (analyse) is run at places with no asteroid,
    120-300" from the prediction, with the trail's own length and direction. A place is a hit when it has a candidate
    whose peak is as high as the trail's and which lies within 3 sigma of that place's prediction, sigma being the
    trail's own total error along and across the motion. Any hit, or fewer than NULL_MIN_PLACES places on the cutout,
    leaves the trail unconfirmed. Fixed sources count as hits too, so the test errs toward caution. offsets: the places
    as (dx, dy) in px from the prediction, instead of random ones (for the self-test)."""
    places = NULL_PLACES if places is None else places
    r, sig, scale = ctx["r"], ctx["sig"], ctx["scale"]
    ny, nx = r.shape
    xs, ys, xe, ye = ctx["pred"]
    cx, cy = (xs + xe) / 2.0, (ys + ye) / 2.0
    L = math.hypot(xe - xs, ye - ys)
    th = math.atan2(ye - ys, xe - xs); c_, s_ = math.cos(th), math.sin(th)
    box_al, box_ac = 3.0 * p["tot_along"] / scale, 3.0 * p["tot_across"] / scale
    need = p["peak_snr"]
    lo = max(NULL_RING_ARCSEC[0] / scale, 2.0 * ctx["radius_px"] + L)
    hi = max(NULL_RING_ARCSEC[1] / scale, lo + 1.0)
    rng = np.random.default_rng(seed if seed is not None else (zlib.crc32(("%s %s" % (p.get("plate"), p.get("survey"))).encode()) & 0xffffffff))
    out = dict(places=0, hits=0, peak_snr=need, box_arcsec=[round(3.0 * p["tot_along"], 2), round(3.0 * p["tot_across"], 2)], hit_places=[])
    tries = 0
    todo = list(offsets) if offsets is not None else None
    while out["places"] < places and tries < 20 * places:
        tries += 1
        if todo is not None:
            if not todo:
                break
            dx, dy = todo.pop(0)
        else:
            rad = rng.uniform(lo, hi); ang = rng.uniform(0.0, 2.0 * math.pi)
            dx, dy = rad * math.cos(ang), rad * math.sin(ang)
        mx, my = cx + dx, cy + dy
        if not (ctx["marg"] <= mx < nx - ctx["marg"] and ctx["marg"] <= my < ny - ctx["marg"]):
            continue
        A = analyse(r, ctx["det"], sig, ctx["noise"], ctx["stars"], (xs + dx, ys + dy, xe + dx, ye + dy), ctx["radius_px"], rank_sig=ctx["rank_sig"])
        out["places"] += 1
        for f in A["cands"]:
            al = (f["x"] - mx) * c_ + (f["y"] - my) * s_; ac = -(f["x"] - mx) * s_ + (f["y"] - my) * c_
            if f["peak_snr"] >= need and abs(al) <= box_al and abs(ac) <= box_ac:
                out["hits"] += 1
                out["hit_places"].append(dict(offset_arcsec=[round(dx * scale, 1), round(dy * scale, 1)], peak_snr=round(f["peak_snr"], 1),
                                              along=round(al * scale, 2), across=round(ac * scale, 2)))
                break
    return out


def color_catalog(ctx):
    """Gaia DR3 with BP-RP for the calibration stars, at the plate epoch, with the sources fainter than G 21 added (they
    count for the stars' isolation). The positions keep the run's own catalog; this one is fetched only when that has no
    color column (catalogs stored before 1.2.0), and stored beside it."""
    gcat, out, sv, h, mid = ctx["gcat"], ctx["out"], ctx["survey"], ctx["h"], ctx["mid"]
    size_deg = max(h["NAXIS1"], h["NAXIS2"]) * h["XPIXELSZ"] * h.get("PLTSCALE", 67.2) / 1000.0 / 3600.0
    if gcat.shape[1] < 6:
        gf = os.path.join(out, "%s_gaia_color.npy" % sv)
        if os.path.exists(gf):
            gcat = np.load(gf)
        else:
            gcat = pc.gaia_cone(mid["ra"], mid["dec"], size_deg * 0.75); np.save(gf, gcat)
    ff = os.path.join(out, "%s_gaia_faint.npy" % sv)
    if os.path.exists(ff):
        faint = np.load(ff)
    else:
        faint = pc.gaia_faint_cone(mid["ra"], mid["dec"], size_deg * 0.75); np.save(ff, faint)
    year = pc.decyear(ctx["info"]["mid"])
    return np.vstack([pc.gaia_at_epoch(gcat, year), pc.gaia_at_epoch(faint, year)]) if len(faint) else pc.gaia_at_epoch(gcat, year)


def trail_magnitude(ctx, flux, flux_noise, flux_one_source=None):
    """the trail's magnitude, Rc on a red plate and Bj on a blue one, with dss-precovery 1.2.0's calibration (as the MPC
    accepted for 2003 OP32): Gaia stars converted by the Gaia DR3 documentation's Table 5.9, a straight line fitted to
    the isolated stars within 1 mag, no color term, on instrumental magnitudes -2.5 log10 of the fitted peak of a
    Gaussian of the stars' width. The scans record photographic density, not light, so a trail is compared with stars
    where its image is as dense: its fitted ridge (its light times the ridge of a trail of unit light) is calibrated as
    a star's peak is, which gives the magnitude of the star whose image is as dense as the ridge; the trail spreads that
    density along its length, so its light is the star's times 1 / (2 pi sigma^2 x ridge of the unit trail):
    m = m(ridge) + 2.5 log10(2 pi sigma^2 x unit ridge). (Tested on 28 red and 30 blue plates of development objects:
    no trend with trail length; photometry/trail-photometry-test-2026-11-18.md.) rmsMag: the calibration scatter, the
    trail's flux scatter among the artificial trails around it, and for a blend half the change when the fixed source
    is fitted; rounded up to 0.1."""
    band = magnitudes.plate_band(ctx["h"])
    out = dict(band=band, band_mag=float("nan"), rms_mag=float("nan"), mag_method="peak-equivalent")
    if band is None:
        out["mag_note"] = "not a POSS-I plate"; return out
    if not (np.isfinite(flux) and flux > 0):
        out["mag_note"] = "no fitted light"; return out
    try:
        gall = color_catalog(ctx)
    except Exception as e:  # noqa
        out["mag_note"] = "the Gaia query for the calibration failed (%s)" % str(e)[:100]; return out
    det, fit, sig, A = ctx["det"], ctx["fit"], ctx["sig"], ctx["A"]
    ra0, dec0 = ctx["chord"]
    cra, cdec = pc.apply_astrometry(fit, det[:, 0], det[:, 1])
    cxi, ceta = pc.tangent(cra, cdec, ra0, dec0)
    gxi, geta = pc.tangent(gall[:, 0], gall[:, 1], ra0, dec0)
    inst_s, cat_s, why = magnitudes.calibration_stars(cxi, ceta, det[:, 9], det[:, 2], gxi, geta, gall[:, 2], gall[:, 4], gall[:, 3], band)
    out.update(mag_calibration_stars=int(len(inst_s)), mag_stars_set_aside=why)
    unit_ridge = float(tf.trail_model(np.zeros((1, 1)), np.zeros((1, 1)), 0.0, 0.0, A["L"], A["theta"], sig)[0, 0])
    geometry = 2.5 * math.log10(2.0 * math.pi * sig * sig * unit_ridge)          # 0 for a point, below 0 for a trail
    inst_r = -2.5 * math.log10(flux * unit_ridge)
    cal = magnitudes.calibrate(inst_s, cat_s, inst_r)
    if cal is None:
        out["mag_note"] = magnitudes.calibration_problem(inst_s, cat_s, inst_r); return out
    noise = magnitudes.peak_noise_mag(cal["a"], flux, flux_noise)               # the ridge's relative noise is the light's
    deblend = magnitudes.deblend_mag(cal["a"], flux, flux_one_source)
    err, rnd, parts = magnitudes.rms_mag(cal["scatter"], dict(noise=noise, deblend=deblend))
    out.update(band_mag=float(cal["mag"] + geometry), band_mag_err=float(err), rms_mag=rnd, inst_mag=round(inst_r, 3),
               mag_calibration=dict(stars=cal["n"], slope=round(cal["a"], 4), zero=round(cal["b"], 4), scatter=round(cal["scatter"], 3),
                                    geometry=round(geometry, 3), noise=round(parts["noise"], 3) if np.isfinite(parts["noise"]) else None,
                                    deblend=round(parts["deblend"], 3)))
    return out


def safe_trail_magnitude(ctx, flux, flux_noise, flux_one_source=None):
    """trail_magnitude, but an error inside it costs only the magnitude: the plate keeps its position, and the error is
    recorded in mag_note"""
    try:
        return trail_magnitude(ctx, flux, flux_noise, flux_one_source)
    except Exception as e:  # noqa
        try:
            band = magnitudes.plate_band(ctx["h"])
        except Exception:  # noqa
            band = None
        return dict(band=band, band_mag=float("nan"), rms_mag=float("nan"), mag_method="peak-equivalent",
                    mag_note="the magnitude could not be computed (%s: %s)" % (type(e).__name__, str(e)[:100]))


def finalize(res, ctx, rng, cand=None, extra=()):
    """the best candidate not yet tried (or cand), turned into a position with errors (in place). extra: fixed sources
    seen on other dates [(ra, dec)], fitted with the trail as sources of their own; the artificial trails then carry the
    same sources at the same offsets, and the trail's shift when a source's place is moved by SRC_POS_ERR goes into the
    error. False when no candidate is left."""
    A, fit, scale, sig = ctx["A"], ctx["fit"], ctx["scale"], ctx["sig"]
    for k in POS_KEYS:
        res.pop(k, None)
    res.pop("blend", None)
    if cand is None:
        f = pick(A["cands"], ctx["s_al"], ctx["s_ac"], skip=ctx["tried"])
        if f is None:
            res["status"] = "no candidate left"; return False
        ctx["tried"].add(id(f))
    else:
        f = cand
    ctx["last"] = f
    refit, refit_fallback = f.get("refit"), bool(f.get("refit_fallback"))
    flux_one_source = None              # the trail's light before fixed sources from other dates were fitted with it
    u, n, rate, mc = ctx["u"], ctx["n"], ctx["rate"], ctx["mc"]
    b_al = b_ac = p_al = p_ac = 0.0
    comps = ()
    if extra:
        ex = []
        for ra_, dec_ in extra:
            x_, y_ = pc.invert_astrometry(fit, ctx["h"], ra_, dec_)
            ex.append((x_ - 1.0, y_ - 1.0))
        base = [j_ for j_ in f["joint"] if all(math.hypot(j_[0] - e_[0], j_[1] - e_[1]) > 2.0 for e_ in ex)]   # the same source once
        f2 = tf.trail_fit(ctx["r"], f["x"], f["y"], A["L"], A["theta"], sig, stars=base + ex, search_px=(1.0, 1.0), bad=A.get("bad"))
        if f2 is None:
            res.update(status="the trail does not survive a fit with the fixed sources", blend=dict(n=len(ex), flux_kept=0.0)); return True
        c0, s0 = math.cos(A["theta"]), math.sin(A["theta"])
        b_al = ((f2["x"] - f["x"]) * c0 + (f2["y"] - f["y"]) * s0) * scale
        b_ac = (-(f2["x"] - f["x"]) * s0 + (f2["y"] - f["y"]) * c0) * scale
        # how far the trail moves when a source's place is moved by its own uncertainty, along and across the motion
        dpx = SRC_POS_ERR / scale
        for k_, (x_, y_) in enumerate(ex):
            for ddx, ddy in ((dpx * c0, dpx * s0), (-dpx * c0, -dpx * s0), (-dpx * s0, dpx * c0), (dpx * s0, -dpx * c0)):
                moved = list(ex); moved[k_] = (x_ + ddx, y_ + ddy)
                f3 = tf.trail_fit(ctx["r"], f2["x"], f2["y"], A["L"], A["theta"], sig, stars=base + moved, search_px=(0.5, 0.5), free_shape=False, bad=A.get("bad"))
                if f3 is not None:
                    p_al = max(p_al, abs(((f3["x"] - f2["x"]) * c0 + (f3["y"] - f2["y"]) * s0) * scale))
                    p_ac = max(p_ac, abs((-(f3["x"] - f2["x"]) * s0 + (f3["y"] - f2["y"]) * c0) * scale))
        f2.update(peak_snr=f["peak_snr"], rank=f["rank"], joint=base + ex)
        flux_one_source = f["flux"]
        amps = {(round(a_[0], 3), round(a_[1], 3)): a_[2] for a_ in f2.get("star_amps", [])}
        res["blend"] = dict(n=len(ex), shift=[round(b_al, 2), round(b_ac, 2)], flux_kept=round(f2["flux"] / f["flux"], 2) if f["flux"] > 0 else 0.0,
                            amplitudes=[round(amps.get((round(x_, 3), round(y_, 3)), 0.0), 1) for x_, y_ in ex], place_term=[round(p_al, 2), round(p_ac, 2)])
        f = f2
    # every source fitted with the trail that lies near it (catalog stars, plate detections, fixed sources from other
    # dates), at its fitted height: the artificial trails carry the same ones at the same offsets
    c0, s0 = math.cos(A["theta"]), math.sin(A["theta"])
    comps = []
    for sx_, sy_, a_ in f.get("star_amps", []):
        dx_, dy_ = sx_ - f["x"], sy_ - f["y"]
        t_ = max(-A["L"] / 2, min(A["L"] / 2, dx_ * c0 + dy_ * s0))
        if a_ > 0 and math.hypot(dx_ - t_ * c0, dy_ - t_ * s0) <= 4 * sig + 2.0:
            comps.append((dx_, dy_, a_))
    comps = tuple(comps)
    long_enough = bool(A["L"] >= 3.0 * 2.3548 * sig)
    # a straight, uniform trail fitted to the real path: its center lies between the chord's middle and the mid-exposure
    # place. Across the motion it sits two thirds of the way to the arc; along it, near the chord's middle on a long
    # trail and near the mean place (one third of the way) on a short one.
    mc_al, mc_ac = float(mc @ u), float(mc @ n)
    lw = A["L"] / (2.3548 * sig)                                   # the trail's length in star widths
    f_al = 0.2 + 0.55 * min(1.0, max(0.0, (lw - 3.0) / 8.0))      # 0.2 up to 3 star widths, 0.75 from 11 (synthetic trails)
    step = f_al * mc_al * u + (1.0 / 3.0) * mc_ac * n            # from the fitted center to the mid-exposure place
    ra_f, dec_f = pc.apply_astrometry(fit, np.array([f["x"] + 1.0]), np.array([f["y"] + 1.0]))
    oxi, oeta = pc.tangent(ra_f, dec_f, ctx["chord"][0], ctx["chord"][1])
    d = np.array([float(oxi[0]), float(oeta[0])]) - (mc - step)   # the fit minus where a fit of the predicted path would lie
    along, across = float(d @ u), float(d @ n)
    inj = tf.injection_near(ctx["r"], (f["x"], f["y"]), f["flux"], A["L"], A["theta"], sig, rng, stars=f["joint"], radius_px=150.0 / scale, n=N_INJECT,
                            companions=comps, bad=A.get("bad"))
    # the halos of saturated stars left out of the fit: the share of the trail on them, whether an end lies there or off
    # the cutout, the stars, and the halo term: the artificial trails above fall at random places, not in this trail's
    # place beside such a star, so trails in that place, turned around the star, give the error there; the larger of the
    # two is taken
    bad = A.get("bad"); masked_share, end_masked, sat_near, h_al, h_ac, halo_n = 0.0, False, [], 0.0, 0.0, None
    if bad is not None:
        nyb, nxb = bad.shape
        on = lambda x_, y_: (not (0 <= int(round(y_)) < nyb and 0 <= int(round(x_)) < nxb)) or bool(bad[int(round(y_)), int(round(x_))])  # noqa: E731
        ts = np.linspace(-A["L"] / 2, A["L"] / 2, max(9, int(A["L"]) + 1))
        masked_share = float(np.mean([on(f["x"] + t_ * c0, f["y"] + t_ * s0) for t_ in ts]))
        for sgn in (-1, 1):     # from 2 star sigmas past an end to 4 inside it: hidden when a third of it is
            tt = sgn * np.linspace(A["L"] / 2 + 2 * sig, A["L"] / 2 - 4 * sig, 13)
            end_masked = end_masked or float(np.mean([on(f["x"] + t_ * c0, f["y"] + t_ * s0) for t_ in tt])) >= 1.0 / 3.0
    # the stars that can pull the trail: saturated ones whose halo comes within 8 star sigmas of it (within 4 the plate is
    # not reportable), and bright catalog stars fitted with it (peak BRIGHT_SHARE of the ceiling or more) within 4 sigma + 2 px.
    # Around the three nearest, artificial trails in this trail's place, turned around the star, give the error there.
    around, bright_near, halo_none = [], [], False
    seg = lambda x_, y_: math.hypot(x_ - f["x"] - max(-A["L"] / 2, min(A["L"] / 2, (x_ - f["x"]) * c0 + (y_ - f["y"]) * s0)) * c0,  # noqa: E731
                                    y_ - f["y"] - max(-A["L"] / 2, min(A["L"] / 2, (x_ - f["x"]) * c0 + (y_ - f["y"]) * s0)) * s0)
    for x_, y_, g_, rad_ in A.get("saturated", []):
        gap = seg(x_, y_) - rad_
        if gap <= 8 * sig:
            around.append((gap, x_, y_))
        if gap <= 4 * sig:
            sat_near.append(dict(G=round(g_, 1), along=round(((x_ - f["x"]) * c0 + (y_ - f["y"]) * s0) * scale, 1),
                                 across=round((-(x_ - f["x"]) * s0 + (y_ - f["y"]) * c0) * scale, 1), radius=round(rad_ * scale, 1)))
    relpk = A.get("relpeak", {})
    for x_, y_ in f["joint"]:
        if relpk.get((x_, y_), 0.0) >= BRIGHT_SHARE and seg(x_, y_) <= 4 * sig + 2.0:
            around.append((seg(x_, y_), x_, y_))
            bright_near.append(dict(peak=round(relpk[(x_, y_)], 2), along=round(((x_ - f["x"]) * c0 + (y_ - f["y"]) * s0) * scale, 1),
                                    across=round((-(x_ - f["x"]) * s0 + (y_ - f["y"]) * c0) * scale, 1)))
    for _, hx, hy in sorted(around)[:3]:
        hi = tf.injection_around(ctx["r"], (hx, hy), (f["x"], f["y"]), f["flux"], A["L"], A["theta"], sig, rng, stars=f["joint"], n=24, bad=bad,
                                 real_share=f.get("masked_share", 0.0))
        if hi is None:
            halo_none = True; continue
        h_al, h_ac, halo_n = max(h_al, hi["along"] * scale), max(h_ac, hi["across"] * scale), (halo_n or 0) + hi["n"]
    res.update(peak_snr=round(f["peak_snr"], 1), peak_rank=f["rank"], along=round(along, 2), across=round(across, 2), flux=round(f["flux"], 1), n_joint=f["n_stars"],
               n_near=len(comps),
               clock_offset_s=round(along / rate * 3600.0, 0), trail_long_enough=long_enough,
               saturated_near=sat_near, bright_near=bright_near, trail_masked_share=round(masked_share, 2), end_masked=bool(end_masked), refit=refit, refit_fallback=refit_fallback,
               star_error_missing=bool(halo_none))
    if inj is None:
        res["status"] = "errors could not be estimated (too few artificial trails recovered)"; return True
    excess = lambda v, noise: math.sqrt(max(0.0, v * v - noise * noise))  # noqa: E731
    seen = f.get("uneven_shift", 0.0) * scale
    uneven_all = excess(seen, (inj.get("uneven") or 0.0) * scale)       # beyond what a uniform trail shows by noise
    cap = SLOPE_MAX * A["L"] * scale / 12.0
    uneven = min(uneven_all, cap)
    has_free = "free_L" in f
    length_term = 0.5 * excess(f["free_L"] - A["L"], inj.get("L") or 0.0) * scale if (has_free and long_enough) else 0.0
    i_al, i_ac = max(inj["along"] * scale, h_al), max(inj["across"] * scale, h_ac)
    s_ac = math.sqrt(i_ac ** 2 + fit["rms"] ** 2 + (0.2 * mc_ac) ** 2 + p_ac ** 2)
    s_al = math.sqrt(i_al ** 2 + fit["rms"] ** 2 + uneven ** 2 + length_term ** 2 + (0.35 * mc_al) ** 2 + p_al ** 2)
    C = s_al ** 2 * np.outer(u, u) + s_ac ** 2 * np.outer(n, n)             # east, north: the position alone
    Cc = C + ctx["clock"] ** 2 * np.outer(u, u)                             # with the plate clock folded in along the motion
    Ct = Cc + ctx["cov_jpl"]
    pos = np.array([float(oxi[0]), float(oeta[0])]) + step                  # the mid-exposure place
    ra_r, dec_r = pc.untangent(np.array([pos[0]]), np.array([pos[1]]), ctx["chord"][0], ctx["chord"][1])
    c, s = math.cos(A["theta"]), math.sin(A["theta"])
    ends = [pc.apply_astrometry(fit, np.array([f["x"] + 1.0 + q * A["L"] / 2 * c]), np.array([f["y"] + 1.0 + q * A["L"] / 2 * s])) for q in (-1, 1)]
    ridge = float(f["flux"] * tf.trail_model(np.zeros((1, 1)), np.zeros((1, 1)), 0.0, 0.0, A["L"], A["theta"], sig)[0, 0])
    snr = f["flux"] / inj["flux"] if inj["flux"] > 0 else float("nan")
    corr = lambda M: round(float(M[0, 1] / math.sqrt(M[0, 0] * M[1, 1])), 2)  # noqa: E731
    res.update(status="ok", ra=round(float(ra_r[0]), 7), dec=round(float(dec_r[0]), 7), ra_chord_middle=round(float(ra_f[0]), 7), dec_chord_middle=round(float(dec_f[0]), 7),
               sig_along=round(s_al, 2), sig_across=round(s_ac, 2), sig_clock_arcsec=round(ctx["clock"], 2), rms_time_s=round((ctx["info"].get("clock_sigma_min") or 0.6) * 60.0, 0),
               err_parts=dict(injected=[round(inj["along"] * scale, 2), round(inj["across"] * scale, 2)], plate=round(fit["rms"], 2), uneven=round(uneven, 2), length=round(length_term, 2),
                              uneven_seen=round(abs(seen), 2), uneven_by_noise=round((inj.get("uneven") or 0.0) * scale, 2), uneven_cap=round(cap, 2),
                              path=[round(0.35 * abs(mc_al), 3), round(0.2 * abs(mc_ac), 3)], source_place=[round(p_al, 2), round(p_ac, 2)],
                              stars_beside=([round(h_al, 2), round(h_ac, 2), halo_n] if halo_n else None), stars_beside_missing=bool(halo_none)),
               # rms_ra, rms_dec, rms_corr: the position alone, to go with rms_time_s; the *_with_clock set holds the clock too, to be used without a time uncertainty
               rms_ra=round(math.sqrt(C[0, 0]), 2), rms_dec=round(math.sqrt(C[1, 1]), 2), rms_corr=corr(C),
               rms_ra_with_clock=round(math.sqrt(Cc[0, 0]), 2), rms_dec_with_clock=round(math.sqrt(Cc[1, 1]), 2), rms_corr_with_clock=corr(Cc),
               tot_along=round(math.sqrt(float(u @ Ct @ u)), 2), tot_across=round(math.sqrt(float(n @ Ct @ n)), 2), cov=[[float(Cc[0, 0]), float(Cc[0, 1])], [float(Cc[1, 0]), float(Cc[1, 1])]],
               snr=round(snr, 1) if np.isfinite(snr) else None, n_injected=inj["n"], n_lost=inj["lost"], slope=round(f.get("slope", float("nan")), 2),
               along_if_slope_freed=round(along + seen, 2), uneven_beyond_cap=bool(abs(seen) - 3.0 * (inj.get("uneven") or 0.0) * scale > cap),
               mag_minus_expected=round(-2.5 * math.log10(snr / ctx["snr_exp"]), 2) if (np.isfinite(snr) and snr > 0 and np.isfinite(ctx["snr_exp"]) and ctx["snr_exp"] > 0) else None,
               free_fit=bool(has_free), width=round(f["width"], 2) if "width" in f else None, width_err=round(inj["width"], 2) if inj.get("width") else None,
               _ends=[[float(e[0][0]), float(e[1][0])] for e in ends], _ridge=ridge, _point=float(f["flux"] / (2 * math.pi * sig ** 2)),
               _clear_arcsec=float((2 * sig + 2.0) * scale))
    for k_ in ("band", "band_mag", "band_mag_err", "rms_mag", "inst_mag", "mag_method", "mag_calibration", "mag_calibration_stars", "mag_stars_set_aside", "mag_note"):
        res.pop(k_, None)
    if "det" in ctx:
        res.update(safe_trail_magnitude(ctx, f["flux"], inj["flux"], flux_one_source))
    if has_free:
        res.update(L_free_arcsec=round(f["free_L"] * scale, 1), L_err=round(inj["L"] * scale, 1) if inj.get("L") else None,
                   angle_diff_deg=round(math.degrees((f["free_theta"] - A["theta"] + math.pi / 2) % math.pi - math.pi / 2), 1),
                   angle_err_deg=round(math.degrees(inj["angle"]), 1) if inj.get("angle") else None)
    return True


def other_dates(name, p, out, rel1=None):
    """the trail's place on plates of other dates, each cutout centered on the trail, every catalog star taken out.
    Two questions per plate. Which star-like sources have their own peak in the strip (the trail, STRIP_END star widths
    past each end, STRIP_SIDE to each side)? They are listed in 'sources' with their place, S/N and height as a share of
    the trail's ridge on the POSS-I plate, judged through both plates' own star lines (rel1 is the POSS-I plate's). And,
    with those taken out too, is there a trail-shaped excess at the trail's middle (limit: 3, and what 99.7% of that
    plate's other places stay under)? A plate is a test only if it is deep enough to show, at 4 sigma, a point source
    with DEPTH_POINT of the candidate's light (depth_over_point); how faint a source on the trail it can show, as a
    share of the ridge, is recorded (depth_over_ridge)."""
    from astropy.io import fits
    rows = []; seen = set()
    ra, dec = p["ra_chord_middle"], p["dec_chord_middle"]
    for sv in OTHER_SURVEYS:
        path = os.path.join(out, "other_%s_%s.fits" % (name, sv))
        try:
            if os.path.exists(path + ".none"):
                continue
            hdu = fits.open(path)[0] if os.path.exists(path) else pc.fetch_dss(sv, ra, dec, 10.0, path=path)
            if hdu is None:
                open(path + ".none", "w").write("the archive has no %s plate here\n" % sv)
                continue
            h = hdu.header; img = hdu.data.astype(float)
            cinfo = pc.comparison_info(h)
            if cinfo["plate"] in seen:
                continue
            seen.add(cinfo["plate"])
            gf = os.path.join(out, "other_%s_gaia.npy" % name)
            if os.path.exists(gf):
                gcat = np.load(gf)
            else:
                gcat = pc.gaia_cone(ra, dec, 0.14); np.save(gf, gcat)
            row = dict(survey=sv, plate=cinfo["plate"], date=cinfo["mid"].isoformat()[:10])
            det, noise, sig = pc.detect(img, 4.0)
            gep = pc.gaia_at_epoch(gcat, pc.decyear(cinfo["mid"]))
            fit = pc.fit_astrometry(det, h, gep, ra, dec)
            if fit is None:
                rows.append(dict(row, status="astrometry failed")); continue
            if fit.get("crowded"):     # audit 5, M1: not used as a test
                rows.append(dict(row, status="plate solved with the crowded-field rule; not used")); continue
            sc_o = math.sqrt(abs(fit["cx"][1] * fit["cy"][2] - fit["cx"][2] * fit["cy"][1]))
            (xa, ya), (xb, yb) = [pc.invert_astrometry(fit, h, e[0], e[1]) for e in p["_ends"]]
            xa -= 1.0; ya -= 1.0; xb -= 1.0; yb -= 1.0
            L = math.hypot(xb - xa, yb - ya); th = math.atan2(yb - ya, xb - xa)
            mx, my = (xa + xb) / 2, (ya + yb) / 2
            rr = pc.residual_image(img); ny, nx = rr.shape
            stars = []
            for k in range(len(gep)):
                gx, gy = pc.invert_astrometry(fit, h, gep[k, 0], gep[k, 1])
                if 0 <= gx - 1 < nx and 0 <= gy - 1 < ny:
                    stars.append((gx - 1.0, gy - 1.0, float(gep[k, 2])))
            clean, mask, rel_o = remove_stars(rr, stars, sig, noise, cap=False, mask_g=rel1[2] if rel1 is not None and len(rel1) > 2 else None)
            P, pcov, pflux = filter_maps(clean, ~mask, 0.01, 0.0, sig)
            xi, yi = int(round(mx)), int(round(my))
            yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
            cth, sth = math.cos(th), math.sin(th)
            ext = max(STRIP_END * p["fwhm_arcsec"], p.get("_clear_arcsec", 0.0)) / sc_o; side = max(p.get("_clear_arcsec", p["fwhm_arcsec"]) / sc_o, 2.0)
            t_al = (xx - mx) * cth + (yy - my) * sth; t_ac = -(xx - mx) * sth + (yy - my) * cth
            strip = (np.abs(t_al) <= L / 2 + ext) & (np.abs(t_ac) <= side)
            usable = strip & (P != 0.0) & (pcov >= MIN_COVERAGE)
            known = np.zeros(rr.shape, bool)       # the places of the catalog stars just taken out: what is left there is the star's, not a new source
            for gx, gy, _ in stars:
                if abs((gx - mx) * cth + (gy - my) * sth) <= L / 2 + ext + 3 * sig + 2 and abs(-(gx - mx) * sth + (gy - my) * cth) <= side + 3 * sig + 2:
                    known |= (xx - gx) ** 2 + (yy - gy) ** 2 <= (1.5 * sig + 1.0) ** 2
            tops = usable & ~known & (P == ndimage.maximum_filter(P, size=2 * int(round(sig)) + 3))     # sources whose own peak lies in the strip
            fits_ = {}
            clean2 = clean.copy()      # the point sources in the strip taken out too: the trail-shaped test asks about what is left
            for y_, x_ in zip(*np.nonzero(tops & (P >= SRC_SNR_TWO))):
                pf = pc.psf_fit(clean, float(x_), float(y_), sig)
                fits_[(int(y_), int(x_))] = pf
                if pf is not None:
                    m_ = int(4 * sig) + 2
                    xa_, xb_, ya_, yb_ = max(0, int(pf[0]) - m_), min(nx, int(pf[0]) + m_ + 1), max(0, int(pf[1]) - m_), min(ny, int(pf[1]) + m_ + 1)
                    clean2[ya_:yb_, xa_:xb_] -= pf[4] * np.exp(-((xx[ya_:yb_, xa_:xb_] - pf[0]) ** 2 + (yy[ya_:yb_, xa_:xb_] - pf[1]) ** 2) / (2 * sig ** 2))
            S, cover, _ = filter_maps(clean2, ~mask, L, th, sig)
            if not (0 <= yi < ny and 0 <= xi < nx) or strip.sum() == 0:
                rows.append(dict(row, status="the trail's place is off this cutout")); continue
            row["trail_tested"] = round(float(cover[yi, xi]), 2)                          # shares outside star masks: of the trail's shape,
            row["strip_tested"] = round(float((usable & ~known).sum()) / float(strip.sum()), 2)     # and of the strip searched for point sources
            # (the pixels at catalog stars' places are not searched for new sources, so they do not count as tested: audit 5, M5)
            if S[yi, xi] == 0.0 or cover[yi, xi] < OTHER_MIN_COVER or row["strip_tested"] < OTHER_MIN_COVER:
                rows.append(dict(row, status="only %.2f of the trail's shape and %.2f of the strip lie outside star masks and on the cutout (%.1f of each needed)" % (
                    cover[yi, xi], row["strip_tested"], OTHER_MIN_COVER))); continue
            share = min(1.0, float(cover[yi, xi]))
            away = (np.abs(t_al) > L / 2 + ext + 4 * sig) | (np.abs(t_ac) > side + 4 * sig)
            ref = S[(S != 0.0) & (cover >= 0.9) & away]
            thr = max(3.0, float(np.percentile(ref, 99.7))) if ref.size > 500 else 3.0
            row.update(status="ok", snr=round(float(S[yi, xi]), 1), limit=round(thr, 1), trail_there=bool(S[yi, xi] >= thr))
            amp = pflux / (2 * math.pi * sig ** 2)
            amp_noise = robust_sd(amp[(P != 0.0) & (pcov >= 0.9) & away])
            j = int(np.argmax(np.where(tops, P, -np.inf))) if tops.any() else int(np.argmax(np.where(usable, P, -np.inf)))
            jy, jx = divmod(j, nx)
            row.update(point_snr=round(float(P[jy, jx]), 1), point_at=[round(float(t_al[jy, jx]) * sc_o, 1), round(float(t_ac[jy, jx]) * sc_o, 1)])
            if rel1 is not None and rel1[0] is not None and rel_o[0] is not None and p.get("_ridge"):
                to1 = lambda a_: 10 ** np.polyval(rel1[0], (np.log10(max(a_, 1e-9)) - rel_o[0][1]) / rel_o[0][0])  # noqa: E731  (an amplitude here -> the same star's on the POSS-I plate)
                sig4 = tops & (P >= 4.0)
                ratio = max([to1(float(a_)) / p["_ridge"] for a_ in amp[sig4]], default=0.0)
                depth = to1(4.0 * amp_noise) / p["_ridge"]
                depth_pt = to1(4.0 * amp_noise) / p["_point"] if p.get("_point") else float("inf")
                row.update(source_over_ridge=round(float(ratio), 2), depth_over_ridge=round(float(depth), 2), source_there=bool(ratio >= BLEND_RATIO),
                           depth_over_point=round(float(depth_pt), 2), depth_needed=round(DEPTH_POINT * math.sqrt(share), 2), counts=bool(depth_pt <= DEPTH_POINT * math.sqrt(share)))
            else:   # no star line on one of the plates: any 5-sigma source in the strip counts, and only the deeper surveys are a test
                row.update(source_over_ridge=None, depth_over_ridge=None, source_there=bool(tops.any() and P[jy, jx] >= 5.0), counts=sv.startswith("poss2") and share >= OTHER_FULL_COVER)
            srcs = []
            ys_, xs_ = np.nonzero(tops & (P >= SRC_SNR_TWO))
            for y_, x_ in zip(ys_, xs_):
                pf = fits_.get((int(y_), int(x_)))
                px_, py_ = (pf[0], pf[1]) if pf is not None else (float(x_), float(y_))
                a_, d_ = pc.apply_astrometry(fit, np.array([px_ + 1.0]), np.array([py_ + 1.0]))
                rt = None
                if rel1 is not None and rel1[0] is not None and rel_o[0] is not None and p.get("_ridge"):
                    rt = round(float(to1(float(amp[y_, x_])) / p["_ridge"]), 2)
                srcs.append(dict(ra=float(a_[0]), dec=float(d_[0]), snr=round(float(P[y_, x_]), 1), ratio=rt,
                                 at=[round(float(t_al[y_, x_]) * sc_o, 1), round(float(t_ac[y_, x_]) * sc_o, 1)]))
            row["sources"] = srcs
            row["there"] = bool(row["trail_there"] or row["source_there"])
            rows.append(row)
        except Exception as e:  # noqa
            rows.append(dict(survey=sv, status="failed: %s" % str(e)[:100]))
    return rows


def fixed_sources(od):
    """what the plates of other dates show at the trail -> (plates with a trail-shaped excess at its middle: two or more,
    or one that no other plate contradicts, a plate that would show it at 8 sigma and shows under 4 and under half that;
    the point sources on it). A point source counts when it would stand BLEND_RATIO of the ridge or more on the POSS-I plate and
    is seen at S/N SRC_SNR_ONE on one plate or SRC_SNR_TWO on two (the same place within MERGE_ARCSEC). Returns the
    merged sources, each with its place (S/N-weighted), its largest S/N, the plates and the median ratio."""
    ok = [o for o in od if o.get("status") == "ok"]
    at_place = [o for o in ok if o.get("trail_there")]
    if len(at_place) == 1 and len(ok) >= 2:   # one plate of several: a flaw or a star's remains, unless no other plate could show it
        a_ = at_place[0]
        share = (a_.get("snr") or 0.0) / 4.0 * (a_.get("depth_over_point") or 0.0)     # its light as a share of the candidate's
        expect = lambda o: 4.0 * share / o["depth_over_point"]  # noqa: E731  (the S/N plate o would show it at)
        if any(o is not a_ and o.get("survey") not in OTHER_BANDS and isinstance(o.get("depth_over_point"), (int, float)) and o["depth_over_point"] > 0 and expect(o) >= 8.0
               and isinstance(o.get("snr"), (int, float)) and o["snr"] < min(4.0, 0.5 * expect(o)) for o in ok):
            at_place = []
    pts = []
    for o in ok:
        for s_ in o.get("sources", []):
            if (s_["ratio"] is None and s_["snr"] >= 5.0) or (s_["ratio"] is not None and s_["ratio"] >= BLEND_RATIO):
                pts.append(dict(s_, plate=o["plate"]))
    groups = []
    for q in sorted(pts, key=lambda v: -v["snr"]):
        for g_ in groups:
            cd = math.cos(math.radians(g_[0]["dec"]))
            if math.hypot(dra_deg(q["ra"], g_[0]["ra"]) * cd, q["dec"] - g_[0]["dec"]) * 3600.0 <= MERGE_ARCSEC:
                g_.append(q); break
        else:
            groups.append([q])
    out = []
    for g_ in groups:
        plates = sorted(set(q["plate"] for q in g_))
        best = max(q["snr"] for q in g_)
        rts = [q["ratio"] for q in g_ if q["ratio"] is not None]
        if len(plates) == 1 and rts:     # one plate only: the plates that would show it at 8 sigma or more must show it too
            if any(o["plate"] not in plates and isinstance(o.get("depth_over_ridge"), (int, float)) and o["depth_over_ridge"] <= 0.5 * max(rts) for o in ok):
                continue
        if best >= SRC_SNR_ONE or (len(plates) >= 2 and sorted((q["snr"] for q in g_), reverse=True)[1] >= SRC_SNR_TWO):
            w = np.array([q["snr"] for q in g_])
            rts = [q["ratio"] for q in g_ if q["ratio"] is not None]
            ras = [q["ra"] for q in g_]
            ra_ = float(np.average(ras, weights=w))
            if max(ras) - min(ras) > 180.0:      # sightings on both sides of RA 0h: average the differences
                ra_ = (g_[0]["ra"] + float(np.average([dra_deg(v, g_[0]["ra"]) for v in ras], weights=w))) % 360.0
            out.append(dict(ra=ra_, dec=float(np.average([q["dec"] for q in g_], weights=w)),
                            snr=best, plates=plates, ratio=round(float(np.median(rts)), 2) if rts else None, at=g_[0]["at"]))
    return at_place, out


def known_objects_wide(site, jd_ut, ra, dec, radius_arcsec):
    """SkyBoT's answer for the cone, plus the objects inside the cone that it lists only when asked with a cone of
    SKYBOT_WIDE_ARCSEC. Asked with a small cone, SkyBoT leaves out some near-Earth objects: (439898) 2000 TG2 and (500094)
    2012 BC20 on their 1950s plates are missing at 420" and 900", and listed 10-12" from JPL's place at 1,800" and more
    (the cause is not speed alone: (436761) at 304"/h is listed at 900"). Its servers' answers also differ now and then by
    a few faint objects, so nothing from either answer is dropped: an entry of the wide answer is left out only when it
    lies outside the cone, or when it shares a name with an entry of the cone's own answer and lies within
    SKYBOT_SAME_ARCSEC of it. No cone makes the list complete for near-Earth objects
    ((2024 AJ3) is not listed even within 4 degrees). Entries added from the wide answer carry skybot_wide_only=True,
    and a position error of at least SKYBOT_WIDE_ERR (SkyBoT's own in err_skybot)."""
    own = pc.known_objects(site, jd_ut, ra, dec, radius_arcsec)
    if radius_arcsec >= SKYBOT_WIDE_ARCSEC:
        return own
    wide = pc.known_objects(site, jd_ut, ra, dec, SKYBOT_WIDE_ARCSEC)
    out = list(own)
    for k in wide:
        if math.hypot(k["xi"], k["eta"]) > radius_arcsec:
            continue
        # one object under two labels ('749392 2014 HE234' on one server, '2014 HE234' on another) is one entry; a
        # shared name alone is not enough ('9134 Encke' and the comet 'P/Encke' share one), the place must agree too
        # (and a comet under one label in both answers: name_keys keeps 'P/Encke' whole, _is_target strips the 'P/')
        keys = pc.name_keys([k.get("label") or "", k.get("name") or "", str(k.get("num") or "")])
        lab = str(k.get("label") or "").strip()
        if any(((lab and lab == str(j.get("label") or "").strip()) or ((keys[0] or keys[1]) and pc._is_target(j, keys)))
               and math.hypot(k["xi"] - j["xi"], k["eta"] - j["eta"]) <= SKYBOT_SAME_ARCSEC for j in own):
            continue
        e = k.get("err")
        floor = max(float(e), SKYBOT_WIDE_ERR) if isinstance(e, (int, float)) and np.isfinite(e) else e   # an unknown error stays unknown (counts as large)
        out.append(dict(k, skybot_wide_only=True, err_skybot=e, err=floor))
    return out


def known_near(p, ctx):
    """known asteroids and comets near the trail at mid-exposure (SkyBoT, see known_objects_wide), other than the object
    itself. One could be what was measured when it is bright enough for the plate and its path during the exposure comes
    within KNOWN_NEAR of the trail (plus 3 times its position error, where that error is small enough to mean something)."""
    info = ctx["info"]
    kn = known_objects_wide(info["site"], pc.jd_from_datetime(info["mid"]), p["ra_chord_middle"], p["dec_chord_middle"], 900.0)
    keys = pc.name_keys([p.get("target", "")])
    u, half = ctx["u"], p["L_pred_arcsec"] / 2.0
    pts = [(t * u[0], t * u[1]) for t in np.linspace(-half, half, 11)]
    out = []
    for k in kn:
        if pc._is_target(k, keys):
            continue
        dist = min(pc._trail_distance(x, y, k, info["exp_min"]) for x, y in pts)
        # the error counts up to KNOWN_MAX_ERR, and an unknown one as that much, so a larger error never shrinks the
        # reach (audit 4, m2; before, an object with an error over 100" counted only within KNOWN_NEAR)
        err = k.get("err") if isinstance(k.get("err"), (int, float)) and np.isfinite(k.get("err")) else KNOWN_MAX_ERR
        v = k.get("V") if isinstance(k.get("V"), (int, float)) and np.isfinite(k.get("V")) else None
        near = dist <= KNOWN_NEAR + 3 * min(err, KNOWN_MAX_ERR)
        if near or dist <= 300.0:
            out.append(dict(name=k.get("label") or k.get("name") or str(k.get("num")), dist=round(dist, 1), V=v, err=k.get("err"),
                            could_be_it=bool(near and (v is None or v <= KNOWN_MAX_V))))
    return out


def shape_checks(p):
    """is the image that of one moving point of the predicted motion and brightness? -> (failures, notes)"""
    num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    fails, notes = [], []
    Lp = p.get("L_pred_arcsec")
    have = p.get("free_fit") and all(num(p.get(k)) for k in ("L_free_arcsec", "angle_diff_deg", "L_err", "angle_err_deg")) and num(Lp)
    if have and p["L_err"] <= 0.2 * Lp and p["angle_err_deg"] <= 10.0 and not p.get("end_masked"):
        if abs(p["L_free_arcsec"] - Lp) > 3 * max(p["L_err"], 0.05 * Lp):
            fails.append("length %.1f\" against %.1f\" predicted (+/- %.1f)" % (p["L_free_arcsec"], Lp, p["L_err"]))
        if abs(p["angle_diff_deg"]) > 3 * max(p["angle_err_deg"], 1.0):
            fails.append("direction %+.1f deg from the predicted one (+/- %.1f)" % (p["angle_diff_deg"], p["angle_err_deg"]))
        notes.append("length %.1f\" against %.1f\" (+/- %.1f), direction %+.1f deg (+/- %.1f)" % (p["L_free_arcsec"], Lp, p["L_err"], p["angle_diff_deg"], p["angle_err_deg"]))
    elif p.get("trail_long_enough") and not have:
        fails.append("length and direction could not be measured on a trail of 3 star widths or more")
    else:
        # a test without full power (a short or faint trail, or an end in a saturated star's halo): bounds that no image
        # of the predicted trail should break, and the 3-sigma tests with the errors there are (the length's not when an end is hidden)
        if have and not p.get("end_masked") and abs(p["L_free_arcsec"] - Lp) > 3 * max(p["L_err"], 0.05 * Lp):
            fails.append("length %.1f\" against %.1f\" predicted (+/- %.1f)" % (p["L_free_arcsec"], Lp, p["L_err"]))
        if have and abs(p["angle_diff_deg"]) > 3 * max(p["angle_err_deg"], 1.0):
            fails.append("direction %+.1f deg from the predicted one (+/- %.1f)" % (p["angle_diff_deg"], p["angle_err_deg"]))
        fw = p.get("fwhm_arcsec") if num(p.get("fwhm_arcsec")) else 4.0
        if p.get("free_fit") and num(p.get("L_free_arcsec")) and num(Lp) and abs(p["L_free_arcsec"] - Lp) > max(0.5 * Lp, fw):
            fails.append("length %.1f\" against %.1f\" predicted, beyond what a short trail allows" % (p["L_free_arcsec"], Lp))
        if p.get("free_fit") and num(p.get("angle_diff_deg")) and num(Lp) and Lp >= 2 * fw and abs(p["angle_diff_deg"]) > 30.0:
            fails.append("direction %+.1f deg from the predicted one" % p["angle_diff_deg"])
        notes.append("length and direction %s (%s\" against %s\" +/- %s, %s deg +/- %s)" % (
            "with an end in a saturated star's halo" if p.get("end_masked") else "too uncertain to test closely",
            p.get("L_free_arcsec"), Lp, p.get("L_err"), p.get("angle_diff_deg"), p.get("angle_err_deg")))
    if num(p.get("width")) and num(p.get("width_err")):
        if abs(p["width"] - 1.0) > 3 * max(p["width_err"], WIDTH_FLOOR):
            fails.append("width %.2f of the stars' (+/- %.2f)" % (p["width"], p["width_err"]))
        notes.append("width %.2f of the stars' (+/- %.2f)" % (p["width"], p["width_err"]))
    else:
        fails.append("the width could not be measured")
    if p.get("uneven_beyond_cap"):
        e = p.get("err_parts", {})
        fails.append("brightness along the trail too uneven for one moving point (shift %s\", most allowed %s\")" % (e.get("uneven_seen"), e.get("uneven_cap")))
    if num(p.get("mag_minus_expected")):
        if abs(p["mag_minus_expected"]) > MAG_TOL:
            fails.append("brightness %+.1f mag from the expected one" % p["mag_minus_expected"])
        notes.append("brightness %+.1f mag from the expected one" % p["mag_minus_expected"])
    else:
        fails.append("no brightness to compare with the prediction")
    return fails, notes


def quality_checks(p):
    """is it a measurement at all? -> failures"""
    num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    fails = []
    if not num(p.get("snr")) or p["snr"] < MIN_SNR:
        fails.append("S/N %s under %.0f" % (p.get("snr"), MIN_SNR))
    if not num(p.get("sig_along")) or p["sig_along"] > MAX_SIG_ALONG:
        fails.append("along error %s\" over %.1f\"" % (p.get("sig_along"), MAX_SIG_ALONG))
    if not num(p.get("sig_across")) or p["sig_across"] > MAX_SIG_ACROSS:
        fails.append("across error %s\" over %.1f\"" % (p.get("sig_across"), MAX_SIG_ACROSS))
    return fails


def reportable_reasons(p, sn):
    """why a measured plate may not be sent (empty: it may): its flags, its shape and quality, its agreement with the
    prediction, the other dates, and the same-night test (a plate without a measured partner is never sent alone)"""
    num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    why = []
    if p.get("flag"):
        why.append(p["flag"])
    if p.get("astrometry_crowded"):
        why.append("plate solved with the crowded-field rule, not yet tested on a known answer")
    if pc.ref_star_reason(p.get("n_ref")):     # audit 5, m4
        why.append(pc.ref_star_reason(p["n_ref"]))
    nc = p.get("null_control")
    if isinstance(p.get("peak_snr"), (int, float)) and p["peak_snr"] < NULL_SNR_MAX and not p.get("astrometry_crowded"):
        if not isinstance(nc, dict) or "error" in nc:
            why.append("the null control did not run (%s)" % ((nc or {}).get("error") if isinstance(nc, dict) else "missing"))
        elif nc["places"] < NULL_MIN_PLACES:
            why.append("the null control found only %d places on the cutout (%d needed)" % (nc["places"], NULL_MIN_PLACES))
        elif nc["hits"]:
            why.append("noise can match the trail: %d of %d places with no asteroid have a peak as high (S/N %.1f) within the 3-sigma box" % (nc["hits"], nc["places"], nc["peak_snr"]))
    why += (p.get("checks") or {}).get("shape", []) + (p.get("checks") or {}).get("quality", [])
    if not all(num(p.get(k)) for k in ("along", "across", "tot_along", "tot_across")):
        why.append("no position or no error")
    elif abs(p["along"]) > 3 * p["tot_along"] or abs(p["across"]) > 3 * p["tot_across"]:
        why.append("%.1f sigma along and %.1f across from the prediction" % (abs(p["along"]) / p["tot_along"], abs(p["across"]) / p["tot_across"]))
    od_failed = [o for o in p.get("other_dates", []) if str(o.get("status", "")).startswith("failed")]
    if od_failed:   # an archive or reading failure, not a missing plate: the check did not run on that plate
        why.append("a plate of another date could not be read (%s): run again, or remove its stored file first"
                   % ", ".join(str(o.get("survey")) for o in od_failed))
    od_unused = [o for o in p.get("other_dates", []) if str(o.get("status", "")) == "astrometry failed"
                 or str(o.get("status", "")).startswith("plate solved with the crowded-field rule")]
    if od_unused:   # the archive holds the plate but it could not be solved, so it tested nothing (rc5 review, major)
        why.append("a plate of another date could not be used (%s)"
                   % ", ".join("%s: %s" % (o.get("survey"), "no plate solution" if o.get("status") == "astrometry failed"
                                         else "solved only with the crowded-field rule") for o in od_unused))
    od = [o for o in p.get("other_dates", []) if o.get("status") == "ok"]
    if fixed_sources(od)[0]:
        why.append("a fixed source at the trail's place on other dates")
    cnt = [o for o in od if o.get("counts") and o.get("survey") not in OTHER_BANDS]
    if not cnt:
        why.append("no red or blue plate of another date deep enough to tell")
    elif not any(min(o.get("trail_tested") or 0.0, o.get("strip_tested") or 0.0) >= OTHER_FULL_COVER for o in cnt):
        why.append("no plate of another date tests %.1f of the trail's shape and of its strip (the rest lies under star masks)" % OTHER_FULL_COVER)
    if p.get("end_masked"):
        why.append("an end of the trail lies in a saturated star's halo or off the cutout")
    if p.get("saturated_near"):
        why.append("a saturated star's halo lies within 4 star sigmas of the trail")
    if p.get("star_error_missing"):
        why.append("the error from a star beside the trail could not be estimated")
    if p.get("refit_fallback"):
        why.append("the sources fitted with the trail did not settle (%s)" % p.get("refit"))
    # how faint a source on the trail the red and blue plates of other dates can show at the S/N a one-plate source needs
    reach = [o["depth_over_ridge"] * SRC_SNR_ONE / 4.0 for o in od if num(o.get("depth_over_ridge")) and o.get("survey") not in OTHER_BANDS]
    if not reach:
        why.append("no red or blue plate of another date shows how faint a source on the trail could be")
    elif min(reach) > BLEND_REACH:
        why.append("plates of other dates show sources on the trail only down to %.2f of its ridge" % min(reach))
    if not sn or not num(sn.get("chi2")):
        why.append("no same-night partner")
    elif sn["chi2"] > sn.get("limit", CHI2_3SIGMA_2D):
        why.append("the same-night test fails (chi-square %.1f)" % sn["chi2"])
    return why


def palomar_nights(*mids):
    """the Palomar nights (local noon to noon, as the report's writer counts them) of the given mid-exposures"""
    start = mpc_report.NIGHT_START_UT_H["261"]
    return set((dt.datetime.fromisoformat(str(m)[:26]) - dt.timedelta(hours=start)).date() for m in mids)


def add_flag(p, text):
    text = text.replace("; ", ", ")      # "; " separates flags
    p["flag"] = (p.get("flag", "") + "; " if p.get("flag") else "") + text
    p["reportable"] = False


def run(desig, cmd, ra, dec, out):
    pc.check_tables()   # the plate dates and clocks come from the shipped tables: missing or changed, nothing is run
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(2026)
    res = dict(designation=desig, horizons_command=cmd, tool_version=pc.VERSION, rules=pc.RULES, plates={})
    gaia0 = dict(pc.GAIA_ANSWERS)
    ctxs = {}
    for sv in ("poss1_red", "poss1_blue"):
        try:
            p, ctx = measure(sv, cmd, ra, dec, out)
        except Exception as e:  # noqa
            p, ctx = dict(survey=sv, status="error: %s" % str(e)[:200]), None
        res["plates"][sv] = p; ctxs[sv] = ctx
    for sv, p in res["plates"].items():
        ctx = ctxs[sv]
        if ctx is None or p["status"] != "started":
            continue
        for _ in range(4):      # a candidate that is a fixed source is set aside and the next one taken; a trail with one on it is fitted with it
            try:
                if not finalize(p, ctx, rng) or p["status"] != "ok":
                    break
                p["other_dates"] = other_dates(sv, p, out, rel1=ctx["A"]["rel"])
                at_place, blends = fixed_sources(p["other_dates"])
                why = None
                if at_place:
                    why, on = "a fixed source at the trail's place", ["%s %s" % (o["plate"], o["date"]) for o in at_place]
                elif blends:
                    first = dict(peak_rank=p["peak_rank"], peak_snr=p["peak_snr"], along=p.get("along"), across=p.get("across"))
                    finalize(p, ctx, rng, cand=ctx["last"], extra=[(b_["ra"], b_["dec"]) for b_ in blends])
                    p["blend"] = dict(p.get("blend", {}), sources=blends)
                    kept = p["blend"].get("flux_kept", 0.0)
                    own = p.get("snr") if isinstance(p.get("snr"), (int, float)) else 0.0
                    faint = isinstance(p.get("mag_minus_expected"), (int, float)) and p["mag_minus_expected"] > MAG_TOL
                    if p["status"] != "ok" or own < MIN_SNR or faint:
                        why = "its light is a fixed source's (once the source is fitted: S/N %.1f, %s mag from the expected brightness)" % (own, p.get("mag_minus_expected"))
                        on = sorted(set(q for b_ in blends for q in b_["plates"]))
                        p.update(first)
                    else:
                        add_flag(p, "%s (%d, as high as %s of the ridge, the position moved %s\" along and %s\" across when it was fitted)" % (
                            BLEND_FLAG, len(blends), "/".join(str(b_["ratio"]) for b_ in blends), p["blend"]["shift"][0], p["blend"]["shift"][1]))
                if why is None:
                    break
            except Exception as e:  # noqa
                p["status"] = "error: %s" % str(e)[:200]; break
            p.setdefault("set_aside", []).append(dict(rank=p["peak_rank"], peak_snr=p["peak_snr"], along=p.get("along"), across=p.get("across"), why=why, on=on,
                                                      other_dates=p["other_dates"], blend=p.get("blend")))
            p.pop("blend", None)
            p["status"] = "%s: seen on %s" % (why, ", ".join(on))
        if p["status"] == "ok":
            if math.hypot(*p["mid_minus_chord"]) > CURVE_LIMIT:
                add_flag(p, "curved path: the mid-exposure place is %.2f\" from the chord's middle" % math.hypot(*p["mid_minus_chord"]))
            try:
                p["known_objects_near"] = known_near(p, ctx)
                if any(k["could_be_it"] for k in p["known_objects_near"]):
                    add_flag(p, "another known object near the trail: %s" % ", ".join(k["name"] for k in p["known_objects_near"] if k["could_be_it"]))
            except Exception as e:  # noqa
                add_flag(p, "known-object check failed (%s)" % str(e)[:80])
            p["checks"] = dict(shape=shape_checks(p)[0], quality=quality_checks(p))
            if isinstance(p.get("peak_snr"), (int, float)) and p["peak_snr"] < NULL_SNR_MAX and not p.get("astrometry_crowded"):
                try:
                    p["null_control"] = null_control(p, ctx)
                except Exception as e:  # noqa
                    p["null_control"] = dict(error=str(e)[:200])
        else:
            for k in POS_KEYS:      # no position is left in a result that is not a measurement
                p.pop(k, None)
            p["reportable"] = False
        print(sv, p.get("status"), flush=True)
    r, b = res["plates"]["poss1_red"], res["plates"]["poss1_blue"]
    if r.get("status") == "ok" and b.get("status") == "ok":
        cd = math.cos(math.radians(r["dec_chord_middle"]))
        moved = np.array(step_arcsec(b, r, cd))
        mr, mb = ctxs["poss1_red"]["mid"], ctxs["poss1_blue"]["mid"]
        pred = np.array(step_arcsec(mb, mr, cd))
        C = np.array(r["cov"]) + np.array(b["cov"])
        dd = moved - pred
        res["same_night"] = dict(moved=[round(float(v), 2) for v in moved], predicted=[round(float(v), 2) for v in pred], difference=round(float(np.hypot(*dd)), 2),
                                 chi2=round(float(dd @ np.linalg.solve(C, dd)), 2), limit=CHI2_3SIGMA_2D)
    # the designation must name the object the Horizons command found (audit 4, M3)
    try:
        pc.require_target_names(desig, cmd, [p.get("target", "") for p in res["plates"].values()])
    except Exception as e:  # noqa
        res["name_check"] = str(e)[:300]
        for p in res["plates"].values():
            add_flag(p, "names: %s" % str(e)[:200])
    # the two plates must be of one Palomar night, as the report's writer groups them (audit 4, m4)
    if r.get("mid") and b.get("mid"):
        nights = palomar_nights(r["mid"], b["mid"])
        if len(nights) > 1:
            for p in (r, b):
                add_flag(p, "the red and blue plates are not of one night (%s)" % ", ".join(sorted(str(n_) for n_ in nights)))
    for p in res["plates"].values():
        if p.get("status") == "ok":
            p["not_reportable_because"] = reportable_reasons(p, res.get("same_night"))
            p["reportable"] = bool(p.get("reportable")) and not p["not_reportable_because"]
        else:
            p["not_reportable_because"] = ["not measured: %s" % p.get("status")]
            p["reportable"] = False
    own = {sv: res["plates"].get(sv, {}).get("reportable") is True for sv in ("poss1_red", "poss1_blue")}
    for sv, other in (("poss1_red", "poss1_blue"), ("poss1_blue", "poss1_red")):     # positions go out as a pair or not at all
        p = res["plates"].get(sv, {})
        if p.get("status") == "ok" and not own[other]:
            p["not_reportable_because"] = p.get("not_reportable_because", []) + ["the %s plate is not reportable" % other[6:]]
            p["reportable"] = False
    for p in res["plates"].values():
        for k in ("cov", "_ends", "_ridge"):
            p.pop(k, None)
    res["gaia_answers"] = pc.gaia_answers_since(gaia0)     # which server gave the Gaia tables fetched in this run
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(pc.json_clean(res), f, indent=1)
    return res


SOFT_FLAGS = (SOUTH_FLAG, BLEND_FLAG)     # flags that make a plate not reportable but do not fail a known answer
OTHER_BANDS = ("poss2ukstu_ir",)          # plates of another date in a band too far from the POSS-I plates' to count alone


def score_result(res, mode="both", say=print, detail=False):
    """the known-answer criteria, applied mechanically; every missing piece is a stated failure, never an exception.
    mode: 'both' (red and blue judged), 'blue' (blue judged, red recorded), 'red-if-found' (blue judged; red judged
    too, with the same-night test, when a red trail was found: S/N and errors good enough, within 5 sigma of the
    prediction). Returns True for a pass (with detail: (pass, the red and blue pair reportable))."""
    say("%s, tool %s%s" % (res.get("designation"), res.get("tool_version"), {"blue": "  (blue plate decides; red recorded)", "red-if-found": "  (blue plate decides; red judged if found)"}.get(mode, "")))
    verdicts, found, unrep = {}, {}, {}
    num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    for sv in ("poss1_red", "poss1_blue"):
        p = res.get("plates", {}).get(sv, {})
        say("\n%s %s %s  mid %s  exp %s min  V %s  rate %s\"/h  [%s]" % (sv, p.get("plate"), p.get("label"), p.get("mid"), p.get("exp_min"), p.get("V"), p.get("rate"), p.get("time_note", "")))
        ok = True
        flag = p.get("flag") or ""
        other = [t for t in flag.split("; ") if t and not t.startswith(SOFT_FLAGS)]
        if p.get("reportable") not in (True, False):
            say("  C1 plate, times and field: FAIL (the result does not say whether the plate is reportable)"); ok = False
        elif other:
            say("  C1 plate, times and field: FAIL (%s)" % flag); ok = False
        elif flag:
            say("  C1 plate, times and field: pass (%s)" % flag)
        else:
            say("  C1 plate, times and field: pass")
        for fs in p.get("set_aside", []):
            say("     set aside: peak %d (S/N %s) at %s\" along, %s\" across: %s, seen on %s" % (fs["rank"] + 1, fs["peak_snr"], fs.get("along"), fs.get("across"), fs["why"], ", ".join(fs["on"])))
        found[sv] = False
        if p.get("status") != "ok":
            say("  C2 found: FAIL (%s); filter value at the predicted place %s, usable share there %s" % (p.get("status"), p.get("filter_snr_at_prediction"), p.get("usable_share_at_prediction")))
            verdicts[sv] = False; unrep[sv] = "not measured"; continue
        need = ("along", "across", "tot_along", "tot_across", "sig_along", "sig_across")
        if not all(num(p.get(k)) for k in need):
            say("  C2/C3: FAIL (no position or no error estimate)"); verdicts[sv] = False; unrep[sv] = "not measured"; continue
        qf = quality_checks(p)
        c3 = abs(p["along"]) <= 3 * p["tot_along"] and abs(p["across"]) <= 3 * p["tot_across"] and not qf
        found[sv] = abs(p["along"]) <= 5 * p["tot_along"] and abs(p["across"]) <= 5 * p["tot_across"] and not qf
        say("  C2 found: peak %d of %d by height (%.1f), chosen for its agreement with the prediction: %s" % (p.get("peak_rank", 0) + 1, p.get("n_peaks", 0), p.get("peak_snr", float("nan")), "pass" if c3 else "FAIL"))
        say("  C3 position: along %+.2f\" (3 sigma %.2f), across %+.2f\" (3 sigma %.2f); fit errors %.2f\" / %.2f\" %s; S/N %s%s: %s" % (p["along"], 3 * p["tot_along"], p["across"], 3 * p["tot_across"],
            p["sig_along"], p["sig_across"], p.get("err_parts"), p.get("snr"), ("; " + "; ".join(qf)) if qf else "", "pass" if c3 else "FAIL"))
        ok = ok and c3
        sf, notes = shape_checks(p)
        if p.get("saturated_near"):
            say("  saturated stars left out of the fit near the trail: %s; %.2f of the trail on their halos" % (", ".join(
                "G %s at %s\" along, %s\" across (%s\" left out)" % (q["G"], q["along"], q["across"], q["radius"]) for q in p["saturated_near"]), p.get("trail_masked_share") or 0.0))
        say("  C4 shape: %s: %s" % ("; ".join(notes) if notes else "nothing measured", "pass" if not sf else "FAIL (%s)" % "; ".join(sf)))
        ok = ok and not sf
        say("  C5 clock: the trail is %+.0f s from JPL along the motion (fit +/- %.0f s, plate clock +/- %s s); %+.2f\" with the brightness slope freed (slope %s)" % (
            p.get("clock_offset_s", float("nan")), p["sig_along"] / p["rate"] * 3600.0 if num(p.get("rate")) and p["rate"] else float("nan"), p.get("rms_time_s"),
            p.get("along_if_slope_freed", float("nan")), p.get("slope")))
        od = [o for o in p.get("other_dates", []) if o.get("status") == "ok"]
        for o in p.get("other_dates", []):
            say("  C7 other date %s %s %s: %s" % (o.get("survey"), o.get("plate"), o.get("date", ""),
                "trail shape %s (limit %s; %s of the trail's shape tested); strongest source in the strip %s of the ridge (S/N %s; this plate shows sources down to %s of the ridge; %s of the strip tested%s)" % (
                    o.get("snr"), o.get("limit"), o.get("trail_tested"), o.get("source_over_ridge"), o.get("point_snr"), o.get("depth_over_ridge"), o.get("strip_tested"),
                    "" if o.get("counts") else ": not a test") if o.get("status") == "ok" else o.get("status")))
        c7 = bool(od) and not fixed_sources(od)[0] and any(o.get("counts") and o.get("survey") not in OTHER_BANDS for o in od)
        bl = p.get("blend")
        if bl:
            say("  C7 fixed sources on the trail, fitted with it: %s; the trail kept %s of its light; the position moved %s\"" % (
                [(b_.get("ratio"), b_.get("snr"), b_.get("plates"), b_.get("at")) for b_ in bl.get("sources", [])], bl.get("flux_kept"), bl.get("shift")))
        reach = [o["depth_over_ridge"] * SRC_SNR_ONE / 4.0 for o in od if num(o.get("depth_over_ridge")) and o.get("survey") not in OTHER_BANDS]
        say("  C7 no fixed source at the trail's place, on a red or blue plate deep enough to tell: %s%s" % (
            "pass" if c7 else "FAIL", "; red and blue plates of other dates show sources on the trail down to %.2f of its ridge" % min(reach) if reach else ""))
        ok = ok and c7
        if p.get("known_objects_near"):
            say("  known objects near the trail: %s" % p["known_objects_near"])
        if p.get("reportable") is False:
            unrep[sv] = "; ".join(p.get("not_reportable_because") or []) or flag or "; ".join(sf + qf)
            if not unrep[sv]:
                say("  not reportable with no reason given: FAIL"); ok = False
        verdicts[sv] = ok
    sn = res.get("same_night")
    if sn and num(sn.get("chi2")):
        c6 = sn["chi2"] <= sn.get("limit", CHI2_3SIGMA_2D)
        say("\nC6 same night: moved %+.2f\" %+.2f\", predicted %+.2f\" %+.2f\"; difference %.2f\", chi-square %.1f (limit %.1f): %s" % (*sn["moved"], *sn["predicted"], sn["difference"], sn["chi2"], sn["limit"], "pass" if c6 else "FAIL"))
    else:
        c6 = None
        say("\nC6 same night: not both plates")
    red, blue = bool(verdicts.get("poss1_red")), bool(verdicts.get("poss1_blue"))
    judged = ["poss1_red", "poss1_blue"]
    if mode == "blue":
        good = blue and c6 is not False; judged = ["poss1_blue"]
        note = "on the blue plate alone" + ("" if c6 else "; no second plate, so the position is unconfirmed (a depth result)")
        say("red plate: %s (recorded)" % ("found and within the criteria" if red else "not found or outside the criteria"))
    elif mode == "red-if-found":
        if found.get("poss1_red"):
            good = blue and red and c6 is True; note = "on both plates"
        else:
            good = blue; judged = ["poss1_blue"]; note = "on the blue plate; the red trail was not found (recorded), so there is no same-night test"
    else:
        good = red and blue and c6 is True; note = "on both plates"
    why = "; ".join("%s: %s" % (sv, unrep[sv]) for sv in judged if sv in unrep)
    if res.get("rules") != pc.RULES:      # a result of an earlier build, whatever its plates say
        why = (why + "; " if why else "") + "made under other reporting rules (%s; this tool: %s): measure again" % (res.get("rules"), pc.RULES)
    if good:
        say("VERDICT: PASS as a known answer, %s%s" % (note, ("; NOT REPORTABLE (%s)" % why) if why else ""))
    else:
        say("VERDICT: FAIL")
    pair = all(res.get("plates", {}).get(sv, {}).get("reportable") is True for sv in ("poss1_red", "poss1_blue"))
    return (good, good and pair and not why) if detail else good


# ------------------------------------------------------------------------------------------------- self-test

def _plate(seed, flux=2500.0, L=22.0, th=0.5, off=(1.2, -0.8), star_on_trail=None, decoy=None, unlisted_end=None, saturated_start=None):
    """a synthetic plate in pixels: correlated noise; catalog stars whose amplitude follows magnitude as on a real
    plate (0.23 dex per mag, a scatter of a factor 1.4, flat tops for the bright ones); a trail near the center"""
    g = np.random.default_rng(seed); n = 320; sig = 1.5
    img = ndimage.gaussian_filter(g.normal(0, 1, (n, n)), 0.9) * 20.0
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    amp_of = lambda mag: 46.0 * 10 ** (0.23 * (20.5 - mag)) * 10 ** g.normal(0, 0.146)  # noqa: E731
    stars = []
    for _ in range(28):     # about the star density of a POSS-I field at high galactic latitude
        x, y, mag = g.uniform(15, n - 15), g.uniform(15, n - 15), g.triangular(13.0, 20.8, 20.8)
        img += np.minimum(amp_of(mag) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2)), 450.0); stars.append((x, y, mag))
    cx, cy = 160.0, 160.0
    tx, ty = cx + off[0] * math.cos(th) - off[1] * math.sin(th), cy + off[0] * math.sin(th) + off[1] * math.cos(th)
    img += flux * tf.trail_model(xx, yy, tx, ty, L, th, sig)
    if star_on_trail is not None:   # a faint catalog star under the trail's center
        img += amp_of(star_on_trail) * np.exp(-((xx - tx) ** 2 + (yy - ty) ** 2) / (2 * sig ** 2)); stars.append((tx, ty, star_on_trail))
    if decoy is not None:           # an unlisted, brighter blob away from the prediction
        img += decoy * np.exp(-((xx - cx - 14) ** 2 + (yy - cy + 9) ** 2) / (2 * (1.8 * sig) ** 2))
    if saturated_start is not None:  # a saturated catalog star (mag, core sigma, px past the trail's start, px to one side): flat top, broad halo
        mag_, cs_, past_, side_ = saturated_start
        qx = tx - (L / 2 + past_) * math.cos(th) - side_ * math.sin(th); qy = ty - (L / 2 + past_) * math.sin(th) + side_ * math.cos(th)
        d2 = (xx - qx) ** 2 + (yy - qy) ** 2
        img += np.minimum(amp_of(mag_) * np.exp(-d2 / (2 * cs_ ** 2)), 450.0) + 120.0 * np.exp(-d2 / (2 * (2.7 * cs_) ** 2))
        stars.append((qx, qy, mag_))
    if unlisted_end is not None:    # an unlisted source at the trail's end, on its axis
        img += unlisted_end * np.exp(-((xx - tx - L / 2 * math.cos(th)) ** 2 + (yy - ty - L / 2 * math.sin(th)) ** 2) / (2 * sig ** 2))
    det, noise, s_est = pc.detect(img, 4.0)
    pred = (cx - L / 2 * math.cos(th), cy - L / 2 * math.sin(th), cx + L / 2 * math.cos(th), cy + L / 2 * math.sin(th))
    return img, det, noise, s_est, stars, pred, (tx, ty)


def _best_of(A, s):
    return pick(A["cands"], lambda f: math.hypot(1.0, (A["L"] / 2 + 2 * s) / max(f["peak_snr"], 1.0)), lambda f: math.hypot(0.5, 2 * s / max(f["peak_snr"], 1.0)))


class _Sky:
    """a synthetic night for the end-to-end test: a real POSS-I header layout (plate XE615/XO615 of the shipped tables),
    catalog stars, sources the catalog lacks, a plate flaw, and an object whose trail is drawn from its own positions at
    the true times, which are written here by hand and not taken from the tool"""
    RA0, DEC0 = 189.40, 2.07
    RED = dict(region="XE615", label="E1405", dateobs="1955-04-20T06:15:00", exp=50.0, plateid="0AVI",
               start=dt.datetime(1955, 4, 21, 6, 9, 0) - dt.timedelta(minutes=0.81))          # 6.15 h, Hill's clock -0.81 min
    BLUE = dict(region="XO615", label="O1405", dateobs="1955-04-20T05:87:00", exp=12.0, plateid="A3OI",
                start=dt.datetime(1955, 4, 21, 5, 52, 0))                                       # 5.87 h is the log's 21:52: no correction
    T0 = dt.datetime(1955, 4, 21, 6, 0, 0)
    DRA, DDEC, V = -50.0, 35.0, 17.3          # arcsec/h east and north

    def __init__(self, seed, blend=None, bright=1.0, cat_extra=None):
        g = np.random.default_rng(seed)
        self.blend = blend; self.seed = seed; self.bright = bright
        n = 260
        self.cat = np.column_stack([self.RA0 + g.uniform(-0.2, 0.2, n), self.DEC0 + g.uniform(-0.2, 0.2, n), np.zeros(n), np.zeros(n), g.triangular(13.0, 20.9, 20.9, n)])
        self.dex = g.normal(0, 0.146, n)
        if cat_extra is not None:       # one more catalog star, placed by hand
            self.cat = np.vstack([self.cat, [cat_extra[0], cat_extra[1], 0.0, 0.0, cat_extra[2]]]); self.dex = np.append(self.dex, 0.0)
        m = 60
        self.unlisted = np.column_stack([self.RA0 + g.uniform(-0.2, 0.2, m), self.DEC0 + g.uniform(-0.2, 0.2, m), g.uniform(19.5, 21.5, m)])
        far = np.hypot((self.unlisted[:, 0] - self.RA0) * 3600, (self.unlisted[:, 1] - self.DEC0) * 3600) > 150      # none near the object by chance
        self.unlisted = self.unlisted[far]

    def at(self, t):
        hrs = (t - self.T0).total_seconds() / 3600.0
        return self.RA0 + self.DRA * hrs / 3600.0 / math.cos(math.radians(self.DEC0)), self.DEC0 + self.DDEC * hrs / 3600.0

    def horizons(self, cmd, site, jd, cache=None):
        ra, dec = self.at(pc.datetime_from_jd(jd))
        return dict(ra=ra, dec=dec, dra=self.DRA, ddec=self.DDEC, V=self.V, ra3=0.5, dec3=0.5, smaa=0.6, smia=0.3, theta=30.0, target="99999 Testobj (1999 XX1)")

    def header(self, ra_c, dec_c, n, **kw):
        from astropy.io import fits
        h = fits.Header()
        h["NAXIS"] = 2; h["NAXIS1"] = n; h["NAXIS2"] = n
        pra, pdec = 187.85791666666668, -0.8013888888888889    # the plate center: field XE615's in the Palomar log (record 616, plate 1405)
        ra_h = pra / 15.0; hh = int(ra_h); mm = int((ra_h - hh) * 60); ss = ((ra_h - hh) * 60 - mm) * 60
        h["PLTRAH"] = hh; h["PLTRAM"] = mm; h["PLTRAS"] = ss
        h["PLTDECSN"] = "-" if pdec < 0 else "+"; ad = abs(pdec)
        h["PLTDECD"] = int(ad); h["PLTDECM"] = int((ad - int(ad)) * 60); h["PLTDECS"] = ((ad - int(ad)) * 60 - h["PLTDECM"]) * 60
        h["XPIXELSZ"] = 25.284450; h["YPIXELSZ"] = 25.284450; h["PLTSCALE"] = 67.2
        h["PPO3"] = 176616.98338; h["PPO6"] = 177193.56115606
        h["AMDX1"] = 67.226; h["AMDX2"] = -0.23; h["AMDX3"] = 1.09; h["AMDX4"] = 1.2e-6; h["AMDX8"] = 2.3e-6
        h["AMDY1"] = 67.233; h["AMDY2"] = 0.226; h["AMDY3"] = -0.527; h["AMDY4"] = -7.3e-6; h["AMDY8"] = 2.2e-6
        h["CNPIX1"] = 0; h["CNPIX2"] = 0
        x, y = pc.dss_sky2pix(h, np.array([ra_c]), np.array([dec_c]))
        h["CNPIX1"] = int(round(float(x[0]) - n / 2)); h["CNPIX2"] = int(round(float(y[0]) - n / 2))
        for k, v in kw.items():
            h[k] = v
        return h

    def dss(self, survey, ra, dec, size, path=None):
        from astropy.io import fits
        first = survey.startswith("poss1")
        if not first and survey != "poss2ukstu_red":
            return None
        n = int(min(float(size), 60.0) * 60.0 / 1.7)
        if first:
            P = self.RED if survey == "poss1_red" else self.BLUE
            h = self.header(ra, dec, n, TELESCOP="Palomar Schmidt", REGION=P["region"], PLATEID=P["plateid"], PLTLABEL=P["label"], EXPOSURE=P["exp"])
            h["DATE-OBS"] = P["dateobs"]
            h["OBSHA"] = 0.0
            h["OBSHA"] = -pc.hour_angle_diff(h, P["start"]) / 60.0       # a header hour angle that fits the true start
        else:
            h = self.header(ra, dec, n, TELESCOP="Oschin Schmidt - D", REGION="XP861", PLATEID="A0SP", PLTLABEL="SF03890", EXPOSURE=70.0, EPOCH=1991.2888)
            h["DATE-OBS"] = "1991-04-16T07:10:00"
        g = np.random.default_rng(zlib.crc32(("%s %d %d" % (survey, n, self.seed)).encode()))
        img = 5000.0 + 40.0 * ndimage.gaussian_filter(g.normal(0, 1, (n, n)), 0.74) / 0.47
        yy, xx = np.mgrid[1:n + 1, 1:n + 1].astype(float)
        s_ = (2.8 if survey != "poss1_blue" else 2.2) / 2.3548
        gain = 1.0 if first else 3.0                    # the later plate is deeper

        def blob(x0, y0, amp, top=4000.0):
            if not (-5 < x0 < n + 6 and -5 < y0 < n + 6):
                return
            xa, xb, ya, yb = max(0, int(x0) - 9), min(n, int(x0) + 9), max(0, int(y0) - 9), min(n, int(y0) + 9)
            img[ya:yb, xa:xb] += np.minimum(amp * np.exp(-((xx[ya:yb, xa:xb] - x0) ** 2 + (yy[ya:yb, xa:xb] - y0) ** 2) / (2 * s_ * s_)), top)
        amp_of = lambda mag, dex=0.0: gain * 150.0 * 10 ** (0.23 * (20.5 - mag) + dex)  # noqa: E731
        x, y = pc.dss_sky2pix(h, self.cat[:, 0], self.cat[:, 1])
        for k in range(len(x)):
            blob(x[k], y[k], amp_of(self.cat[k, 4], self.dex[k]))
        x, y = pc.dss_sky2pix(h, self.unlisted[:, 0], self.unlisted[:, 1])
        for k in range(len(x)):
            blob(x[k], y[k], amp_of(self.unlisted[k, 2]))
        if self.blend is not None:                      # a fixed source the catalog lacks, on every plate
            x, y = pc.dss_sky2pix(h, np.array([self.blend[0]]), np.array([self.blend[1]]))
            blob(float(x[0]), float(y[0]), gain * self.blend[2])
        if first:
            flux = (9000.0 if survey == "poss1_red" else 17000.0) * self.bright      # about what V 17.3 gives on real plates
            ts = [P["start"] + dt.timedelta(minutes=P["exp"] * (k + 0.5) / 240.0) for k in range(240)]
            pos = np.array([self.at(t) for t in ts])
            x, y = pc.dss_sky2pix(h, pos[:, 0], pos[:, 1])
            for k in range(len(x)):
                blob(x[k], y[k], flux / 240.0 / (2 * math.pi * s_ * s_), top=1e9)
            img[n // 2 - 30, n // 2 + 20:n // 2 + 44] += 900.0          # a flaw: a streak one pixel wide
        hdu = fits.PrimaryHDU(img.astype(np.float32), h)
        if path:
            hdu.writeto(path, overwrite=True)
        return hdu

    def gaia(self, ra, dec, radius_deg, gmax=21.0):
        d = np.hypot((self.cat[:, 0] - ra) * math.cos(math.radians(dec)), self.cat[:, 1] - dec)
        return self.cat[d <= radius_deg]

    def known(self, site, jd, ra, dec, radius):
        x, y = pc.tangent(np.array([self.at(pc.datetime_from_jd(jd))[0]]), np.array([self.at(pc.datetime_from_jd(jd))[1]]), ra, dec)
        return [dict(num="99999", name="Testobj", label="99999 Testobj", xi=float(x[0]), eta=float(y[0]), V=self.V, err=0.1, cls="NEA>Apollo", dra=self.DRA, ddec=self.DDEC),
                dict(num="", name="2099 ZZ9", label="2099 ZZ9", xi=float(x[0]) + 400.0, eta=float(y[0]) - 200.0, V=22.5, err=5000.0, cls="MB>Inner", dra=20.0, ddec=5.0)]


def _run_synthetic(sky, n_inject=40):
    """run() on the synthetic sky, with no network: the sky's catalog, and no Gaia source fainter than G 21. Each
    catalog fetched counts as a table from a server named "test" (for results.json's gaia_answers). Any request that
    would still reach the network is refused and recorded in sky.net_calls; the folder is sky.out"""
    global N_INJECT
    saved = (pc.fetch_dss, pc.horizons_at, pc.gaia_cone, pc.gaia_faint_cone, pc.known_objects, N_INJECT, pc.http_get,
             dict(pc.GAIA_ANSWERS))
    out = tempfile.mkdtemp()
    sky.gaia_calls, sky.net_calls, sky.out = 0, [], out

    def no_net(url, **k):
        sky.net_calls.append(url)
        raise RuntimeError("the synthetic run asked the network (%s)" % url[:80])

    def counted(fn):
        def f_(*a, **k):
            sky.gaia_calls += 1
            pc.GAIA_ANSWERS["test"] = pc.GAIA_ANSWERS.get("test", 0) + 1
            return fn(*a, **k)
        return f_
    try:
        pc.fetch_dss, pc.horizons_at, pc.known_objects, N_INJECT = sky.dss, sky.horizons, sky.known, n_inject
        pc.gaia_cone, pc.gaia_faint_cone = counted(sky.gaia), counted(lambda *a, **k: np.zeros((0, 6)))
        pc.http_get = no_net
        return run("99999", "99999;", sky.RA0, sky.DEC0, out)
    finally:
        pc.fetch_dss, pc.horizons_at, pc.gaia_cone, pc.gaia_faint_cone, pc.known_objects, N_INJECT, pc.http_get = saved[:7]
        pc.GAIA_ANSWERS.clear(); pc.GAIA_ANSWERS.update(saved[7])


def self_test():
    """synthetic plates: the search, the choice of candidate, the errors; the scorer; then the whole chain through run()
    on a synthetic night with a real header layout, clean and with a fixed source on the trail"""
    rng = np.random.default_rng(11); ok = True

    def check(name, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("  %s %s: %s" % ("ok  " if cond else "FAIL", name, text), flush=True)

    # 1. plain recovery and the error estimate, over noise draws
    al, ac, sa, sc, found = [], [], [], [], 0
    for k in range(16):
        img, det, noise, s, stars, pred, (tx, ty) = _plate(100 + k)
        A = analyse(img, det, s, noise, stars, pred, 35.0)
        f = _best_of(A, s)
        if f is None or math.hypot(f["x"] - tx, f["y"] - ty) > 3.0:
            continue
        found += 1
        c_, s_ = math.cos(A["theta"]), math.sin(A["theta"])
        al.append((f["x"] - tx) * c_ + (f["y"] - ty) * s_); ac.append(-(f["x"] - tx) * s_ + (f["y"] - ty) * c_)
        if k < 4:
            inj = tf.injection_near(img, (f["x"], f["y"]), f["flux"], A["L"], A["theta"], s, rng, stars=f["joint"], radius_px=90.0, n=60, n_free=0)
            sa.append(inj["along"]); sc.append(inj["across"])
    check("search and fit", found >= 15, "%d of 16 trails found within 3 px of the truth" % found)
    ra_, rc_ = float(np.sqrt(np.mean(np.square(al)))), float(np.sqrt(np.mean(np.square(ac))))
    check("errors from trails around the object", 0.6 < np.mean(sa) / ra_ < 1.8 and 0.6 < np.mean(sc) / rc_ < 1.8,
          "stated %.2f, %.2f px against true rms %.2f, %.2f px (along, across)" % (np.mean(sa), np.mean(sc), ra_, rc_))
    # 2. a trail over a faint catalog star must not be masked away, also when the trail is brighter
    hit = 0
    for k, fl in enumerate((2500.0, 5000.0, 10000.0, 2500.0, 5000.0, 10000.0)):
        img, det, noise, s, stars, pred, (tx, ty) = _plate(200 + k, flux=fl, star_on_trail=20.6)
        f = _best_of(analyse(img, det, s, noise, stars, pred, 35.0), s)
        hit += f is not None and math.hypot(f["x"] - tx, f["y"] - ty) < 3.0
    check("trail over a faint catalog star", hit >= 5, "%d of 6 found (at 1, 2 and 4 times the brightness)" % hit)
    # 3. a brighter unlisted source 17 px away must not be taken for the object
    hit = top = 0
    for k in range(6):
        img, det, noise, s, stars, pred, (tx, ty) = _plate(300 + k, flux=1800.0, decoy=260.0)
        A = analyse(img, det, s, noise, stars, pred, 35.0)
        f = _best_of(A, s)
        hit += f is not None and math.hypot(f["x"] - tx, f["y"] - ty) < 3.0
        top += any(c_["rank"] == 0 and math.hypot(c_["x"] - tx, c_["y"] - ty) > 6.0 for c_ in A["cands"])
    check("choice among peaks", hit >= 5 and top >= 3, "the object chosen in %d of 6; the highest peak was the other source in %d" % (hit, top))
    # 4. the peaks nearest the prediction are the ones fitted, however many higher ones the circle holds
    img, det, noise, s, stars, pred, (tx, ty) = _plate(500, flux=1800.0)
    g = np.random.default_rng(5); yy, xx = np.mgrid[0:320, 0:320].astype(float)
    for _ in range(30):
        ang, rad = g.uniform(0, 6.283), g.uniform(45, 120)
        img += 300.0 * np.exp(-((xx - 160 - rad * math.cos(ang)) ** 2 + (yy - 160 - rad * math.sin(ang)) ** 2) / (2 * 2.5 ** 2))
    det, noise, s = pc.detect(img, 4.0)
    A = analyse(img, det, s, noise, stars, pred, 125.0)
    f = _best_of(A, s)
    check("many higher peaks in a large circle", f is not None and math.hypot(f["x"] - tx, f["y"] - ty) < 3.0 and A["n_peaks"] > MAX_CANDIDATES,
          "%d peaks in the circle, %d fitted, the object %s (its rank by height: %s)" % (A["n_peaks"], len(A["cands"]), "chosen" if f is not None and math.hypot(f["x"] - tx, f["y"] - ty) < 3.0 else "missed", f and f["rank"] + 1))
    # 4b. a saturated star's halo over the trail's start, with a narrow flat core and with one wider than forced_amp's box
    #     (which reads such a star low): its pixels are left out, and the trail is still placed right
    #     and one whose peak only reaches the plate's ceiling; and the halo error from trails turned around the star
    for kind, sat_ in (("narrow", (11.0, 1.5, 4.0, 7.0)), ("wide", (9.0, 3.5, 6.0, 11.0)), ("at the ceiling", (15.6, 1.5, 4.0, 7.0))):
        hit = 0; nsat = []; hal = []
        for k in range(4):
            img, det, noise, s, stars, pred, (tx, ty) = _plate(600 + k, flux=4000.0, saturated_start=sat_)
            A = analyse(img, det, s, noise, stars, pred, 35.0)
            f = _best_of(A, s)
            nsat.append(sum(1 for q in A["saturated"] if math.hypot(q[0] - stars[-1][0], q[1] - stars[-1][1]) < 0.1))
            if f is not None:
                c_, s_ = math.cos(A["theta"]), math.sin(A["theta"])
                hit += abs((f["x"] - tx) * c_ + (f["y"] - ty) * s_) < 1.0 and abs(-(f["x"] - tx) * s_ + (f["y"] - ty) * c_) < 0.5
                hi = tf.injection_around(img, stars[-1][:2], (f["x"], f["y"]), f["flux"], A["L"], A["theta"], s, rng, stars=f["joint"], n=24, bad=A["bad"])
                hal.append(None if hi is None else (round(hi["along"], 2), round(hi["across"], 2), hi["n"]))
        good = hit >= 3 and min(nsat) == 1 and all(h_ is not None and h_[0] < 1.5 and h_[1] < 0.75 for h_ in hal)
        check("a saturated star at the trail's start, %s core" % kind, good,
              "the star found saturated in %d of 4; the trail within 1.0 px along and 0.5 across in %d of 4; halo errors (along, across px, trails) %s" % (sum(nsat), hit, hal))
    # 4c. a long, bright trail, which the detector finds in pieces: the pieces are the trail, not sources of their own
    hit = 0
    for k in range(3):
        img, det, noise, s, stars, pred, (tx, ty) = _plate(700 + k, flux=30000.0, L=75.0)
        f = _best_of(analyse(img, det, s, noise, stars, pred, 35.0), s)
        hit += f is not None and math.hypot(f["x"] - tx, f["y"] - ty) < 1.0 and abs(f.get("free_L", 0.0) - 75.0) < 4.0
    check("a long, bright trail found in pieces", hit >= 3, "%d of 3 placed within 1 px with a freed length within 4 px of 75" % hit)
    # 4e. a trail 6 px longer than predicted (from the predicted start): the extra length shows in the freed length
    hit = 0
    for k in range(5):
        img, det, noise, s, stars, pred, _ = _plate(950 + k, flux=0.0, L=30.0, off=(0.0, 0.0))
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(float)
        th_ = math.atan2(pred[3] - pred[1], pred[2] - pred[0])
        img = img + 14400.0 * tf.trail_model(xx, yy, pred[0] + 18.0 * math.cos(th_), pred[1] + 18.0 * math.sin(th_), 36.0, th_, 1.5)
        det, noise, s = pc.detect(img, 4.0)
        f = _best_of(analyse(img, det, s, noise, stars, pred, 35.0), s)
        hit += f is not None and f.get("free_L", 0.0) > 33.0
    check("a trail longer than predicted", hit >= 4, "the freed length shows the extra 6 px (over 33 px for 30 predicted) in %d of 5" % hit)
    # 4f. a bright, unsaturated catalog star 3 px beside the trail: recognized, and the error from trails turned around it is
    #     estimated (on these Gaussian stars it stays close to the random-place error; on real plates it is what covers a star's pull)
    hit = 0; within = 0
    for k in range(6):
        img, det, noise, s, stars, pred, (tx, ty) = _plate(800 + k, flux=2500.0)
        c_, s_ = math.cos(0.5), math.sin(0.5)
        qx, qy = tx + 5.0 * c_ - 3.0 * s_, ty + 5.0 * s_ + 3.0 * c_
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(float)
        img = img + np.minimum(200.0 * np.exp(-((xx - qx) ** 2 + (yy - qy) ** 2) / (2 * 1.5 ** 2)), 450.0)
        stars = stars + [(qx, qy, 20.5 - math.log10(200.0 / 46.0) / 0.23)]
        det, noise, s = pc.detect(img, 4.0)
        A = analyse(img, det, s, noise, stars, pred, 35.0); f = _best_of(A, s)
        if f is None:
            continue
        hi = tf.injection_around(img, (qx, qy), (f["x"], f["y"]), f["flux"], A["L"], A["theta"], s, rng, stars=f["joint"], n=24, bad=A["bad"], real_share=f.get("masked_share", 0.0))
        hit += A["relpeak"].get((qx, qy), 0.0) >= BRIGHT_SHARE and hi is not None
        within += hi is not None and abs((f["x"] - tx) * c_ + (f["y"] - ty) * s_) <= 3 * max(hi["along"], 0.5)
    check("a bright star beside the trail", hit >= 5 and within >= 5, "recognized with its error estimated in %d of 6; the trail within 3 sigma along in %d of 6" % (hit, within))
    # 4d. the shape rules when the errors are large, missing, or an end is hidden; the share of the trail tested on other dates
    base = dict(free_fit=True, trail_long_enough=True, L_pred_arcsec=40.0, width=1.0, width_err=0.1, mag_minus_expected=0.0)
    cases = [(dict(base, L_free_arcsec=48.0, L_err=10.0, angle_diff_deg=6.0, angle_err_deg=5.0), True),       # errors too large to test closely: loose bounds pass
             (dict(base, L_free_arcsec=48.0, L_err=None, angle_diff_deg=6.0, angle_err_deg=None), False),     # no errors on a long trail: fails
             (dict(base, L_free_arcsec=48.0, L_err=10.0, angle_diff_deg=25.0, angle_err_deg=11.0), True),     # within 30 deg and 3 sigma
             (dict(base, L_free_arcsec=48.0, L_err=10.0, angle_diff_deg=29.0, angle_err_deg=6.0), False),     # within 30 deg but beyond 3 sigma
             (dict(base, L_free_arcsec=50.0, L_err=2.0, angle_diff_deg=0.5, angle_err_deg=1.0, end_masked=True), True),   # an end hidden: the length is not tested closely
             (dict(base, L_free_arcsec=50.0, L_err=2.0, angle_diff_deg=0.5, angle_err_deg=1.0), False)]                   # the same, both ends seen: 10" off at +/- 2
    got = [not shape_checks(p_)[0] for p_, _ in cases]
    od1 = [dict(status="ok", survey="poss2ukstu_red", counts=True, trail_tested=0.6, strip_tested=0.9, depth_over_ridge=0.1, trail_there=False, sources=[])]
    od2 = [dict(od1[0], trail_tested=0.85, strip_tested=0.85)]
    od3 = [dict(od1[0], trail_tested=0.85, strip_tested=0.6)]
    pr = dict(along=0.1, across=0.1, tot_along=1.0, tot_across=1.0)
    w1, w2, w3 = [reportable_reasons(dict(pr, other_dates=o_), dict(chi2=1.0)) for o_ in (od1, od2, od3)]
    check("shape rules and the share tested on other dates", got == [w_ for _, w_ in cases] and any("trail's shape" in w_ for w_ in w1) and not w2 and any("strip" in w_ for w_ in w3),
          "shape: %s against %s; reportable with 0.6 of the trail tested: %s, with 0.85 of trail and strip: %s, with 0.6 of the strip: %s" % (
              got, [w_ for _, w_ in cases], not w1, not w2, not w3))
    # a comparison plate that could not be read (an archive failure) is a reason, beside plates that passed (robustness
    # review of 27 Nov 2026, trail M1); a survey with no row at all is not
    od_f = od2 + [dict(survey="poss2ukstu_blue", status="failed: DSS poss2ukstu_blue: GET failed after 3 tries")]
    w_f = reportable_reasons(dict(pr, other_dates=od_f), dict(chi2=1.0))
    check("a comparison plate that could not be read", not w2 and len(w_f) == 1 and "could not be read (poss2ukstu_blue)" in w_f[0]
          and "or remove its stored file first" in w_f[0], "%s" % w_f)
    # nor one the archive holds that could not be solved, or only with the crowded-field rule (rc5 review, major)
    w_u = [reportable_reasons(dict(pr, other_dates=od2 + [dict(survey="poss2ukstu_red", status=st_)]), dict(chi2=1.0))
           for st_ in ("astrometry failed", "plate solved with the crowded-field rule; not used")]
    check("a comparison plate that could not be solved", [len(w_) for w_ in w_u] == [1, 1]
          and "could not be used (poss2ukstu_red: no plate solution)" in w_u[0][0]
          and "could not be used (poss2ukstu_red: solved only with the crowded-field rule)" in w_u[1][0], "%s" % w_u)
    # a fixed source seen on two plates on either side of RA 0h is one source, at RA 0h (rc4 review); steps across 0h
    src_ = lambda ra_, pl_: dict(ra=ra_, dec=-12.0, snr=9.0, ratio=1.0, at=0.5)  # noqa: E731
    od_0h_ = [dict(status="ok", plate=pl_, survey=sv_, sources=[src_(ra_, pl_)], depth_over_ridge=0.2)
              for pl_, sv_, ra_ in (("P1", "poss2ukstu_red", 359.99999), ("P2", "poss2ukstu_blue", 0.00001))]
    fs_ = fixed_sources(od_0h_)[1]
    od_n_ = [dict(o_, sources=[dict(o_["sources"][0], ra=ra_)]) for o_, ra_ in zip(od_0h_, (28.00003, 28.00001))]   # away from 0h: the plain average
    fn_ = fixed_sources(od_n_)[1]
    st0_ = step_arcsec(dict(ra=0.001, dec=-11.999), dict(ra=359.999, dec=-12.0), 0.5)
    check("a fixed source on both sides of RA 0h is one source at 0h; a step across 0h",
          len(fs_) == 1 and min(fs_[0]["ra"], 360.0 - fs_[0]["ra"]) < 1e-4 and fs_[0]["plates"] == ["P1", "P2"]
          and len(fn_) == 1 and fn_[0]["ra"] == float(np.average([28.00003, 28.00001], weights=[9.0, 9.0]))
          and abs(st0_[0] - 3.6) < 1e-6 and abs(st0_[1] - 3.6) < 1e-6,
          "merged RA %s; step %s" % ([round(f_["ra"], 6) for f_ in fs_], st0_))
    # RA differences across 0h, and a run folder that holds another place's plates (review, trail M2 and M3)
    with tempfile.TemporaryDirectory() as td_:
        from astropy.io import fits as fits_h_
        hh_ = fits_h_.Header()
        for k_, v_ in (("PLTRAH", 1), ("PLTRAM", 52), ("PLTRAS", 30.0), ("PLTDECSN", "-"), ("PLTDECD", 12), ("PLTDECM", 0), ("PLTDECS", 0.0)):
            hh_[k_] = v_
        fits_h_.PrimaryHDU(header=hh_).writeto(os.path.join(td_, "poss1_red_header.fits"))
        saved_f_ = pc.fetch_dss
        pc.fetch_dss = lambda *a_, **k_: (_ for _ in ()).throw(RuntimeError("the folder check asked the archive"))
        got_h_ = []
        try:
            for ra_, dec_ in ((28.1, -12.5), (31.0, -9.5), (164.0, -8.3), (32.6, -12.0), (28.1, -8.2), (208.1, 12.0)):
                try:
                    plate_header("poss1_red", ra_, dec_, td_); got_h_.append("used")
                except RuntimeError as e:
                    got_h_.append("refused" if "another place" in str(e) else str(e)[:40])
            # a plate centered at RA 23h58m used from the other side of 0h; the polar plate used from any RA
            got_w_ = []
            for sub_, hms_, places_ in (("w", (23, 58, 0.0, "-", 12), ((1.5, -12.0), (357.0, -11.0), (3.6, -12.0), (float("inf"), -12.0))),
                                        ("p", (0, 0, 0.0, "+", 90), ((180.0, 87.0), (0.0, 85.6), (0.0, 84.9))),
                                        ("n", None, ((28.1, -12.0),)), ("b", (0, 0, 0.0, "+", "nan"), ((10.0, 86.0),)),
                                        ("s", (0, 0, 0.0, "-", 90), ((77.0, -85.6), (77.0, -91.0))),
                                        ("e", (6, 0, 0.0, "+", 84), ((90.0, 88.4), (90.0, 87.2))),    # 4.4 and 3.2 degrees north
                                        ("f", (6, 0, 0.0, "+", 85), ((90.0, 89.4), (90.0, 80.0)))):   # 4.4 and 5.0 degrees
                os.makedirs(os.path.join(td_, sub_))
                h2_ = fits_h_.Header()
                for k_, v_ in (("PLTRAH", hms_[0]), ("PLTRAM", hms_[1]), ("PLTRAS", hms_[2]), ("PLTDECSN", hms_[3]), ("PLTDECD", hms_[4]),
                               ("PLTDECM", 0), ("PLTDECS", 0.0)) if hms_ else ():
                    h2_[k_] = v_
                fits_h_.PrimaryHDU(header=h2_).writeto(os.path.join(td_, sub_, "poss1_red_header.fits"))
                for ra_, dec_ in places_:
                    try:
                        plate_header("poss1_red", ra_, dec_, os.path.join(td_, sub_)); got_w_.append("used")
                    except RuntimeError as e:
                        got_w_.append("refused" if "another place" in str(e) else
                                      ("no center" if "gives no plate center" in str(e) else ("no place" if "not a place on the sky" in str(e) else str(e)[:40])))
        finally:
            pc.fetch_dss = saved_f_
    check("RA differences across 0h; a folder with another place's header is refused",
          abs(dra_deg(0.01, 359.99) - 0.02) < 1e-9 and abs(dra_deg(359.99, 0.01) + 0.02) < 1e-9 and dra_deg(10.0, 5.0) == 5.0
          and got_h_ == ["used", "used", "refused", "refused", "refused", "refused"] and got_w_ == ["used", "used", "refused", "no place", "used", "used", "refused", "no center", "no center",
                         "used", "no place", "refused", "used", "used", "refused"],
          "%s, %s, across 0h and at the pole %s" % (dra_deg(0.01, 359.99), got_h_, got_w_))
    # 4g. the trail magnitude's geometry: none for a point; for a trail of L star sigmas, the light of a star as dense as
    #     the ridge times about L / (sqrt(2 pi) sigma) when L is long
    g0 = 2.5 * math.log10(2 * math.pi * 1.5 ** 2 * float(tf.trail_model(np.zeros((1, 1)), np.zeros((1, 1)), 0.0, 0.0, 0.0, 0.3, 1.5)[0, 0]))
    gl = 2.5 * math.log10(2 * math.pi * 1.5 ** 2 * float(tf.trail_model(np.zeros((1, 1)), np.zeros((1, 1)), 0.0, 0.0, 60.0, 0.3, 1.5)[0, 0]))
    check("trail magnitude geometry", abs(g0) < 1e-6 and abs(gl + 2.5 * math.log10(60.0 / (math.sqrt(2 * math.pi) * 1.5))) < 0.02,
          "a point %+.3f mag; a 60 px trail %+.3f mag (%+.3f expected)" % (g0, gl, -2.5 * math.log10(60.0 / (math.sqrt(2 * math.pi) * 1.5))))
    # 4h. an error inside the trail magnitude costs only the magnitude (here: the catalog comes back, then the context
    #     lacks the plate's detections, a KeyError the magnitude code does not catch itself)
    _cc = color_catalog
    globals()["color_catalog"] = lambda ctx_: np.zeros((3, 6))
    try:
        sm_ = safe_trail_magnitude(dict(h=dict(TELESCOP="Palomar 48-inch Schmidt", REGION="XE001", EMULSION="103aE")), 100.0, 5.0)
    finally:
        globals()["color_catalog"] = _cc
    check("an error in the trail magnitude", not np.isfinite(sm_["band_mag"]) and "could not be computed" in sm_.get("mag_note", ""),
          "band_mag %s; note: %s" % (sm_["band_mag"], sm_.get("mag_note")))
    # 4i. the red and blue plates must be of one Palomar night (audit 4, m4): 06:09 and 05:52 UT of one night are one;
    #     plates 24 h apart, or on either side of local noon (20:00 UT), are two
    pn_ = [len(palomar_nights(a_, b_)) for a_, b_ in (("1955-04-21T06:34:11", "1955-04-21T05:58:00"), ("1955-04-21T06:34:11", "1955-04-22T05:58:00"),
                                                       ("1955-04-21T19:59:00", "1955-04-21T20:01:00"))]
    check("one night", pn_ == [1, 2, 2], "nights counted: %s" % pn_)
    # 5. the scorer on hand-made results
    P = dict(plate="XE1", label="E1", mid="t", exp_min=45.0, V=17.0, rate=60.0, time_note="", flag="", reportable=True, status="ok", peak_rank=0, n_peaks=1, peak_snr=12.0,
             along=0.3, across=0.1, tot_along=0.7, tot_across=0.3, sig_along=0.6, sig_across=0.2, trail_long_enough=True, free_fit=True, L_free_arcsec=45.5, L_pred_arcsec=45.0,
             L_err=1.0, angle_diff_deg=0.5, angle_err_deg=0.8, clock_offset_s=18.0, rms_time_s=20, snr=11.0, width=1.05, width_err=0.1, mag_minus_expected=0.3, uneven_beyond_cap=False,
             other_dates=[dict(survey="poss2ukstu_red", plate="XP1", date="1990-01-01", status="ok", snr=0.4, limit=3.2, trail_there=False, source_there=False, there=False,
                               source_over_ridge=0.0, depth_over_ridge=0.2, point_snr=2.0, counts=True)])
    SN = dict(moved=[10.0, 5.0], predicted=[10.2, 5.1], difference=0.22, chi2=0.4, limit=CHI2_3SIGMA_2D)
    mk = lambda **kw: dict(designation="test", tool_version=pc.VERSION, rules=pc.RULES, plates=dict(poss1_red=dict(P, **kw.get("red", {})), poss1_blue=dict(P, **kw.get("blue", {}))),  # noqa: E731
                           **({} if kw.get("sn", SN) is None else {"same_night": kw.get("sn", SN)}))
    quiet = lambda *a: None  # noqa: E731
    weak = dict(P["other_dates"][0], counts=False, depth_over_ridge=1.4)
    cases = [("a clean pair", mk(), "both", True),
             ("a flagged plate", mk(red=dict(flag="header hour angle and written start differ by +5.0 min", reportable=False)), "both", False),
             ("missing errors", mk(blue=dict(sig_along=None, tot_along=None)), "both", False),
             ("no free fit on a long trail", mk(red=dict(free_fit=False)), "both", False),
             ("no plate deep enough on other dates", mk(red=dict(other_dates=[weak])), "both", False),
             ("a fixed source at the trail's place", mk(blue=dict(other_dates=[dict(P["other_dates"][0], trail_there=True, there=True)])), "both", False),
             ("a blended trail, fitted with the source", mk(blue=dict(flag=BLEND_FLAG + " (1, as high as 0.6 of the ridge)", reportable=False,
                                                                       blend=dict(n=1, shift=[0.3, 0.1], flux_kept=0.9, sources=[]))), "both", True),
             ("no 'reportable' in the result", mk(red=dict(reportable=None)), "both", False),
             ("not reportable with no reason", mk(red=dict(reportable=False)), "both", False),
             ("only an infrared plate deep enough", mk(red=dict(other_dates=[dict(P["other_dates"][0], survey="poss2ukstu_ir"), weak])), "both", False),
             ("a short trail, no power, 30\" against 12.4\" and 60 deg off", mk(blue=dict(trail_long_enough=False, L_pred_arcsec=12.4, L_free_arcsec=30.0, L_err=6.0,
                                                                                          angle_diff_deg=60.0, angle_err_deg=20.0, fwhm_arcsec=3.6)), "both", False),
             ("red if found: red at 3.5 sigma and same night off", mk(red=dict(along=2.45), sn=dict(SN, chi2=40.0)), "red-if-found", False),
             ("same-night mismatch", mk(sn=dict(SN, chi2=40.0)), "both", False),
             ("a short trail of the wrong shape", mk(blue=dict(trail_long_enough=False, L_pred_arcsec=9.2, L_free_arcsec=6.8, L_err=0.5, angle_diff_deg=-14.1, angle_err_deg=2.5)), "both", False),
             ("a far, weak, wide 'trail' with large own errors", mk(red=dict(along=40.0, tot_along=20.0, sig_along=19.0, snr=2.5, L_free_arcsec=90.0, L_err=30.0, angle_diff_deg=15.0, angle_err_deg=9.0)), "both", False),
             ("both trails at S/N 1", mk(red=dict(snr=1.0), blue=dict(snr=1.0)), "both", False),
             ("a streak one pixel wide", mk(red=dict(width=0.4, width_err=0.05)), "both", False),
             ("ten times too bright", mk(red=dict(mag_minus_expected=-2.5)), "both", False),
             ("blue judged, red not found", mk(red=dict(status="no candidate left"), sn=None), "blue", True),
             ("red if found: found and wrong shape", mk(red=dict(width=0.4, width_err=0.05)), "red-if-found", False),
             ("red if found: not found", mk(red=dict(status="no candidate left"), sn=None), "red-if-found", True),
             ("a southern-row pair", mk(red=dict(flag=SOUTH_FLAG + ", not yet tested on a known answer", reportable=False), blue=dict(flag=SOUTH_FLAG + ", not yet tested on a known answer", reportable=False)), "both", True)]
    got = [score_result(r_, mode=m_, say=quiet) == want for _, r_, m_, want in cases]
    byname = {c_[0]: c_ for c_ in cases}
    rr_ = json.loads(json.dumps(byname["a southern-row pair"][1])); lr_ = []
    for p_ in rr_["plates"].values():
        p_["reportable"] = True
    by_rules_ = [score_result(dict(rr_, **kw_), say=lr_.append, detail=True) for kw_ in (dict(rules=pc.RULES), dict(rules="2026-11-21"), dict(rules=None))]
    by_rules_.append(score_result({k_: v_ for k_, v_ in rr_.items() if k_ != "rules"}, say=lr_.append, detail=True))   # as every earlier build wrote it
    check("a result made under other reporting rules is never scored reportable",
          by_rules_ == [(True, True), (True, False), (True, False), (True, False)] and sum("made under other reporting rules" in str(x_) for x_ in lr_) == 3,
          "%s" % by_rules_)
    l1, l2 = [], []
    score_result(byname["a southern-row pair"][1], say=l1.append); score_result(byname["blue judged, red not found"][1], mode="blue", say=l2.append)
    v1 = [l for l in l1 if l.startswith("VERDICT")] + [""]; v2 = [l for l in l2 if l.startswith("VERDICT")] + [""]
    check("scorer", all(got) and "NOT REPORTABLE" in v1[0] and "unconfirmed" in v2[0],
          "%d of %d hand-made cases judged as they should be%s; a southern-row pass says 'not reportable', a blue-only pass says 'unconfirmed'" % (
              sum(got), len(got), "" if all(got) else " (wrong: %s)" % ", ".join(c_[0] for c_, g_ in zip(cases, got) if not g_)))
    # 6. the whole chain on a synthetic night: header, times, prediction, cutout, plate solution, search, fit, errors,
    #    other dates, known objects, same night, score
    sky = _Sky(7)
    res = _run_synthetic(sky)
    good = True; notes = []
    for sv, Pl in (("poss1_red", sky.RED), ("poss1_blue", sky.BLUE)):
        p = res["plates"][sv]
        if p.get("status") != "ok":
            good = False; notes.append("%s: %s" % (sv, p.get("status"))); continue
        tmid = Pl["start"] + dt.timedelta(minutes=Pl["exp"] / 2.0)
        tra, tdec = sky.at(tmid)
        dE = (p["ra"] - tra) * math.cos(math.radians(tdec)) * 3600.0; dN = (p["dec"] - tdec) * 3600.0
        dtm = (dt.datetime.fromisoformat(p["mid"]) - tmid).total_seconds()
        lim = 3.0 * math.hypot(p["rms_ra"], p["rms_dec"]) + 0.3
        good = good and abs(dtm) < 0.5 and math.hypot(dE, dN) < min(lim, 2.5) and p["reportable"] and not p["checks"]["shape"] and not p["checks"]["quality"]
        notes.append("%s mid-time %+.1f s from the truth, position %+.2f\" %+.2f\" (rms %.2f\" %.2f\"), S/N %s%s" % (
            sv[6:], dtm, dE, dN, p["rms_ra"], p["rms_dec"], p["snr"], "" if p["reportable"] else ", not reportable: %s %s" % (p["flag"], p["checks"])))
    sn = res.get("same_night", {})
    passed = score_result(res, say=quiet)
    check("the whole chain, clean night", good and passed and res.get("rules") == pc.RULES and sn.get("chi2", 99) < CHI2_3SIGMA_2D, "; ".join(notes) + "; same-night chi-square %s; scored %s" % (sn.get("chi2"), "PASS" if passed else "FAIL"))
    rj_ = json.load(open(os.path.join(sky.out, "results.json")))
    check("results.json counts the Gaia catalogs fetched in the run, by server; the synthetic run asks no network",
          sky.gaia_calls > 0 and rj_.get("gaia_answers") == {"test": sky.gaia_calls} and not sky.net_calls,
          "%s for %d catalogs fetched; network requests %d %s" % (rj_.get("gaia_answers"), sky.gaia_calls, len(sky.net_calls), sky.net_calls[:2]))
    # 6b. the null control (audit 5, M3): on a noise plate with three trails as bright as the target's at three of twelve
    #     places, it finds those three and no other; with a higher bar, none; and the reasons follow its answer
    nrng = np.random.default_rng(3); Nn = 500; sgn = 1.5; Ln = 20.0; thn = 0.4; cxn = cyn = Nn / 2.0
    yyn, xxn = np.mgrid[0:Nn, 0:Nn].astype(float)
    predn = (cxn - Ln / 2 * math.cos(thn), cyn - Ln / 2 * math.sin(thn), cxn + Ln / 2 * math.cos(thn), cyn + Ln / 2 * math.sin(thn))
    offn = [(150.0 * math.cos(a_), 150.0 * math.sin(a_)) for a_ in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    rn = nrng.normal(0.0, 1.0, (Nn, Nn)) + 80.0 * tf.trail_model(xxn, yyn, cxn, cyn, Ln, thn, sgn)
    for dx_, dy_ in offn[:3]:
        rn += 80.0 * tf.trail_model(xxn, yyn, cxn + dx_ + 1.0, cyn + dy_, Ln, thn, sgn)
    detn = np.zeros((0, 10))
    An = analyse(rn, detn, sgn, 1.0, [], predn, 15.0, rank_sig=(2.0, 1.0))
    ctxn = dict(r=rn, sig=sgn, scale=1.0, pred=predn, radius_px=15.0, marg=15.0 + Ln / 2 + 4 * sgn + 4, det=detn, noise=1.0, stars=[], rank_sig=(2.0, 1.0))
    pn = dict(plate="SYN", survey="poss1_red", tot_along=1.0, tot_across=0.5, peak_snr=An["cands"][0]["peak_snr"] - 1.0) if An["cands"] else None
    n1 = null_control(pn, ctxn, places=12, offsets=offn) if pn else {}
    n2 = null_control(dict(pn, peak_snr=pn["peak_snr"] + 6.0), ctxn, places=12, offsets=offn) if pn else {}
    hit_at = sorted(tuple(h_["offset_arcsec"]) for h_ in n1.get("hit_places", []))
    want_at = sorted((round(dx_, 1), round(dy_, 1)) for dx_, dy_ in offn[:3])
    base = dict(peak_snr=5.0, along=0.1, across=0.1, tot_along=1.0, tot_across=1.0, other_dates=[], checks={})
    rs = [reportable_reasons(dict(base, null_control=nc_), None) for nc_ in
          (dict(places=20, hits=0, peak_snr=5.0), dict(places=20, hits=2, peak_snr=5.0), dict(places=6, hits=0, peak_snr=5.0), dict(error="x"), None)]
    rs_hi = reportable_reasons(dict(base, peak_snr=9.0), None)
    nc_says = [any("null control" in w_ or "noise can match" in w_ for w_ in r_) for r_ in rs]
    check("the null control for faint trails", n1.get("places") == 12 and n1.get("hits") == 3 and hit_at == want_at and n2.get("hits") == 0
          and nc_says == [False, True, True, True, True] and not any("null control" in w_ or "noise can match" in w_ for w_ in rs_hi),
          "hits at %s of 12 places (planted at 3), %s with a higher bar; reasons given: %s, none for a trail above S/N %.0f" % (
              n1.get("hits"), n2.get("hits"), nc_says, NULL_SNR_MAX))
    # 7. the same night with a fixed source that the catalog lacks, 0.8 star widths beyond the end of the red trail:
    #    it is fitted with the trail, the red position stays right within its (larger) error, and the plate is flagged
    tend = sky.RED["start"] + dt.timedelta(minutes=sky.RED["exp"])
    era, edec = sky.at(tend)
    rate = math.hypot(sky.DRA, sky.DDEC)
    era += 0.8 * 2.8 * 1.7 * sky.DRA / rate / 3600.0 / math.cos(math.radians(edec)); edec += 0.8 * 2.8 * 1.7 * sky.DDEC / rate / 3600.0
    res2 = _run_synthetic(_Sky(7, blend=(era, edec, 250.0)))
    p2 = res2["plates"]["poss1_red"]
    good = p2.get("status") == "ok" and bool(p2.get("blend")) and BLEND_FLAG in (p2.get("flag") or "") and p2.get("reportable") is False
    good = good and res2["plates"]["poss1_blue"].get("reportable") is False and any("red plate" in w for w in res2["plates"]["poss1_blue"].get("not_reportable_because", []))
    if good:
        tmid = sky.RED["start"] + dt.timedelta(minutes=sky.RED["exp"] / 2.0)
        tra, tdec = sky.at(tmid)
        dE = (p2["ra"] - tra) * math.cos(math.radians(tdec)) * 3600.0; dN = (p2["dec"] - tdec) * 3600.0
        good = math.hypot(dE, dN) < 3.0 * math.hypot(p2["rms_ra"], p2["rms_dec"]) + 0.3
    g2, r2 = score_result(res2, say=quiet, detail=True)
    check("a fixed source just beyond the end of the red trail", good and g2 and not r2,
          "red plate: %s; blend %s; position %s; scored %s" % (p2.get("status"), p2.get("blend", {}).get("shift"),
                                                               "%+.2f\" %+.2f\" (rms %.2f\" %.2f\")" % (dE, dN, p2["rms_ra"], p2["rms_dec"]) if p2.get("status") == "ok" else "none",
                                                               "PASS, not reportable" if g2 and not r2 else ("PASS" if g2 else "FAIL")))
    # 8. no object at all (far too faint), and a fixed source the catalog lacks at the red trail's middle: the peak there
    #    must not be measured as the object
    tmid = sky.RED["start"] + dt.timedelta(minutes=sky.RED["exp"] / 2.0)
    mra, mdec = sky.at(tmid)
    res3 = _run_synthetic(_Sky(7, blend=(mra, mdec, 700.0), bright=0.0))
    p3 = res3["plates"]["poss1_red"]
    check("a fixed source at the place of an object too faint to see", p3.get("status") != "ok" and "ra" not in p3 and not score_result(res3, say=quiet)
          and p3.get("reportable") is False and res3["plates"]["poss1_blue"].get("reportable") is False,
          "red plate: %s; set aside: %s" % (p3.get("status"), [fs["why"] for fs in p3.get("set_aside", [])]))
    # 9. a short blue trail with a fixed source the catalog lacks at its middle, twice the trail's ridge: the object must
    #    be kept (blended, not reportable) with a right position, not set aside
    bmid = sky.BLUE["start"] + dt.timedelta(minutes=sky.BLUE["exp"] / 2.0)
    bra, bdec = sky.at(bmid)
    res4 = _run_synthetic(_Sky(7, blend=(bra + 1.0 / 3600.0, bdec, 2000.0)))
    p4 = res4["plates"]["poss1_blue"]
    good = p4.get("status") == "ok" and bool(p4.get("blend")) and p4.get("reportable") is False
    txt = p4.get("status")
    if good:
        dE = (p4["ra"] - bra) * math.cos(math.radians(bdec)) * 3600.0; dN = (p4["dec"] - bdec) * 3600.0
        good = math.hypot(dE, dN) < 3.0 * math.hypot(p4["rms_ra"], p4["rms_dec"]) + 0.3
        txt = "ok, blended; position %+.2f\" %+.2f\" (rms %.2f\" %.2f\")" % (dE, dN, p4["rms_ra"], p4["rms_dec"])
    check("a fixed source twice the ridge on a short blue trail", good, "blue plate: %s; set aside: %s" % (txt, [fs["why"] for fs in p4.get("set_aside", [])]))
    # 10. a catalog star of G 20.8 on the end of the red trail: fitted with it, the position right within its errors
    era, edec = sky.at(tend)
    res5 = _run_synthetic(_Sky(7, cat_extra=(era, edec, 20.8)))
    p5 = res5["plates"]["poss1_red"]
    good = p5.get("status") == "ok"
    txt = p5.get("status")
    if good:
        tmid = sky.RED["start"] + dt.timedelta(minutes=sky.RED["exp"] / 2.0)
        tra, tdec = sky.at(tmid)
        dE = (p5["ra"] - tra) * math.cos(math.radians(tdec)) * 3600.0; dN = (p5["dec"] - tdec) * 3600.0
        good = math.hypot(dE, dN) < 3.0 * math.hypot(p5["rms_ra"], p5["rms_dec"]) + 0.3
        txt = "ok; position %+.2f\" %+.2f\" (rms %.2f\" %.2f\"), %d sources near the trail fitted with it" % (dE, dN, p5["rms_ra"], p5["rms_dec"], p5.get("n_near", 0))
    check("a faint catalog star on the end of the red trail", good, "red plate: %s" % txt)

    # SkyBoT asked twice (dev6, dev7): what only the wide cone lists inside the cone is added, with an error of at least
    # SKYBOT_WIDE_ERR; one object under two labels at one place counts once; a shared name at another place is another
    # object; nothing outside the cone is added, in any direction
    asked = []

    def fake_known(site, jd, ra, dec, radius):
        asked.append(radius)
        e = lambda num, name, xi, eta, err=1.0: dict(num=num, name=name, label=(num + " " + name).strip(), xi=xi, eta=eta, V=18.0, err=err, cls="MB", dra=20.0, ddec=5.0)  # noqa: E731
        if radius < SKYBOT_WIDE_ARCSEC:
            return [e("1000", "Alpha", 10.0, 10.0), e("", "2015 DA48", 100.0, 0.0), e("", "P/Encke", 300.0, 0.0)]
        return [e("1000", "Alpha", 10.0, 10.0), e("802424", "2015 DA48", 100.0, 0.0), e("", "P/Encke", 300.0, 0.0), e("439898", "2000 TG2", -12.0, -1.0),
                e("", "2019 WM39", 10.0, 10.0), e("9134", "Encke", -300.0, 200.0, 40.0), e("", "East", 2000.0, 0.0), e("", "West", -2000.0, 0.0),
                e("", "South", 0.0, -1500.0), e("", "Corner", 700.0, 700.0)]
    saved_k = pc.known_objects
    try:
        pc.known_objects = fake_known
        got_k = known_objects_wide("675", 2435000.5, 150.0, 10.0, 900.0)
        got_w = [k["label"] for k in got_k]
        asked_small = list(asked); del asked[:]
        got_big = [k["label"] for k in known_objects_wide("675", 2435000.5, 150.0, 10.0, 3600.0)]
    finally:
        pc.known_objects = saved_k
    errs = {k["label"]: (k.get("err"), k.get("err_skybot"), bool(k.get("skybot_wide_only"))) for k in got_k}
    check("SkyBoT asked with the cone and a wide one",
          got_w == ["1000 Alpha", "2015 DA48", "P/Encke", "439898 2000 TG2", "2019 WM39", "9134 Encke"] and asked_small == [900.0, SKYBOT_WIDE_ARCSEC]
          and errs["439898 2000 TG2"] == (SKYBOT_WIDE_ERR, 1.0, True) and errs["9134 Encke"] == (40.0, 40.0, True) and errs["1000 Alpha"] == (1.0, None, False)
          and len(got_big) == 10 and asked == [SKYBOT_WIDE_ARCSEC],
          "cone of 900\": %s (asked %s; errors %s); cone of 3600\": %d entries (asked %s)" % (got_w, asked_small, errs, len(got_big), asked))

    # known_near uses both answers: objects on and 30" from the trail that only the wide cone lists, the second within
    # reach only through SKYBOT_WIDE_ERR (15" + 3 x 12")
    def fake_near(site, jd, ra, dec, radius):
        if radius < SKYBOT_WIDE_ARCSEC:
            return []
        e = lambda num, name, xi, eta: dict(num=num, name=name, label=num + " " + name, xi=xi, eta=eta, V=18.0, err=1.0, cls="NEA>Apollo", dra=0.0, ddec=0.0)  # noqa: E731
        return [e("123", "Onthetrail", 0.0, 5.0), e("124", "Thirtyoff", 0.0, 30.0)]
    try:
        pc.known_objects = fake_near
        kn_ = known_near(dict(ra_chord_middle=150.0, dec_chord_middle=10.0, target="99999 Testobj", L_pred_arcsec=80.0),
                         dict(info=dict(site="675", mid=dt.datetime(1955, 1, 1, 8, 0), exp_min=50.0), u=(1.0, 0.0)))
    finally:
        pc.known_objects = saved_k
    cb = {k["name"]: k["could_be_it"] for k in kn_}
    check("known objects near the trail from the wide answer", cb == {"123 Onthetrail": True, "124 Thirtyoff": True}, "%s" % kn_)
    # a plate solution from fewer than pc.MIN_REF_STARS stars is not reportable (audit 5, m4)
    base_ = dict(along=0.1, across=0.1, tot_along=1.0, tot_across=0.5, peak_snr=12.0, other_dates=[])
    few_ = reportable_reasons(dict(base_, n_ref=pc.MIN_REF_STARS - 1), {})
    enough_ = reportable_reasons(dict(base_, n_ref=pc.MIN_REF_STARS), {})
    check("a plate solved from too few stars", any("fewer than %d" % pc.MIN_REF_STARS in w_ for w_ in few_)
          and not any("fewer than %d" % pc.MIN_REF_STARS in w_ for w_ in enough_), "%s / %s" % (few_, enough_))
    # catalogs stored for an older cutout are removed before the cutout is fetched again (dev5 check, minor)
    with tempfile.TemporaryDirectory() as td_:
        for f_ in ("poss1_red_gaia.npy", "poss1_red_gaia_color.npy", "poss1_red_gaia_faint.npy", "poss1_red.fits",
                   "poss1_blue_gaia.npy", "other_poss1_red_gaia.npy"):
            open(os.path.join(td_, f_), "w").write("x")
        gone_ = drop_catalog_caches(td_, "poss1_red")
        left_ = sorted(os.listdir(td_))
    check("stored catalogs dropped when a cutout is fetched again",
          sorted(gone_) == ["poss1_red_gaia.npy", "poss1_red_gaia_color.npy", "poss1_red_gaia_faint.npy"]
          and left_ == ["other_poss1_red_gaia.npy", "poss1_blue_gaia.npy", "poss1_red.fits"], "removed %s, left %s" % (gone_, left_))
    # ... and measure() itself does so before it fetches the cutout (release check, m2): catalogs stored without a
    # cutout that covers the trail are gone when the fetch is called
    class _Fetched(Exception):
        pass
    sky_c = _Sky(7); seen_c = {}
    saved_c = (pc.fetch_dss, pc.horizons_at)

    def fetch_c(survey, ra, dec, size, path=None):
        if size <= 1.0:                     # the header alone, as measure() first asks
            return sky_c.dss(survey, ra, dec, size, path=path)
        seen_c["files"] = sorted(os.listdir(os.path.dirname(path)))
        raise _Fetched()
    with tempfile.TemporaryDirectory() as td_:
        for f_ in ("poss1_red_gaia.npy", "poss1_red_gaia_color.npy", "poss1_red_gaia_faint.npy", "other_poss1_red_gaia.npy"):
            open(os.path.join(td_, f_), "w").write("x")
        try:
            pc.fetch_dss, pc.horizons_at = fetch_c, sky_c.horizons
            measure("poss1_red", "99999;", sky_c.RA0, sky_c.DEC0, td_)
        except _Fetched:
            pass
        finally:
            pc.fetch_dss, pc.horizons_at = saved_c
    got_c = seen_c.get("files")
    check("measure() drops the stored catalogs before it fetches a cutout",
          got_c is not None and not any(f_.startswith("poss1_red_gaia") for f_ in got_c) and "other_poss1_red_gaia.npy" in got_c,
          "files when the cutout was fetched: %s" % got_c)
    print("TRAILS SELF-TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--self-test"]:
        sys.exit(0 if self_test() else 1)
    elif len(a) == 6 and a[0] == "--run":
        try:
            run(a[1], a[2], float(a[3]), float(a[4]), a[5])
        except pc.TableError as e:
            sys.exit("STOPPED: %s" % e)
    elif len(a) in (2, 3) and a[0] == "--score" and len([x for x in a[1:] if not x.startswith("--")]) == 1 \
            and all(x in ("--blue-only", "--red-if-found") for x in a[1:] if x.startswith("--")):
        mode = "blue" if "--blue-only" in a else ("red-if-found" if "--red-if-found" in a else "both")
        folder = [x for x in a[1:] if not x.startswith("--")][0]
        good, rep_ = score_result(json.load(open(os.path.join(folder, "results.json"))), mode=mode, detail=True)
        sys.exit(0 if rep_ else (3 if good else 1))     # 0 pass and the pair reportable, 3 pass but not reportable (or one plate only), 1 fail
    else:
        print(__doc__)
        sys.exit(2)   # a usage error is not "reportable" (0)
