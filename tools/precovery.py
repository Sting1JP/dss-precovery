#!/usr/bin/env python3
"""precovery.py - look for a known, slow-moving object on old survey plates (Digitized Sky Survey scans).

Steps (each can be run alone; results go to output/precovery/<subject>/):
  --plan     ephemeris along the track; ask the DSS which plate covers each part of it and when it was taken;
             keep the plates whose date puts the object on that same plate.
  --fetch    for each kept plate: exact position at the plate's mid-exposure (JPL Horizons, plate site),
             a cutout of the target plate there, and cutouts of the same sky from the other surveys (other dates).
  --measure  astrometry refit to Gaia DR3 moved to the plate epoch; sources in the search box that are not
             Gaia stars and are not on the other-date plates; offsets from the prediction; magnitudes on POSS-I
             plates (tools/magnitudes.py); pictures to blink.
  (no step)  all three.
  --ades SETTINGS.json  after measuring, the report file for the Minor Planet Center (ADES PSV) with the reportable
             positions (tools/mpc_report.py).
  --self-test  synthetic plates; no network.

A subject is a file in targets/precovery/, or an object given with --object NAME --years FIRST LAST.

Python 3.9+, numpy, scipy, astropy, Pillow. Network: archive.stsci.edu (DSS), ssd.jpl.nasa.gov (Horizons),
gea.esac.esa.int (Gaia archive; when it cannot answer, the copy of Gaia DR3 at gaia.ari.uni-heidelberg.de),
ssp.imcce.fr (SkyBoT, for the known asteroids and comets on each plate).
"""
import argparse, csv, datetime as dt, hashlib, io, json, math, os, re, shutil, ssl, sys, time, urllib.parse, urllib.request

import numpy as np
from scipy import ndimage

import magnitudes
import mpc_report

try:  # no downloads by astropy itself; only astropy.io.fits is used
    from astropy.utils import data as _apdata, iers as _apiers
    _apdata.conf.allow_internet = False
    _apiers.conf.auto_download = False
except Exception:  # noqa
    pass

VERSION = "1.3.0"
HOSTS = {"archive.stsci.edu", "ssd.jpl.nasa.gov", "gea.esac.esa.int", "gaia.ari.uni-heidelberg.de", "ssp.imcce.fr"}
SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]{0,80}$")
UA = "dss-precovery/%s (+https://github.com/Sting1JP/dss-precovery)" % VERSION
SURVEYS = ["poss1_red", "poss1_blue", "phase2_gsc1", "poss2ukstu_red", "poss2ukstu_blue", "poss2ukstu_ir", "quickv"]
# telescope -> (site for the ephemerides, Horizons and SkyBoT; MPC code for reporting DSS measurements)
SITES = [("palomar", "675", "261"), ("uk 48", "413", "260"), ("uk schmidt", "413", "260"),
         ("siding", "413", "260"), ("eso", "809", "262")]

# ----------------------------------------------------------------------------------------------- utilities

def log(*a):
    print(*a, flush=True)


def _check_url(url):
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or u.hostname not in HOSTS:
        raise RuntimeError("refused: only HTTPS to %s (got %s)" % (", ".join(sorted(HOSTS)), url[:120]))


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context()), _SafeRedirect)


def http_get(url, tries=3, timeout=120, max_bytes=64 * 1024 * 1024):
    _check_url(url)
    last = None
    for k in range(tries):
        try:
            wait = MIN_REQUEST_INTERVAL - (time.time() - _LAST_REQUEST[0])
            if wait > 0:
                time.sleep(wait)
            _LAST_REQUEST[0] = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with _OPENER.open(req, timeout=timeout) as r:
                data = r.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise RuntimeError("answer larger than %d bytes" % max_bytes)
                return data
        except Exception as e:  # noqa
            last = e
            if "refused:" in str(e) or "larger than" in str(e):
                break
            time.sleep(3 * (k + 1))
    raise RuntimeError("GET failed after %d tries: %s (%s)" % (tries, url[:160], last))


def json_clean(x):
    """for writing standard JSON: NaN and infinities become null, numpy numbers plain numbers, tuples lists"""
    if isinstance(x, dict):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [json_clean(v) for v in x.tolist()]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write_json(path, obj):
    with open(path + ".part", "w") as f:
        json.dump(json_clean(obj), f, indent=1, default=str, allow_nan=False)
    os.replace(path + ".part", path)


def safe_name(s):
    """a file-name piece from header or subject text: anything odd becomes '_', then strictly checked"""
    t = re.sub(r"[^A-Za-z0-9_.+-]", "_", str(s).strip()).strip("._") or "x"
    t = t[:80]
    if not SAFE.match(t):
        raise ValueError("unsafe name %r" % s)
    return t


def disk_ok(path, need_bytes=2 * 1024 ** 3):
    free = shutil.disk_usage(path).free
    if free < need_bytes:
        raise RuntimeError("less than %.1f GB free on the disk of %s; stopping" % (need_bytes / 1024 ** 3, path))


def jd_from_datetime(t):
    return (t - dt.datetime(2000, 1, 1, 12, 0, 0)).total_seconds() / 86400.0 + 2451545.0


def datetime_from_jd(jd):
    return dt.datetime(2000, 1, 1, 12, 0, 0) + dt.timedelta(days=jd - 2451545.0)


def decyear(t):
    y0 = dt.datetime(t.year, 1, 1); y1 = dt.datetime(t.year + 1, 1, 1)
    return t.year + (t - y0).total_seconds() / (y1 - y0).total_seconds()


def tangent(ra, dec, ra0, dec0):
    """standard coordinates (arcsec) of ra,dec (deg) about ra0,dec0"""
    a = np.radians(ra); d = np.radians(dec); a0 = math.radians(ra0); d0 = math.radians(dec0)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cosc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


def untangent(xi, eta, ra0, dec0):
    x = np.radians(np.asarray(xi) / 3600.0); y = np.radians(np.asarray(eta) / 3600.0)
    a0 = math.radians(ra0); d0 = math.radians(dec0)
    rho = np.hypot(x, y); c = np.arctan(rho)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.where(rho == 0, d0, np.arcsin(np.cos(c) * np.sin(d0) + y * np.sin(c) * np.cos(d0) / np.where(rho == 0, 1, rho)))
        ra = a0 + np.arctan2(x * np.sin(c), rho * np.cos(d0) * np.cos(c) - y * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360.0, np.degrees(dec)

# ----------------------------------------------------------------------------------------- DSS plate header

def dss_pix2sky(h, x, y):
    """DSS plate solution. x,y are 1-based FITS pixels of the cutout. Checked against astropy on a real DSS file."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    X = x + h["CNPIX1"] - 0.5
    Y = y + h["CNPIX2"] - 0.5
    xm = (h["PPO3"] - h["XPIXELSZ"] * X) / 1000.0
    ym = (h["YPIXELSZ"] * Y - h["PPO6"]) / 1000.0
    A = [float(h.get("AMDX%d" % i, 0.0)) for i in range(1, 21)]
    B = [float(h.get("AMDY%d" % i, 0.0)) for i in range(1, 21)]
    r2 = xm ** 2 + ym ** 2
    xi = (A[0] * xm + A[1] * ym + A[2] + A[3] * xm ** 2 + A[4] * xm * ym + A[5] * ym ** 2 + A[6] * r2
          + A[7] * xm ** 3 + A[8] * xm ** 2 * ym + A[9] * xm * ym ** 2 + A[10] * ym ** 3 + A[11] * xm * r2 + A[12] * xm * r2 ** 2)
    eta = (B[0] * ym + B[1] * xm + B[2] + B[3] * ym ** 2 + B[4] * xm * ym + B[5] * xm ** 2 + B[6] * r2
           + B[7] * ym ** 3 + B[8] * ym ** 2 * xm + B[9] * ym * xm ** 2 + B[10] * xm ** 3 + B[11] * ym * r2 + B[12] * ym * r2 ** 2)
    xi = np.radians(xi / 3600.0); eta = np.radians(eta / 3600.0)
    ra0 = math.radians((h["PLTRAH"] + h["PLTRAM"] / 60.0 + h["PLTRAS"] / 3600.0) * 15.0)
    sg = -1.0 if str(h["PLTDECSN"]).strip() == "-" else 1.0
    de0 = math.radians(sg * (h["PLTDECD"] + h["PLTDECM"] / 60.0 + h["PLTDECS"] / 3600.0))
    t = math.tan(de0)
    ra = np.arctan2(xi / math.cos(de0), 1.0 - eta * t) + ra0
    dec = np.arctan(((eta + t) * np.cos(ra - ra0)) / (1.0 - eta * t))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def dss_sky2pix(h, ra, dec, x0=None, y0=None):
    """inverse of dss_pix2sky by Newton iteration (numeric Jacobian)"""
    ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float))
    nx, ny = h["NAXIS1"], h["NAXIS2"]
    x = np.full(ra.shape, (nx + 1) / 2.0 if x0 is None else x0)
    y = np.full(ra.shape, (ny + 1) / 2.0 if y0 is None else y0)
    rc, dc = dss_pix2sky(h, (nx + 1) / 2.0, (ny + 1) / 2.0)
    rc = float(rc); dc = float(dc)
    txi, teta = tangent(ra, dec, rc, dc)
    for _ in range(20):
        a, d = dss_pix2sky(h, x, y); xi, eta = tangent(a, d, rc, dc)
        a1, d1 = dss_pix2sky(h, x + 1, y); xi1, eta1 = tangent(a1, d1, rc, dc)
        a2, d2 = dss_pix2sky(h, x, y + 1); xi2, eta2 = tangent(a2, d2, rc, dc)
        J11 = xi1 - xi; J21 = eta1 - eta; J12 = xi2 - xi; J22 = eta2 - eta
        det = J11 * J22 - J12 * J21
        ex = txi - xi; ey = teta - eta
        dx = (J22 * ex - J12 * ey) / det; dy = (-J21 * ex + J11 * ey) / det
        x = x + dx; y = y + dy
        if np.all(np.hypot(dx, dy) < 1e-4):
            break
    return x, y


# POSS-I (Palomar, 1949-1958) plate dates and times, following D. Hill, "POSS Transients Re-examined" (2026,
# doi:10.5281/zenodo.23549537) and Palomar's observing log (VizieR VI/25):
#  * the header time is the exposure start, in hours and hundredths of an hour ("05:82" = 05:49:12 UT);
#  * the header date is usually the local evening date, one day before the UT date. Hill's corrected date for each
#    red (XE) plate is read from targets/precovery/poss1_red_dates_hill2026.csv; a blue (XO) plate takes the date of
#    the red plate with the same field and number;
#  * the written start is 0.6-1.2 min late: Hill's per-plate clock offset is used where his table has the plate,
#    otherwise the survey median of 0.8 min.
POSS1_CLOCK_MIN = 0.8
_POSS1_DATES = None
_POSS1_CLOCK = None
HILL_TABLES = ("poss1_red_dates_hill2026.csv", "poss1_red_times_hill2026.csv")
PALOMAR_LON = -116.8597        # degrees east, the 48-inch Schmidt (MPC code 675)
HA_ZERO_MIN = 0.3              # the check's own offset: OBSHA plus hour angle is +0.3 min in the median of 420 plates
HA_LIMIT_MIN = 1.97            # half the shift of a one-day date error (3.94 min): beyond it another date fits better
MIN_REQUEST_INTERVAL = 1.0     # seconds between archive requests
_LAST_REQUEST = [0.0]
BLUE_CLOCK_SIGMA_MIN = 0.4     # blue plates: written start as it stands; its uncertainty (header step 0.6 min, trails of 17 Nov 2026)
SOUTH_ROWS_TESTED = True       # southern-row plates are dated from the Palomar log; the Aten case passed (run 1, 17 Nov 2026)


def table_path(name):
    """a data table shipped with the tool, in targets/precovery/ next to tools/"""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "targets", "precovery", name)


# The rules for what may be reported, by the date they last changed. Results and prechecks carry it, and the trail
# mode's report is written only from files made under these rules: a version label alone does not tell them apart.
RULES = "2026-11-28c"
PALOMAR_LOG_TABLE = "palomar_log_vi25_hill2026.csv"
# SHA-256 of the tables this version ships (line ends read as LF). Plate dates and clocks come from them, and a table cut
# short or missing would give plausible wrong times, so a table that differs is refused (from 1.3.0).
TABLE_SHA256 = {
    "poss1_red_dates_hill2026.csv": "4e276fd22cedaa3fcf693887f63868347d78a3282981e05009d90e02e6a1613e",
    "poss1_red_times_hill2026.csv": "d1cb0b615492f4a519028b64187feb96c502b8d8718100e7841d9ad8c9a70bf8",
    PALOMAR_LOG_TABLE: "a4832d6286efede337c0b63f73250f9d5514a08ef79437d77e82299cdb106374",
}
_TABLES_OK = set()


class TableError(RuntimeError):
    pass


def checked_table(name, path=None):
    """the path of a shipped table, after checking that it is there and is the table this version ships"""
    p = path or table_path(name)
    if (name, p) in _TABLES_OK:
        return p
    if not os.path.exists(p):
        raise TableError("the table %s is missing (it ships with this tool in targets/precovery/)" % os.path.normpath(p))
    with open(p, "rb") as f:
        got = hashlib.sha256(f.read().replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()   # any line ends
    if got != TABLE_SHA256[name]:
        raise TableError("the table %s is not the one this version ships (cut short or changed); install the package again"
                         % os.path.normpath(p))
    _TABLES_OK.add((name, p))
    return p


def check_tables():
    """all three shipped tables are present and unchanged, or TableError"""
    for n in TABLE_SHA256:
        checked_table(n)


def poss1_block_offset(label):
    """Hill's rule from plate serial labels: days to add to the header date (None: not pinned down)"""
    if label <= 28 or 639 <= label <= 962 or 1611 <= label <= 1616:
        return 0
    if 30 <= label <= 637 or 968 <= label <= 1610 or 1617 <= label <= 1618:
        return 1
    return None


def load_poss1_dates(path=None):
    global _POSS1_DATES
    if _POSS1_DATES is not None and path is None:
        return _POSS1_DATES
    p = path or checked_table(HILL_TABLES[0])
    tab = {}
    if os.path.exists(p):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                reg = r.get("plate", "").strip()
                if not re.match(r"^XE\d{3}$", reg):
                    continue
                try:
                    lab = int(float(r["label"])) if r.get("label") else None
                except ValueError:
                    lab = None
                off = r.get("offset_days", "").strip()
                tab[reg] = dict(label=lab, header_date=r.get("header_date", "").strip(),
                                offset=(int(float(off)) if off else None), source=r.get("source", "").strip())
    _POSS1_DATES = tab
    return tab


_POSS1_LOG_ROWS = None
LOG_MATCH_DEG = 1.0            # a log row's field center within this of the header's plate center
LOG_BLUE_WINDOW_MIN = 180.0    # a blue plate's written start within this of its field's red start in the log


def load_poss1_log_rows(path=None):
    """the Palomar observing log (VizieR VI/25, Hill's copy) as rows: record number, plate number as written (spaces
    taken out, 'S30'), evening date, red start (local, PST, minutes after midnight), red exposure, field center (J2000)"""
    global _POSS1_LOG_ROWS
    if _POSS1_LOG_ROWS is not None and path is None:
        return _POSS1_LOG_ROWS
    p = path or checked_table(PALOMAR_LOG_TABLE)
    rows = []
    if os.path.exists(p):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    st = r.get("red_start_local", "").strip()
                    hh, mm = (int(v) for v in st.split(":")) if st else (None, None)
                    ex = r.get("red_exposure_min", "").strip()
                    rows.append(dict(rec=int(r["recno"]), plate=re.sub(r"\s+", "", r.get("plate_number", "")), evening=r.get("evening_date", "").strip(),
                                     start_min=(hh * 60 + mm) if st else None, exp=float(ex) if ex else None,
                                     ra=_parse_sexa(r.get("ra_j2000", ""), True), dec=_parse_sexa(r.get("dec_j2000", ""), False)))
                except (KeyError, ValueError):
                    continue
    _POSS1_LOG_ROWS = rows
    return rows


def plate_center(h):
    """the plate's center from the DSS header (degrees), or None"""
    try:
        ra = (float(h["PLTRAH"]) + float(h["PLTRAM"]) / 60.0 + float(h["PLTRAS"]) / 3600.0) * 15.0
        dec = float(h["PLTDECD"]) + float(h["PLTDECM"]) / 60.0 + float(h["PLTDECS"]) / 3600.0
        return ra, (-dec if str(h.get("PLTDECSN", "+")).strip() == "-" else dec)
    except (KeyError, TypeError, ValueError):
        return None


def match_log(h, written, label, region, blue):
    """the Palomar log row of this plate (the log lists red plates only). A red plate is tied by its field (the log
    row's center within LOG_MATCH_DEG of the header's plate center), its written start (the log's local start plus
    8 h, to the minute) and its exposure. A blue plate is tied by its field and the plate number its label implies,
    with its written start within LOG_BLUE_WINDOW_MIN of the red start. The log's plate number is the label's, except
    on the block of fields whose log record number equals the DSS region number, where it is one less (header E175 is
    the log's 174 in record 866); southern 'S' rows keep the label's number (ES30 is 'S 30'). Checked on 204 served
    red plates: 164 equal, 30 one less, 10 'S' rows equal. Returns (row, None) or (None, why)."""
    c = plate_center(h)
    if c is None:
        return None, "no plate center in the header"
    tod = written.hour * 60 + written.minute
    near = [r for r in load_poss1_log_rows() if np.isfinite(r["ra"]) and np.isfinite(r["dec"]) and
            math.hypot(((r["ra"] - c[0] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(c[1])), r["dec"] - c[1]) <= LOG_MATCH_DEG]
    if not near:
        return None, "no log row for this field"
    ms = re.match(r"^[EO]([SQ]?)0*(\d+)$", label)

    def number_fits(r):
        if not ms:
            return False
        if ms.group(1):
            return r["plate"] == "S" + ms.group(2)
        n = int(ms.group(2))
        return r["plate"] == str(n) or (r["rec"] == int(region[2:]) and r["plate"] == str(n - 1))

    def dmin(a, b):
        d = abs(a - b) % 1440
        return min(d, 1440 - d)
    if blue:
        hit = [r for r in near if number_fits(r) and r["start_min"] is not None and dmin((r["start_min"] + 480) % 1440, tod) <= LOG_BLUE_WINDOW_MIN]
    else:
        hit = [r for r in near if r["start_min"] is not None and dmin((r["start_min"] + 480) % 1440, tod) <= 1 and
               (r["exp"] is None or abs(r["exp"] - float(h.get("EXPOSURE", 0) or 0)) < 0.6)]
    if len(hit) != 1:
        return None, ("%d log rows of this field fit its %s" % (len(hit), "plate number and time" if blue else "start and exposure"))
    if not blue and not number_fits(hit[0]):
        return None, "the log row's plate number %s does not fit the label %s (record %d)" % (hit[0]["plate"], label, hit[0]["rec"])
    return hit[0], None


def log_row_by_plate(h, label, region):
    """the one log row of the plate's field with the plate number its label implies and the header's exposure, whatever
    its start, or None. For a red plate timed by Hill from asteroid trails, whose written start may differ from the
    log's: then only the start may differ (audit 4, follow-up check, finding 3)"""
    c = plate_center(h)
    ms = re.match(r"^[EO]([SQ]?)0*(\d+)$", label)
    if c is None or not ms:
        return None
    try:
        exp = float(h.get("EXPOSURE"))
    except (TypeError, ValueError):
        return None

    def number_fits(r):
        if ms.group(1):
            return r["plate"] == "S" + ms.group(2)
        n = int(ms.group(2))
        return r["plate"] == str(n) or (r["rec"] == int(region[2:]) and r["plate"] == str(n - 1))
    hit = [r for r in load_poss1_log_rows() if np.isfinite(r["ra"]) and np.isfinite(r["dec"]) and
           math.hypot(((r["ra"] - c[0] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(c[1])), r["dec"] - c[1]) <= LOG_MATCH_DEG
           and number_fits(r) and r["exp"] is not None and abs(r["exp"] - exp) < 0.6]
    return hit[0] if len(hit) == 1 else None


def hour_angle_diff(h, written):
    """header OBSHA (hours, sign opposite to the hour angle, whole minutes) plus the hour angle of the plate center at
    the written start, in minutes: near 0 when the header's date, time and hour angle agree; about 3.9 for a date one
    day off (the check's own median offset, HA_ZERO_MIN, is taken out). None when the header lacks what is needed."""
    try:
        obsha = float(h["OBSHA"]) * 60.0
        if not math.isfinite(obsha):        # a header 'nan' is no hour angle (follow-up check, finding 6)
            return None
        ra0 = math.radians((h["PLTRAH"] + h["PLTRAM"] / 60.0 + h["PLTRAS"] / 3600.0) * 15.0)
        de0 = math.radians((-1.0 if str(h.get("PLTDECSN", "+")).strip() == "-" else 1.0) * (h["PLTDECD"] + h["PLTDECM"] / 60.0 + h["PLTDECS"] / 3600.0))
    except (KeyError, TypeError, ValueError):
        return None
    jd = jd_from_datetime(written)
    T = (jd - 2451545.0) / 36525.0
    asec = math.radians(1.0 / 3600.0)   # precession from J2000 to the date (IAU 1976)
    zeta = (2306.2181 * T + 0.30188 * T * T + 0.017998 * T ** 3) * asec
    z = (2306.2181 * T + 1.09468 * T * T + 0.018203 * T ** 3) * asec
    th = (2004.3109 * T - 0.42665 * T * T - 0.041833 * T ** 3) * asec
    A = math.cos(de0) * math.sin(ra0 + zeta)
    B = math.cos(th) * math.cos(de0) * math.cos(ra0 + zeta) - math.sin(th) * math.sin(de0)
    ra = math.degrees(math.atan2(A, B) + z)
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T - T ** 3 / 38710000.0) % 360.0
    ha = ((gmst + PALOMAR_LON - ra + 540.0) % 360.0 - 180.0) * 4.0
    return obsha + ha - HA_ZERO_MIN


def load_poss1_clock(path=None):
    """Hill's per-plate times (targets/precovery/poss1_red_times_hill2026.csv): plate -> clock offset tau in minutes
    (true start = written start + tau), half its 16-84% range, on_line, and Hill's mid-exposure UT.
    The shipped table is checked first (checked_table); a path given by hand is read as it is, and no file there is an
    empty table."""
    global _POSS1_CLOCK
    if _POSS1_CLOCK is not None and path is None:
        return _POSS1_CLOCK
    p = path or checked_table(HILL_TABLES[1])
    tab = {}
    if os.path.exists(p):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                reg = r.get("plate", "").strip()
                if not re.match(r"^XE\d{3}$", reg):
                    continue
                try:
                    tau, q16, q84 = float(r["tau_median"]), float(r["tau_q16"]), float(r["tau_q84"])
                    ut = dt.datetime.fromisoformat(r["ut"].strip()[:26]) if r.get("ut") else None
                    n_on = int(float(r.get("on_line") or 0))
                except (KeyError, ValueError) as e:
                    raise ValueError("cannot read plate %s in %s (%s)" % (reg, p, e))
                tab[reg] = dict(tau=tau, sig=0.5 * (q84 - q16), on_line=n_on, ut=ut)
    _POSS1_CLOCK = tab
    return tab


def _split_dateobs(d, ut):
    """-> (date, hh, mm, ss, had_seconds) from DATE-OBS (ISO with or without seconds, or DD/MM/YY) and UT"""
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:T(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d*)?))?)?$", d)
    if m:
        y, mo, da = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None:
            return dt.date(y, mo, da), int(m.group(4)), int(m.group(5)), float(m.group(6) or 0.0), m.group(6) is not None
        d0 = dt.date(y, mo, da)
    else:
        m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})$", d)
        if not m:
            raise ValueError("cannot read DATE-OBS %r" % d)
        da, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        y = y + 1900 if y < 100 else y
        d0 = dt.date(y, mo, da)
    m = re.match(r"^(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d*)?))?$", ut)
    if not m:
        raise ValueError("no time of day (DATE-OBS %r, UT %r)" % (d, ut))
    return d0, int(m.group(1)), int(m.group(2)), float(m.group(3) or 0.0), m.group(3) is not None


def plate_info(h):
    """date/time of the plate, exposure, telescope -> dict (times as datetime UT).
    'start' is the corrected exposure start; 'time_note' says how the header was read; 'reportable' is False when
    the date or time convention is not established for this plate."""
    d = str(h.get("DATE-OBS", "")).strip()
    ut = str(h.get("UT", "") or "").strip()
    day, hh, mm, ss, _ = _split_dateobs(d, ut)
    flags = []
    reportable = True
    if ut and "T" in d:  # both carry a time of day: they must agree
        m_ = re.match(r"^(\d{1,2}):(\d{2})", ut)
        if not m_ or (int(m_.group(1)), int(m_.group(2))) != (hh, mm):
            raise ValueError("DATE-OBS %r and UT %r give different times" % (d, ut))
    try:
        exp = float(h["EXPOSURE"])  # minutes
    except (KeyError, TypeError, ValueError):
        raise ValueError("no EXPOSURE in the header")
    if not (0.0 < exp < 600.0):
        raise ValueError("EXPOSURE %r min is not plausible" % exp)
    tel = str(h.get("TELESCOP", "")).strip()
    region = str(h.get("REGION", "")).strip()
    label = str(h.get("PLTLABEL", "")).strip()
    site, mpc = None, None
    for key, s, m in SITES:
        if key in tel.lower():
            site, mpc = s, m
            break
    if site is None:
        raise ValueError("unknown telescope %r: no site or MPC code" % tel)
    epoch = h.get("EPOCH", None)
    if epoch is not None:  # EPOCH is computed from the header's own date and time (before any correction)
        try:
            t_hdr = dt.datetime(day.year, day.month, day.day) + dt.timedelta(hours=hh, minutes=mm, seconds=ss)
            t_hdr2 = dt.datetime(day.year, day.month, day.day) + dt.timedelta(hours=hh + mm / 100.0)
            if min(abs(float(epoch) - decyear(t_hdr)), abs(float(epoch) - decyear(t_hdr2))) > 0.0005:
                flags.append("EPOCH %.5f disagrees with DATE-OBS %s" % (float(epoch), d))
                reportable = False
        except Exception:  # noqa
            pass
    poss1 = "palomar" in tel.lower() and re.match(r"^X[EO]\d{3}$", region) is not None
    if poss1:
        if ss != 0.0:
            flags.append("POSS-I time has seconds %r (unexpected)" % ss)
        blue = region.startswith("XO")
        # the clock correction is the red plate's own (Hill 2026); a blue plate's written start is used as it stands
        clk = None if blue else load_poss1_clock().get(region)
        tau = 0.0 if blue else (clk["tau"] if clk else -POSS1_CLOCK_MIN)
        clock_sig = BLUE_CLOCK_SIGMA_MIN if blue else (clk["sig"] if clk else 0.6)
        # the header's hundredths of an hour are the log's whole minute, rounded: the written start is that minute.
        # Hill's per-plate offsets were measured from the header's decimal time, so they are added to it as it stands.
        decimal = dt.datetime(day.year, day.month, day.day) + dt.timedelta(hours=hh + mm / 100.0)
        written = dt.datetime(day.year, day.month, day.day) + dt.timedelta(minutes=round((hh + mm / 100.0) * 60.0))
        start = (decimal if clk else written) + dt.timedelta(minutes=tau)
        tab = load_poss1_dates()
        num = re.match(r"^[EO](\d+)", label)
        lab = int(num.group(1)) if num else None
        ent = tab.get("XE" + region[2:])
        off, src = None, ""
        if ent is not None:
            if lab is not None and ent["label"] is not None and ent["label"] != lab:
                flags.append("plate number %s differs from the red plate's %s in the date table" % (lab, ent["label"]))
                reportable = False
            if ent["header_date"] and ent["header_date"] != day.isoformat():
                flags.append("header date %s differs from the date table's %s" % (day.isoformat(), ent["header_date"]))
                reportable = False
            off, src = ent["offset"], "Hill 2026 (%s)" % ent["source"]
        # the Palomar log row of this exposure, tied by field and time (UT date = the log's evening date + 1 day)
        lrow, lwhy = match_log(h, written, label, region, blue)
        log_off = (dt.date.fromisoformat(lrow["evening"]) + dt.timedelta(days=1) - day).days if lrow is not None else None
        if ent is not None and lrow is not None and ent["offset"] is not None and log_off != ent["offset"]:
            flags.append("the date table's %+d d and the Palomar log's %+d d (record %d) differ" % (ent["offset"], log_off, lrow["rec"]))
            reportable = False
        if ent is not None and lrow is None and not (clk and clk["on_line"] >= 1 and clk["ut"] is not None
                                                     and log_row_by_plate(h, label, region) is not None):
            # Hill's table has the plate, but no log row of its field fits its start and exposure: the header's start or
            # exposure, or the log, is in doubt (audit 4, M1). The one exception: a red plate timed by Hill from asteroid
            # trails on it, whose mid-exposure is checked against his below, and which has a log row of its field with its
            # plate number and its exposure: then only the start differs from the log's, and Hill's trails time the plate
            # (his plate time comes from the header's exposure, so it cannot check that). The log's start is an hour or
            # more off on some such plates (XE733, XE484)
            flags.append("not tied to a Palomar log row (%s)" % lwhy)
            reportable = False
        if ent is None and lrow is not None:
            off, src = log_off, "Palomar log record %d, plate %s, tied by field and time" % (lrow["rec"], lrow["plate"])
            if log_off not in (0, 1):
                flags.append("header date %s is %+d d from the Palomar log's" % (day.isoformat(), log_off))
                reportable = False
            if lrow["plate"].startswith("S") and not SOUTH_ROWS_TESTED:
                flags.append("southern row: date from the Palomar log, not yet tested on a known answer")
                reportable = False
        elif ent is None and lab is not None:
            off, src = poss1_block_offset(lab), "Hill 2026 plate-number rule (field not in the table)"
            flags.append("header date %s is not confirmed by the Palomar log (%s)" % (day.isoformat(), lwhy))
            reportable = False
        if off is None:
            flags.append("POSS-I date not established (%s)" % (src or "no plate number"))
            reportable = False
            off = 1  # the usual case, so the plan can still look; never reported
        start = start + dt.timedelta(days=off)
        # the header's hour angle was written sometimes from the written start and sometimes from the true one (2001 EB's
        # red plate XE587 follows Hill's -7.7 min, XE621 the written start). It confirms the date when it fits the
        # adopted date under one of the two starts, and fits neither neighbouring date under either: a day moves it
        # by 3.94 min, so a large clock offset can leave two dates fitting, and then it cannot tell
        def ha_fit(dd):
            w_ = hour_angle_diff(h, written + dt.timedelta(days=off + dd))
            c_ = hour_angle_diff(h, start + dt.timedelta(days=dd))
            return None if w_ is None else (w_ if abs(w_) <= abs(c_) else c_), w_, c_
        had, had_w, had_c = ha_fit(0)
        if had is not None:
            nb = [dd for dd in (-1, 1) if abs(ha_fit(dd)[0]) < HA_LIMIT_MIN]
            if abs(had) >= HA_LIMIT_MIN:
                flags.append("header hour angle and written start differ by %+.1f min (%+.1f from the corrected start)" % (had_w, had_c))
                reportable = False
            elif nb and clk and clk["on_line"] >= 1:
                pass    # Hill's clock comes from asteroid trails on this very plate, which a wrong day could not fit: the date stands
            elif nb:
                flags.append("header hour angle fits the date %+d d as well (written %+.1f, corrected %+.1f min): it cannot confirm the date" % (nb[0], had_w, had_c))
                reportable = False
        else:
            flags.append("no header hour angle (OBSHA) to check the date and start against")   # audit 4, m1
            reportable = False
        if blue:
            csrc = "written start, no correction"
        elif clk:
            csrc = "Hill 2026 per-plate clock (this plate, on_line %d)" % clk["on_line"]
            if region.startswith("XE") and clk["ut"] is not None:
                dmid = (start + dt.timedelta(minutes=exp / 2.0) - clk["ut"]).total_seconds() / 60.0
                if abs(dmid) > 1.0:
                    flags.append("mid-exposure differs from Hill's plate time %s by %+.1f min" % (clk["ut"].isoformat()[:19], dmid))
                    reportable = False
        else:
            csrc = "survey median"
        clock_min, clock_src, clock_partner = tau, csrc, False   # each plate keeps its own clock: a blue plate its written start
        time_note = "POSS-I: hours+hundredths, start, clock %+.2f min (%s); date %+d d from %s" % (tau, csrc, off, src)
        if region.startswith("XE") and exp < 10:
            flags.append("red exposure %.1f min may be a slipped decimal (x10)" % exp)
            reportable = False
        if blue and exp < 5:
            flags.append("blue exposure %.1f min may be a slipped decimal (x10)" % exp)
            reportable = False
    else:
        clock_min = clock_src = clock_partner = None
        if mm > 59:
            raise ValueError("minutes %d > 59 in %r on a non-POSS-I plate: convention unknown" % (mm, d))
        t_hdr = dt.datetime(day.year, day.month, day.day) + dt.timedelta(hours=hh, minutes=mm, seconds=ss)
        if "uk schmidt" in tel.lower() or "uk 48" in tel.lower():
            # UK Schmidt DSS headers give the middle of the exposure (known-answer tests on Quaoar and Eris)
            start = t_hdr - dt.timedelta(minutes=exp / 2.0)
            time_note = "UK Schmidt: header time read as MID-exposure (not marked reportable)"
        else:
            start = t_hdr
            time_note = "read as UT hours:minutes, exposure start (not checked against a known answer)"
        reportable = False
    return dict(start=start, mid=start + dt.timedelta(minutes=exp / 2.0), exp_min=exp, telescope=tel, site=site,
                mpc=mpc, plate=safe_name("%s_%s" % (region, str(h.get("PLATEID", "")).strip())),
                label=label, flag="; ".join(flags), time_note=time_note, reportable=reportable,
                header_dateobs=d, clock_sigma_min=(clock_sig if poss1 else None), clock_min=clock_min,
                clock_source=clock_src, clock_from_partner=clock_partner,
                hour_angle_diff_min=(round(had, 2) if poss1 and had is not None else None),
                log_record=(lrow["rec"] if poss1 and lrow is not None else None))

def comparison_info(h):
    """plate_info() for an other-date (comparison) plate. A comparison only needs its date to within a day, so a
    plate whose telescope or time convention is not established for reporting (e.g. POSS-II, 'Oschin Schmidt - D')
    is still used, dated by the header's EPOCH (decimal year) or else by the date in DATE-OBS. Never reportable;
    raises if neither gives a date."""
    info = _comparison_info(h)
    em = str(h.get("EMULSION", "")).strip().upper().replace(" ", "")
    tel = str(h.get("TELESCOP", "")).lower()
    first = 1983 if "oschin" in tel else 1973      # POSS-II from 1985; the UK Schmidt surveys from 1973-75
    if (em in ("IIIAJ", "IIIAF", "IVN") or "oschin" in tel) and info["mid"].year < first:
        info["flag"] = ((info["flag"] + "; ") if info["flag"] else "") + \
            "header date %s implausible for a %s plate (%s); used only as a comparison" % (
                info["mid"].isoformat()[:10], h.get("EMULSION", "POSS-II"),
                "survey of 1985-2000" if first == 1983 else "the UK Schmidt surveys began in 1973")
    return info


def _comparison_info(h):
    try:
        return plate_info(h)
    except ValueError as e:
        mid, how = None, ""
        try:
            ep = float(h.get("EPOCH", None))
            if 1900.0 < ep < 2100.0:
                y = int(ep); y0 = dt.datetime(y, 1, 1); y1 = dt.datetime(y + 1, 1, 1)
                mid = y0 + dt.timedelta(seconds=(ep - y) * (y1 - y0).total_seconds())
                how = "the header EPOCH %.4f" % ep
        except (TypeError, ValueError):
            pass
        if mid is None:
            try:
                day, hh, mm, ss, _ = _split_dateobs(str(h.get("DATE-OBS", "")).strip(), str(h.get("UT", "") or "").strip())
            except ValueError:
                raise e
            if not (1900 < day.year < 2100):
                raise e
            frac = (hh + mm / 60.0 + ss / 3600.0) if mm <= 59 else (hh + mm / 100.0)
            mid = dt.datetime(day.year, day.month, day.day) + dt.timedelta(hours=min(frac, 23.99))
            how = "the DATE-OBS date"
        try:
            exp = float(h.get("EXPOSURE", 0.0) or 0.0)
        except (TypeError, ValueError):
            exp = 0.0
        return dict(start=mid, mid=mid, exp_min=exp, telescope=str(h.get("TELESCOP", "")).strip(), site=None, mpc=None,
                    plate=safe_name("%s_%s" % (str(h.get("REGION", "")).strip(), str(h.get("PLATEID", "")).strip())),
                    label=str(h.get("PLTLABEL", "")).strip(), flag="comparison only (%s)" % e,
                    time_note="dated by %s (comparison only)" % how, reportable=False,
                    header_dateobs=str(h.get("DATE-OBS", "")).strip())

# --------------------------------------------------------------------------------------------- the network

DSS_RETRY_WAIT = 10.0  # seconds before asking again after an error page (the archive answers so when busy)


def dss_page(raw):
    """the DSS archive's answer when it is not an image: ('none', text) for its page saying that the survey has no
    plate here ('Calibration and image data not available for field', with an empty plate list), ('error', text)
    for anything else (busy, out of memory or disk, maintenance, a bad request)"""
    txt = raw.decode("latin-1", "replace")
    plain = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", txt)).strip()
    m = re.search(r"\n-{4}[ -]+\n(.*?)FATAL ERROR", txt, re.S)
    if "Calibration and image data not available for field" in txt and m and not m.group(1).strip():
        return "none", plain
    return "error", plain


def fetch_dss(survey, ra, dec, size_arcmin, path=None, tries=3):
    """a DSS cutout (astropy HDU), or None where the survey has no plate; an error page from the archive is asked
    again, and raises if it stays"""
    if survey not in SURVEYS:
        raise ValueError("unknown survey %r" % survey)
    size_arcmin = min(float(size_arcmin), 60.0)  # the DSS limit
    # position in decimal degrees, which avoids sexagesimal rounding
    q = urllib.parse.urlencode(dict(v=survey, r="%.6f" % (ra % 360.0), d="%.6f" % dec, e="J2000",
                                    h="%.2f" % size_arcmin, w="%.2f" % size_arcmin, f="fits", c="none"))
    for k in range(tries):
        raw = http_get("https://archive.stsci.edu/cgi-bin/dss_search?" + q)
        if raw[:6] == b"SIMPLE":
            break
        kind, text = dss_page(raw)
        if kind == "none":
            return None
        if k == tries - 1:
            raise RuntimeError("DSS %s at %.5f %+.5f: the archive answered with an error page, not an image, %d times: %s"
                               % (survey, ra, dec, tries, text[:300]))
        time.sleep(DSS_RETRY_WAIT * (k + 1))
    from astropy.io import fits
    hdu = fits.open(io.BytesIO(raw))[0]
    if hdu.data is None or "CNPIX1" not in hdu.header or "AMDX1" not in hdu.header:
        raise RuntimeError("DSS %s at %.5f %+.5f: a FITS answer without an image or a plate solution" % (survey, ra, dec))
    if path:
        with open(path + ".part", "wb") as f:
            f.write(raw)
        os.replace(path + ".part", path)
    return hdu


def horizons_at(command, site, jd_ut, cache=None):
    """astrometric RA/Dec (ICRF), rates, V, 3-sigma at one UT time, from the given site code."""
    key = "%s|%s|%.6f" % (command, site, jd_ut)
    if cache is not None and key in cache:
        return cache[key]
    q = urllib.parse.urlencode({
        "format": "text", "COMMAND": "'%s'" % command, "OBJ_DATA": "'NO'", "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'OBSERVER'", "CENTER": "'%s@399'" % site,
        "START_TIME": "'JD %.6f'" % jd_ut, "STOP_TIME": "'JD %.6f'" % (jd_ut + 0.001), "STEP_SIZE": "'1 m'",
        "TIME_TYPE": "'UT'", "QUANTITIES": "'1,3,9,36,37'", "ANG_FORMAT": "'DEG'", "CSV_FORMAT": "'YES'",
        "EXTRA_PREC": "'YES'"})
    txt = http_get("https://ssd.jpl.nasa.gov/api/horizons.api?" + q).decode("utf-8", "replace")
    out = parse_horizons_first(txt)
    if cache is not None:
        cache[key] = out
    return out


def parse_horizons_first(txt):
    """columns by header name; the 3-sigma ellipse: SMAA, SMIA (arcsec) and Theta, the angle from +RA toward +Dec
    (Horizons: 'clockwise angle from the direction of increasing RA ... in the direction of increasing DEC')"""
    if "$$SOE" not in txt or "$$EOE" not in txt:
        raise RuntimeError("Horizons: no ephemeris\n" + txt[-800:])
    head = txt.split("$$SOE")[0].strip().splitlines()
    hdr = [l for l in head if "R.A." in l and "Date" in l]
    if not hdr:
        raise RuntimeError("Horizons: no column header")
    names = [v.strip() for v in hdr[-1].split(",")]
    row = txt.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()[0]
    p = [v.strip() for v in row.split(",")]
    col = {n: p[i] for i, n in enumerate(names) if n and i < len(p)}

    def num(prefix):
        for n, v in col.items():
            if n.startswith(prefix):
                try:
                    return float(v)
                except ValueError:
                    return float("nan")
        return float("nan")
    tm = re.search(r"Target body name:\s*(.*?)\s*\{source", txt)
    return dict(ra=num("R.A."), dec=num("DEC"), dra=num("dRA*cosD"), ddec=num("d(DEC)/dt"), V=num("APmag"),
                ra3=num("RA_3sigma"), dec3=num("DEC_3sigma"), smaa=num("SMAA_3sig"), smia=num("SMIA_3sig"),
                theta=num("Theta"), target=tm.group(1).strip() if tm else "")


def horizons_track(command, start, stop, step="5 d"):
    q = urllib.parse.urlencode({
        "format": "text", "COMMAND": "'%s'" % command, "OBJ_DATA": "'NO'", "MAKE_EPHEM": "'YES'",
        "EPHEM_TYPE": "'OBSERVER'", "CENTER": "'500@399'", "START_TIME": "'%s'" % start, "STOP_TIME": "'%s'" % stop,
        "STEP_SIZE": "'%s'" % step, "QUANTITIES": "'1,9,23,36'", "ANG_FORMAT": "'DEG'", "CSV_FORMAT": "'YES'"})
    txt = http_get("https://ssd.jpl.nasa.gov/api/horizons.api?" + q).decode("utf-8", "replace")
    if "$$SOE" not in txt or "$$EOE" not in txt:
        raise RuntimeError("Horizons: no ephemeris\n" + txt[-800:])
    tm = re.search(r"Target body name:\s*(.*?)\s*\{source", txt)
    rows = []
    for line in txt.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        p = [v.strip() for v in line.split(",")]
        t = dt.datetime.strptime(p[0][:17], "%Y-%b-%d %H:%M")
        rows.append(dict(t=t, ra=float(p[3]), dec=float(p[4]), V=float(p[5]), elong=float(p[7]),
                         ra3=float(p[9]), dec3=float(p[10]), target=tm.group(1).strip() if tm else ""))
    return rows


GAIA_CAP = 300000
# Gaia DR3 is asked of ESA's archive first, and when that fails or answers with something other than the table (as during
# its maintenance), of the copy of Gaia DR3 at the Astronomisches Rechen-Institut, Heidelberg, with the same query
# (from 1.3.0). A server that failed is asked last for the rest of the run. Each table is put in source_id order, so
# both servers give the same array (they return the rows in different orders).
GAIA_TAP = (("ESA", "https://gea.esac.esa.int/tap-server/tap/sync"),
            ("ARI", "https://gaia.ari.uni-heidelberg.de/tap/sync"))
GAIA_COLUMNS = ("source_id", "ra", "dec", "pmra", "pmdec", "phot_g_mean_mag", "bp_rp")
GAIA_ANSWERS = {}       # server -> Gaia tables used from it in this process
_GAIA_FAILED = set()    # servers that failed in this process and have not answered since


def gaia_answers_since(before):
    """the Gaia tables used from each server since the copy `before` of GAIA_ANSWERS was taken (for results.json)"""
    return {k: v - before.get(k, 0) for k, v in GAIA_ANSWERS.items() if v - before.get(k, 0)}


def gaia_table(ans):
    """a server's CSV answer read as the Gaia table: (rows, None), the rows (ra, dec, pmra, pmdec, G, BP-RP; nan where
    empty) in source_id order; or (None, the reason it is not the table). Not the table: an answer that does not start
    with the header of GAIA_COLUMNS, that the CSV reader cannot read, or with a row that has another number of fields (cut
    short, or an error line), a source_id that is not a number, or no position. (A CSV answer has no end mark: one cut
    exactly at the end of a row, or inside its last field, cannot be told from a whole one.)"""
    try:
        return _gaia_table(ans)
    except csv.Error as e:
        return None, "not readable as CSV (%s)" % str(e)[:100]


def _gaia_table(ans):
    if not ans.startswith("source_id"):
        return None, "unexpected answer %r" % ans[:200]
    rd = csv.reader(io.StringIO(ans))
    head = [c.strip() for c in next(rd)]
    if not set(GAIA_COLUMNS) <= set(head):
        return None, "unexpected answer %r" % ans[:200]
    ix = [head.index(c) for c in GAIA_COLUMNS]
    rows = []
    for n, r in enumerate(rd, 2):
        if not r:
            continue
        if len(r) != len(head):
            return None, "line %d has %d fields, not %d (%r)" % (n, len(r), len(head), ",".join(r)[:100])
        try:
            sid = int(r[ix[0]])
        except ValueError:
            return None, "line %d: source_id %r" % (n, r[ix[0]][:40])
        v = []
        for i in ix[1:]:
            try:
                v.append(float(r[i]))
            except ValueError:
                v.append(float("nan"))
        if not (math.isfinite(v[0]) and math.isfinite(v[1])):
            return None, "line %d has no position (%r)" % (n, ",".join(r)[:100])
        rows.append((sid, v))
    rows.sort(key=lambda t: t[0])
    return [v for _, v in rows], None


def gaia_query(adql):
    """rows (ra, dec, pmra, pmdec, G, BP-RP; nan where empty), in source_id order, for an ADQL query selecting
    GAIA_COLUMNS from gaiadr3.gaia_source. Asks the servers of GAIA_TAP in turn until one answers with that table (see
    gaia_table); raises when none does, or when the table reaches the row cap (the other server is not asked then)"""
    q = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=adql, MAXREC=str(GAIA_CAP)))
    order = [t for t in GAIA_TAP if t[0] not in _GAIA_FAILED] + [t for t in GAIA_TAP if t[0] in _GAIA_FAILED]
    errs, rows = [], None
    for name, url in order:
        try:
            rows, why = gaia_table(http_get(url + "?" + q).decode("utf-8", "replace"))
        except RuntimeError as e:
            rows, why = None, str(e)
        if rows is not None:
            break
        errs.append("%s: %s" % (name, why))
        if name not in _GAIA_FAILED or len(errs) == len(order):
            log("  Gaia: %s did not answer with the table (%s)%s" % (name, why[:160], "; asking %s" % order[len(errs)][0]
                                                                     if len(errs) < len(order) else ""))
        _GAIA_FAILED.add(name)
    if rows is None:
        raise RuntimeError("Gaia archive: no server answered with the table (%s)" % "; ".join(errs))
    _GAIA_FAILED.discard(name)
    if len(rows) >= GAIA_CAP:
        raise RuntimeError("Gaia query hit the %d-row cap; refusing a truncated star list" % GAIA_CAP)
    GAIA_ANSWERS[name] = GAIA_ANSWERS.get(name, 0) + 1
    return np.array(rows, float).reshape(-1, 6)


def gaia_cone(ra, dec, radius_deg, gmax=21.0):
    """every Gaia DR3 source in the cone (with or without proper motion): ra, dec, pmra, pmdec, G, BP-RP (nan where
    Gaia has none); refuses a result at the row cap"""
    adql = ("SELECT TOP %d source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp FROM gaiadr3.gaia_source "
            "WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',%.7f,%.7f,%.5f)) "
            "AND (phot_g_mean_mag < %.2f OR phot_g_mean_mag IS NULL)" % (GAIA_CAP, ra, dec, radius_deg, gmax))
    return gaia_query(adql)


def gaia_faint_cone(ra, dec, radius_deg, gmin=21.0):
    """the Gaia DR3 sources of G >= gmin in the cone, which gaia_cone leaves out (same columns): for the magnitude
    calibration's rule that no other Gaia source lies near a calibration star"""
    adql = ("SELECT TOP %d source_id, ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp FROM gaiadr3.gaia_source "
            "WHERE 1=CONTAINS(POINT('ICRS',ra,dec), CIRCLE('ICRS',%.7f,%.7f,%.5f)) AND phot_g_mean_mag >= %.2f"
            % (GAIA_CAP, ra, dec, radius_deg, gmin))
    return gaia_query(adql)


def gaia_at_epoch(cat, year):
    """Gaia DR3 (epoch 2016.0) moved to the plate epoch. Columns: ra, dec, G (21 where Gaia has none), has_pm (1/0),
    BP-RP (nan where Gaia has no G or no color, or the catalog has no color column).
    Sources without proper motion stay at their 2016 position (they are still stars to reject; not references)."""
    has = np.isfinite(cat[:, 2]) & np.isfinite(cat[:, 3])
    dty = year - 2016.0
    pmra = np.where(has, cat[:, 2], 0.0); pmde = np.where(has, cat[:, 3], 0.0)
    dec = cat[:, 1] + pmde * dty / 3.6e6
    ra = cat[:, 0] + pmra * dty / 3.6e6 / np.cos(np.radians(cat[:, 1]))
    g = np.where(np.isfinite(cat[:, 4]), cat[:, 4], 21.0)
    bprp = cat[:, 5] if cat.shape[1] > 5 else np.full(len(cat), np.nan)
    bprp = np.where(np.isfinite(cat[:, 4]), bprp, np.nan)
    return np.column_stack([ra, dec, g, has.astype(float), bprp])


SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
SKYBOT_RETRY_WAIT = 10.0  # seconds; SkyBoT now and then answers a good request with an error, and the same works later


def known_objects(site, jd_ut, ra, dec, radius_arcsec):
    """SkyBoT (LTE, Paris Observatory; formerly IMCCE): the asteroids, comets and planets (dates 1889-2060) in a cone
    around ra, dec at jd_ut, seen from the given observatory code. A list of dicts (num, name, label, xi and eta: the
    offsets in arcsec east and north of ra, dec; V, err: position error in arcsec; cls; dra, ddec: motion in arcsec/h
    east and north), or raises"""
    rs = int(min(math.ceil(radius_arcsec), 36000))
    q = urllib.parse.urlencode({"-ep": "%.6f" % jd_ut, "-ra": "%.6f" % (ra % 360.0), "-dec": "%.6f" % dec,
                                "-rs": "%d" % rs, "-mime": "votable", "-output": "all", "-observer": site,
                                "-filter": "0", "-objFilter": "111", "-from": "dss-precovery"})
    for attempt in range(3):
        try:
            rows = parse_skybot(http_get(SKYBOT_URL + "?" + q), expect=(jd_ut, ra % 360.0, dec, rs))
            break
        except RuntimeError as e:
            if attempt == 2:
                raise RuntimeError("%s (3 tries)" % e)
            time.sleep(SKYBOT_RETRY_WAIT * (attempt + 1))
    found = []
    for k in rows:
        xi, eta = tangent(np.array([k["ra"]]), np.array([k["dec"]]), ra, dec)
        found.append(dict(k, xi=float(xi[0]), eta=float(eta[0])))
    return found


def _num(v):
    try:
        x = float(str(v).strip())
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


SKYBOT_NONE = "No solar system object was found"


def parse_skybot(raw, expect=None):
    """SkyBoT's cone-search answer as a VOTable (-mime=votable) -> list of dicts (num, name, label "num name", ra, dec,
    V, err, cls, dra, ddec). SkyBoT's 'No solar system object was found' with an empty table is an empty list; any
    other answer without rows, or one that echoes another epoch or cone than expect=(jd, ra, dec, radius), is an
    error, never 'no objects'."""
    import xml.etree.ElementTree as ET
    data = raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        raise RuntimeError("SkyBoT: not a VOTable: %r" % data.strip()[:200])

    def tag(e):
        return e.tag.rsplit("}", 1)[-1]

    def kids(e, name):
        return [k for k in e if tag(k) == name]

    def status(e):
        for k in kids(e, "INFO"):
            if k.get("name") == "QUERY_STATUS":
                return k.get("value", ""), (k.text or "").strip()
        return None, ""
    if tag(root) != "VOTABLE":
        raise RuntimeError("SkyBoT: not a VOTable: %r" % data.strip()[:200])
    st, msg = status(root)
    if st != "OK":
        raise RuntimeError("SkyBoT: query status %s %s" % (st, msg[:200]))
    if expect is not None:  # the answer must be for the epoch and cone asked
        info = {k.get("ID"): k.get("value", "") for k in kids(root, "INFO")}
        m = re.match(r"^\s*([0-9.]+)\s*([+-][0-9.]+)\s*,\s*rs=([0-9.]+)\s*$", info.get("reqTarget", ""))
        ep = _num(info.get("reqEpoch"))
        if not (m and abs(ep - expect[0]) < 1e-5 and abs(float(m.group(1)) - expect[1]) < 1e-5
                and abs(float(m.group(2)) - expect[2]) < 1e-5 and abs(float(m.group(3)) - expect[3]) < 0.5):
            raise RuntimeError("SkyBoT: the answer is for epoch %r, cone %r, not the one asked (%s)"
                               % (info.get("reqEpoch"), info.get("reqTarget"), expect))
    res = kids(root, "RESOURCE")
    tabs = kids(res[0], "TABLE") if len(res) == 1 else []
    if len(tabs) != 1:
        raise RuntimeError("SkyBoT: expected one table, got %d resources and %d tables" % (len(res), len(tabs)))
    t = tabs[0]
    datas = kids(t, "DATA")
    if len(datas) != 1 or len(kids(datas[0], "TABLEDATA")) != 1 or len(datas[0]) != 1:
        raise RuntimeError("SkyBoT: the table has no TABLEDATA part")
    trs = kids(kids(datas[0], "TABLEDATA")[0], "TR")
    if t.get("nrows") is None or int(t.get("nrows")) != len(trs):
        raise RuntimeError("SkyBoT: nrows=%s but %d rows" % (t.get("nrows"), len(trs)))
    rst, rmsg = status(res[0])
    if rst == "ERROR" and rmsg.startswith(SKYBOT_NONE) and not trs:
        return []
    if rst not in (None, "OK"):
        raise RuntimeError("SkyBoT: %s %s" % (rst, rmsg[:200]))
    if not trs:
        raise RuntimeError("SkyBoT: no rows, and not SkyBoT's 'nothing found' answer")
    fields = [f.get("ID") or f.get("name") or "" for f in kids(t, "FIELD")]
    col = {f.lower(): i for i, f in enumerate(fields)}
    miss = [k for k in ("num", "name", "ra", "de", "class", "magv", "errpos", "dracosdec", "ddec") if k not in col]
    if miss:
        raise RuntimeError("SkyBoT: no %s column (columns %s)" % (", ".join(miss), fields))
    out = []
    for tr in trs:
        v = [(td.text or "").strip() for td in kids(tr, "TD")]
        if len(v) != len(fields):
            raise RuntimeError("SkyBoT: a row with %d values for %d columns" % (len(v), len(fields)))
        get = lambda k: v[col[k]] if k in col else ""  # noqa: E731
        num = "" if get("num").lower() in ("", "-", "none", "null", "nan") else get("num")
        name = get("name")
        label = (num + " " + name).strip() if name != num else num
        kra, kdec = _parse_sexa(get("ra"), True), _parse_sexa(get("de"), False)
        if not label or not (np.isfinite(kra) and np.isfinite(kdec)):
            raise RuntimeError("SkyBoT: unreadable row (name %r, RA %r, Dec %r)" % (label, get("ra"), get("de")))
        out.append(dict(num=num, name=name, label=label, ra=kra, dec=kdec, V=_num(get("magv")), err=_num(get("errpos")),
                        cls=get("class"), dra=_num(get("dracosdec")), ddec=_num(get("ddec"))))
    return out


_DESIG = re.compile(r"^(?:(1[89]\d\d|20\d\d) ?([A-Z]{2}\d*)|(\d{4}) (P-L|T-[123]))$", re.I)


def _desig(s):
    """'2026 ED138', '2026ed138', '2040 P-L', '1125 t-2' -> the designation as printed ('2026 ED138'); else None"""
    m = _DESIG.match(re.sub(r"\s+", " ", str(s)).strip())
    if not m:
        return None
    return ("%s %s" % (m.group(1), m.group(2)) if m.group(1) else "%s %s" % (m.group(3), m.group(4))).upper()


def _norm_name(s):
    s = re.sub(r"\s+", " ", str(s)).strip()
    return (_desig(s) or s).lower()


def name_keys(names):
    """(numbers, names) that identify an object, from strings such as '50000', 'Quaoar', '2002 LM60',
    '(50000) Quaoar' or Horizons' '50000 Quaoar (2002 LM60)'; a designation such as '2026 ED138' is a name, not
    number 2026"""
    nums, nams = set(), set()
    for s in names:
        s = re.sub(r"\s+", " ", str(s or "")).strip()
        for part in re.findall(r"\(([^)]*)\)", s):
            part = part.strip()
            (nums if part.isdigit() else nams).add(str(int(part)) if part.isdigit() else _norm_name(part))
        rest = re.sub(r"\([^)]*\)", " ", s).strip()
        rest = re.sub(r"\s+", " ", rest)
        if not rest:
            continue
        m = re.match(r"^(\d+)(?: (.+))?$", rest)
        if _desig(rest) or not m:
            nams.add(_norm_name(rest))
        else:
            nums.add(str(int(m.group(1))))
            if m.group(2):
                nams.add(_norm_name(m.group(2)))
    nams.discard("")
    return nums, nams


def _is_target(k, keys):
    """by number, or by name or designation. SkyBoT also lists some objects as comets, with the comet's name in the
    number column: (60558) Echeclus comes back as '60558 | Echeclus' and as 'P/Echeclus | 174P'; both are the target."""
    nums, nams = keys
    num, nm = str(k.get("num", "") or ""), str(k.get("name", "") or "")
    if num.isdigit() and num.lstrip("0") in nums:
        return True
    return any(_norm_name(re.sub(r"^\d*[PCDXI]/", "", x)) in nams for x in (nm, num) if x)


def _is_comet(k):
    return "comet" in str(k.get("cls", "")).lower() or bool(re.match(r"^(\d+[PCDXI]\b|[PCDXI]/)", str(k.get("name", ""))))


def _trail_distance(x, y, k, exp_min):
    """distance (arcsec) from x, y to the object's path during the exposure (to its mid-exposure place if no motion)"""
    h = exp_min / 120.0  # half the exposure in hours
    vx, vy = k.get("dra", float("nan")), k.get("ddec", float("nan"))
    if not (np.isfinite(vx) and np.isfinite(vy)) or h <= 0:
        return math.hypot(x - k["xi"], y - k["eta"])
    ax, ay = k["xi"] - vx * h, k["eta"] - vy * h
    bx, by = k["xi"] + vx * h, k["eta"] + vy * h
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 == 0 else min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / L2))
    return math.hypot(x - ax - u * dx, y - ay - u * dy)


KNOWN_MIN_RADIUS = 10.0    # arcsec: a source this close to a well-placed known object's path is that object
KNOWN_SHARP_ERR = 5.0      # arcsec: objects placed better than this (3 sigma 15") reject sources outright
KNOWN_MAX_ERR = 200.0      # arcsec: objects placed worse than this could be anywhere and are only listed
KNOWN_FAINT_MARGIN = 2.0   # mag: an asteroid predicted fainter than the source by more than this is not the source
KNOWN_CONE_MARGIN = 3.0 * KNOWN_MAX_ERR  # arcsec added to the box's half-diagonal for the SkyBoT cone


def known_object_verdicts(cands, known, keys, exp_min, pred_V=float("nan"), pred_cov=None):
    """the known objects from known_objects() against the sources in the box.
    - The target is the entry whose number, or name or designation, is in keys (from name_keys). If none is, an
      object whose place and brightness fit the prediction (within 3 sigma of it, its own error, at least 10"/3, added
      to the prediction's covariance pred_cov; V within 2 mag of pred_V) may be the target under another name: it
      rejects nothing ('possible').
    - Each source is compared with each other object's path during the exposure. An asteroid placed to 5" or better
      (or with no error given) rejects the sources within max(10", 3 x error) of its path, except that one predicted
      more than 2 mag fainter than the source only adds a note. An asteroid placed to between 5" and 200" rejects
      nothing; the sources within 3 x error that are not much brighter than it get a note and 'known_uncertain'.
      Asteroids placed worse than 200" are only listed. A comet (its place and magnitude this far back are not
      trusted) rejects nothing and marks the sources within max(60", 3 x error).
    Returns (others, target, possible) as dicts for the results."""
    others, target, possible = [], [], []
    for k in known:
        (target if _is_target(k, keys) else others).append(k)
    if not target:
        for k in list(others):
            if np.isfinite(k["err"]) and k["err"] > KNOWN_MAX_ERR:
                continue
            s_ = max(KNOWN_MIN_RADIUS / 3.0, k["err"] if np.isfinite(k["err"]) else 0.0)
            C = (np.zeros((2, 2)) if pred_cov is None else np.asarray(pred_cov, float)) + np.diag([s_ * s_, s_ * s_])
            x = np.array([k["xi"], k["eta"]])
            vfit = not (np.isfinite(k["V"]) and np.isfinite(pred_V)) or abs(k["V"] - pred_V) <= KNOWN_FAINT_MARGIN
            if float(x @ np.linalg.solve(C, x)) <= 9.0 and vfit:
                others.remove(k); possible.append(k)
    for c in cands:
        m = c.get("mag_g_scale", float("nan"))
        for k in others:
            d = _trail_distance(c["dra_arcsec"], c["ddec_arcsec"], k, exp_min)
            comet = _is_comet(k)
            vtxt = ("V %.1f" % k["V"]) if np.isfinite(k["V"]) else "V unknown"
            faint = (not comet) and np.isfinite(k["V"]) and np.isfinite(m) and k["V"] > m + KNOWN_FAINT_MARGIN
            e = k["err"]
            if not comet and (not np.isfinite(e) or e <= KNOWN_SHARP_ERR):
                if d > max(KNOWN_MIN_RADIUS, 3.0 * e if np.isfinite(e) else 0.0):
                    continue
                if faint:
                    c["note"] = (c["note"] + "; " if c["note"] else "") + \
                        "known object %s %.1f\" away is predicted at %s, too faint to be this source" % (k["label"], d, vtxt)
                else:
                    c["rejected"] = (c["rejected"] + "; " if c["rejected"] else "") + "known object " + k["label"]
            elif comet or not (np.isfinite(e) and e > KNOWN_MAX_ERR):  # a comet's place this far back is never trusted
                r = max(3.0 * e, 60.0 if comet else 0.0) if np.isfinite(e) else 60.0
                if d <= r and not faint:
                    c.setdefault("known_uncertain", []).append(k["label"])
                    c["note"] = (c["note"] + "; " if c["note"] else "") + "could be known object %s (%s; its place is " \
                        "uncertain by %s)" % (k["label"], vtxt, ("%.0f\"" % e) if np.isfinite(e) else "an unknown amount")
    rec = lambda k: dict(name=k["label"], dra_arcsec=round(k["xi"], 2), ddec_arcsec=round(k["eta"], 2), V=k["V"],  # noqa: E731
                         err_arcsec=k["err"], cls=k.get("cls", ""), rate_arcsec_h=[k.get("dra"), k.get("ddec")])
    return [rec(k) for k in others], [rec(k) for k in target], [rec(k) for k in possible]


# --------------------------------------------------------------------------------------- image measurement

def background(img, box=32):
    """robust local background and noise"""
    small = ndimage.median_filter(img, size=(box // 4, box // 4))
    bg = ndimage.median_filter(small, size=(box, box))
    resid = img - bg
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
    return bg, max(mad, 1e-6)


def sky_noise(a, nsig_mask=2.5, grow=3):
    """robust noise of the source-free pixels of a (sources masked and grown), not of the whole image"""
    s = 1.4826 * np.median(np.abs(a - np.median(a)))
    for _ in range(3):
        m = ndimage.binary_dilation(a > nsig_mask * s, iterations=grow)
        v = a[~m]
        if v.size < 100:
            break
        s_new = 1.4826 * np.median(np.abs(v - np.median(v)))
        if abs(s_new - s) < 0.01 * s:
            s = s_new
            break
        s = s_new
    return max(float(s), 1e-6)


def detect(img, nsig=4.0):
    """local peaks of the smoothed image (so close neighbors stay separate).
    Returns det, noise, sigma_px. det columns: x, y (1-based FITS pixels), flux (r=3 px), snr (smoothed peak over
    the source-free noise), concentration, fwhm (px), peak, formal x error, formal y error (px), fitted amplitude"""
    img = np.asarray(img, float)
    bg, _ = background(img)
    r = img - bg
    sm = ndimage.gaussian_filter(r, 1.0)
    ssig = sky_noise(sm)
    pk = (sm == ndimage.maximum_filter(sm, size=5)) & (sm > nsig * ssig)
    pk[:3, :] = False; pk[-3:, :] = False; pk[:, :3] = False; pk[:, -3:] = False
    ys, xs = np.nonzero(pk)
    ny, nx = r.shape
    out = []
    if len(ys) == 0:
        return np.zeros((0, 10)), ssig, 1.0
    for y0, x0 in zip(ys, xs):
        cx, cy, fwhm = refine_centroid(r, float(x0), float(y0))
        if not (2 <= cx < nx - 2 and 2 <= cy < ny - 2) or math.hypot(cx - x0, cy - y0) > 2.0:
            cx, cy = float(x0), float(y0)
        yy, xx = np.mgrid[max(0, y0 - 3):min(ny, y0 + 4), max(0, x0 - 3):min(nx, x0 + 4)]
        ap = np.hypot(xx - cx, yy - cy) <= 3.0
        flux = float(r[yy[ap], xx[ap]].sum())
        box = r[max(0, y0 - 2):y0 + 3, max(0, x0 - 2):x0 + 3]
        conc = float(r[y0, x0] / box.sum()) if box.sum() > 0 else float("nan")
        out.append([cx, cy, flux, sm[y0, x0] / ssig if ssig > 0 else 0.0, conc, fwhm, r[y0, x0], float("nan"), float("nan"),
                    float("nan")])
    det = np.array(out, float).reshape(-1, 10)
    # second pass: Gaussian fit with the stars' typical width (better positions)
    mid = (det[:, 3] > 10) & (det[:, 3] < 80) & np.isfinite(det[:, 5])
    fw = float(np.median(det[mid, 5])) if mid.sum() >= 5 else float(np.nanmedian(det[:, 5]))
    sigma_px = max(fw / 2.3548, 0.6) if np.isfinite(fw) else 1.0
    for i in range(len(det)):
        p = psf_fit(r, det[i, 0], det[i, 1], sigma_px)
        if p is not None:
            det[i, 0], det[i, 1], det[i, 7], det[i, 8], det[i, 9] = p[0], p[1], p[2], p[3], p[4]
    det[:, 0] += 1.0; det[:, 1] += 1.0  # 1-based FITS pixels
    return det, ssig, sigma_px


def residual_image(img):
    img = np.asarray(img, float)
    bg, _ = background(img)
    return img - bg


def forced_amp(r, x0, y0, sigma_px, half=4):
    """amplitude of a Gaussian of the stars' width fixed at (x0, y0) (0-based), with a flat local background:
    a linear least-squares fit. Returns nan off the image."""
    ny, nx = r.shape
    xi = int(round(x0)); yi = int(round(y0))
    if xi - half < 0 or yi - half < 0 or xi + half + 1 > nx or yi + half + 1 > ny:
        return float("nan")
    yy, xx = np.mgrid[yi - half:yi + half + 1, xi - half:xi + half + 1]
    g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2.0 * sigma_px ** 2)).ravel()
    A = np.column_stack([g, np.ones_like(g)])
    c, *_ = np.linalg.lstsq(A, r[yi - half:yi + half + 1, xi - half:xi + half + 1].ravel(), rcond=None)
    return float(c[0])


def blank_at(img, x0, y0, half=4):
    """True when the scan holds no plate at (x0, y0) (0-based): every pixel of the box there has one value (padding
    or a dead patch), or some are not numbers. Such a place reads as empty sky, which it is not."""
    xi = int(round(x0)); yi = int(round(y0))
    box = img[max(yi - half, 0):yi + half + 1, max(xi - half, 0):xi + half + 1]
    return box.size == 0 or not np.isfinite(box).all() or float(np.ptp(box)) == 0.0


def blank_area(img, half=4):
    """True when some 9 x 9 block of the cutout (on a grid) holds one value or a value that is not a number: padding
    or a dead patch, which the noise, the detection limits and the artificial stars would take for sky"""
    k = 2 * half + 1
    ny, nx = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    if ny == 0 or nx == 0:
        return True
    b = np.asarray(img[:ny, :nx], float).reshape(ny // k, k, nx // k, k)
    return bool((~np.isfinite(b)).any() or (np.ptp(b, axis=(1, 3)) == 0.0).any())


def clean_spots(det, shape, n, rng, min_sep_px=6.0, edge=8):
    """random positions (0-based) at least min_sep_px from every detection and inside the margins"""
    ny, nx = shape
    from scipy.spatial import cKDTree
    tree = cKDTree(det[:, :2] - 1.0) if len(det) else None
    out = []
    for _ in range(n * 40):
        x = rng.uniform(edge, nx - edge); y = rng.uniform(edge, ny - edge)
        if tree is None or tree.query([x, y])[0] >= min_sep_px:
            out.append((x, y))
            if len(out) >= n:
                break
    return out


def forced_noise(r, det, sigma_px, rng, n=150):
    """the scatter of forced amplitudes at empty places: the real noise, correlations included"""
    a = [forced_amp(r, x, y, sigma_px) for x, y in clean_spots(det, r.shape, n, rng) if not blank_at(r, x, y)]
    a = np.array([v for v in a if np.isfinite(v)])
    if a.size < 20:
        return float("nan")
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def injection_errors(r, det, sigma_px, amp, rng, n=200):
    """per-axis centroid scatter (px) of artificial stars of amplitude amp added at empty places of this plate:
    the 68.3% point of the absolute offsets from their median (1 sigma for a Gaussian; a scaled median absolute
    deviation would understate faint images' wider tails)"""
    ny, nx = r.shape
    ex, ey = [], []
    yy, xx = np.mgrid[0:ny, 0:nx]
    for x, y in clean_spots(det, r.shape, n, rng, min_sep_px=8.0):
        xa, xb = int(x) - 6, int(x) + 7; ya, yb = int(y) - 6, int(y) + 7
        sub = r.copy()
        sub[ya:yb, xa:xb] += amp * np.exp(-((xx[ya:yb, xa:xb] - x) ** 2 + (yy[ya:yb, xa:xb] - y) ** 2) / (2 * sigma_px ** 2))
        p = psf_fit(sub, x + rng.uniform(-0.5, 0.5), y + rng.uniform(-0.5, 0.5), sigma_px)
        if p is not None:
            ex.append(p[0] - x); ey.append(p[1] - y)
    if len(ex) < max(15, n // 3):
        return float("nan"), float("nan"), len(ex)
    ex = np.array(ex); ey = np.array(ey)
    rs = lambda v: float(np.percentile(np.abs(v - np.median(v)), 68.27))  # noqa: E731
    return rs(ex), rs(ey), len(ex)


def psf_fit(r, cx, cy, sigma_px, half=4):
    """least-squares fit of a round Gaussian (width fixed to the stars') + flat background in a small window.
    cx, cy: 0-based start. Returns 0-based x, y, their formal 1-sigma errors (px), amplitude; or None."""
    from scipy.optimize import least_squares
    ny, nx = r.shape
    x0 = int(round(cx)); y0 = int(round(cy))
    xa, xb = max(0, x0 - half), min(nx, x0 + half + 1)
    ya, yb = max(0, y0 - half), min(ny, y0 + half + 1)
    sub = r[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    s2 = 2.0 * sigma_px ** 2

    def resid(p):
        return (p[2] * np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / s2) + p[3] - sub).ravel()
    p0 = [cx, cy, max(float(sub.max() - np.median(sub)), 1.0), float(np.median(sub))]
    try:
        f = least_squares(resid, p0, method="lm", max_nfev=200)
    except Exception:  # noqa
        return None
    if not f.success or abs(f.x[0] - cx) > 2.5 or abs(f.x[1] - cy) > 2.5 or f.x[2] <= 0:
        return None
    dof = max(sub.size - 4, 1)
    s2r = float((f.fun ** 2).sum() / dof)
    try:
        cov = np.linalg.inv(f.jac.T @ f.jac) * s2r
        ex, ey = math.sqrt(max(cov[0, 0], 0)), math.sqrt(max(cov[1, 1], 0))
    except np.linalg.LinAlgError:
        ex = ey = float("nan")
    return float(f.x[0]), float(f.x[1]), ex, ey, float(f.x[2])


def psf_fit_joint(r, cx, cy, nbrs, sigma_px, pad=4):
    """the source at (cx, cy) fitted together with its close neighbors [(x, y, amp), ...] (0-based): round Gaussians,
    the source with the stars' width, each neighbor with a free width (it may be a galaxy), and a flat background, in
    one window around them all (a one-source fit is pulled toward a neighbor closer than about 2 FWHM).
    Returns 0-based x, y and amplitude of the source, or None."""
    from scipy.optimize import least_squares
    ny, nx = r.shape
    xs = [cx] + [q[0] for q in nbrs]; ys = [cy] + [q[1] for q in nbrs]
    xa, xb = max(0, int(math.floor(min(xs))) - pad), min(nx, int(math.ceil(max(xs))) + pad + 1)
    ya, yb = max(0, int(math.floor(min(ys))) - pad), min(ny, int(math.ceil(max(ys))) + pad + 1)
    sub = r[ya:yb, xa:xb]
    yy, xx = np.mgrid[ya:yb, xa:xb]
    s2 = 2.0 * sigma_px ** 2
    k = len(nbrs)

    def model(p):
        m = p[2] * np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / s2) + p[3]
        for j in range(k):
            x_, y_, a_, w_ = p[4 + 4 * j:8 + 4 * j]
            m = m + a_ * np.exp(-((xx - x_) ** 2 + (yy - y_) ** 2) / (2.0 * w_ ** 2))
        return m
    a0 = max(float(r[int(round(cy)), int(round(cx))] - np.median(sub)), 1.0)
    p0 = [cx, cy, a0, float(np.median(sub))]
    lo = [cx - 2.5, cy - 2.5, 0.0, -np.inf]; hi = [cx + 2.5, cy + 2.5, np.inf, np.inf]
    for x_, y_, a_ in nbrs:
        p0 += [x_, y_, max(float(a_), 1.0), sigma_px]
        lo += [x_ - 2.5, y_ - 2.5, 0.0, 0.5 * sigma_px]; hi += [x_ + 2.5, y_ + 2.5, np.inf, 4.0 * sigma_px]
    p0 = [min(max(v, l_ + 1e-9), h_ - 1e-9) for v, l_, h_ in zip(p0, lo, hi)]
    try:
        f = least_squares(lambda p: (model(p) - sub).ravel(), p0, bounds=(lo, hi), max_nfev=400)
    except Exception:  # noqa
        return None
    if not f.success or f.x[2] <= 0:
        return None
    return float(f.x[0]), float(f.x[1]), float(f.x[2])


def refine_centroid(r, cx, cy, half=3, it=6):
    """iterative centroid in a small window (background-subtracted, positive pixels only)"""
    ny, nx = r.shape
    fwhm = float("nan")
    for _ in range(it):
        x0 = int(round(cx)); y0 = int(round(cy))
        xa, xb = max(0, x0 - half), min(nx, x0 + half + 1)
        ya, yb = max(0, y0 - half), min(ny, y0 + half + 1)
        sub = np.clip(r[ya:yb, xa:xb], 0, None)
        if sub.sum() <= 0:
            break
        yy, xx = np.mgrid[ya:yb, xa:xb]
        wsum = sub.sum()
        ncx = (sub * xx).sum() / wsum; ncy = (sub * yy).sum() / wsum
        var = ((sub * ((xx - ncx) ** 2 + (yy - ncy) ** 2)).sum() / wsum) / 2.0
        fwhm = 2.3548 * math.sqrt(max(var, 1e-6))
        done = abs(ncx - cx) < 0.005 and abs(ncy - cy) < 0.005
        cx, cy = ncx, ncy
        if done:
            break
    return cx, cy, fwhm


CROWDED_HIST_GMAX = 18.0    # crowded-field fallback: Gaia stars used for the offset histogram
CROWDED_BLEND_DMAG = 2.5    # crowded-field fallback: a neighbour counts as a blend when brighter than the star's G + this


def _astrometry_pairs(det, h, gaia_ep, ra0, dec0, match_arcsec, crowded):
    """detection-Gaia pairs for fit_astrometry. Normal rule: a detection is used when its nearest Gaia star with proper
    motion is within match_arcsec and no other Gaia source of any brightness is within twice that. Crowded-field rule
    (used only when the normal one leaves fewer than 6 pairs, as near the galactic plane, where some Gaia source lies
    within 6" of every star): the offset histogram uses stars brighter than G CROWDED_HIST_GMAX, and a neighbour within
    twice match_arcsec counts as a blend only when brighter than the matched star's G + CROWDED_BLEND_DMAG (fainter ones
    carry under a tenth of its light)."""
    from scipy.spatial import cKDTree
    ra, dec = dss_pix2sky(h, det[:, 0], det[:, 1])
    dxi, deta = tangent(ra, dec, ra0, dec0)
    axi, aeta = tangent(gaia_ep[:, 0], gaia_ep[:, 1], ra0, dec0)
    alltree = cKDTree(np.column_stack([axi, aeta]))
    pm = gaia_ep[:, 3] > 0.5 if gaia_ep.shape[1] > 3 else np.ones(len(gaia_ep), bool)
    gaia_pm = gaia_ep[pm]
    if len(gaia_pm) < 6:
        return None
    gxi, geta = axi[pm], aeta[pm]
    # global shift from an offset histogram (the header solution may be off by several arcsec)
    gtree = cKDTree(np.column_stack([gxi, geta]))
    hsel = (gaia_pm[:, 2] < CROWDED_HIST_GMAX) if crowded else np.ones(len(gaia_pm), bool)
    if hsel.sum() < 6:
        return None
    htree = cKDTree(np.column_stack([gxi[hsel], geta[hsel]])) if crowded else gtree
    hxi, heta = gxi[hsel], geta[hsel]
    offs = []
    for i, nb in enumerate(htree.query_ball_point(np.column_stack([dxi, deta]), 15.0)):
        for j in nb:
            offs.append((hxi[j] - dxi[i], heta[j] - deta[i]))
    if not offs:
        return None
    offs = np.array(offs)
    H, xe, ye = np.histogram2d(offs[:, 0], offs[:, 1], bins=30, range=[[-15, 15], [-15, 15]])
    H = ndimage.uniform_filter(H, 3)
    ix, iy = np.unravel_index(np.argmax(H), H.shape)
    sx, sy = 0.5 * (xe[ix] + xe[ix + 1]), 0.5 * (ye[iy] + ye[iy + 1])
    near = np.hypot(offs[:, 0] - sx, offs[:, 1] - sy) < 2.0
    if near.sum() >= 3:
        sx, sy = float(np.median(offs[near, 0])), float(np.median(offs[near, 1]))
    pairs = []
    q = np.column_stack([dxi + sx, deta + sy])
    dd, jj = gtree.query(q, k=1)
    if not crowded:
        da, _ = alltree.query(q, k=min(2, len(axi)))
        da = np.atleast_2d(np.asarray(da).reshape(len(dxi), -1))
        for i in range(len(dxi)):
            second = da[i, 1] if da.shape[1] > 1 else 99.0
            if dd[i] < match_arcsec and second > 2.0 * match_arcsec:  # skip blends (with any Gaia source)
                pairs.append((i, int(jj[i])))
    else:
        mate = np.flatnonzero(pm)                     # index in gaia_ep of each star with proper motion
        for i in range(len(dxi)):
            if dd[i] >= match_arcsec:
                continue
            k0 = mate[int(jj[i])]; gmax = gaia_ep[k0, 2] + CROWDED_BLEND_DMAG
            if all(k == k0 or gaia_ep[k, 2] >= gmax for k in alltree.query_ball_point(q[i], 2.0 * match_arcsec)):
                pairs.append((i, int(jj[i])))
    return pairs, gxi, geta, gaia_pm


MIN_REF_STARS = 25             # a plate solution from fewer stars (a first-order fit) is not reportable (audit 5, m4)


def ref_star_reason(n):
    """why a plate solution from n reference stars (counted after the fit's clip) may not be reported (None: it may).
    Fewer than MIN_REF_STARS pairs give a first-order fit, accepted without a check of its own (a synthetic case was
    0.47" off); a second-order fit clipped below MIN_REF_STARS is refused too"""
    if isinstance(n, (int, float)) and n < MIN_REF_STARS:
        return "plate solution from %d stars (fewer than %d)" % (n, MIN_REF_STARS)
    return None


def fit_astrometry(det, h, gaia_ep, ra0, dec0, match_arcsec=3.0):
    """match detections to Gaia stars WITH proper motion at the plate epoch and fit standard coordinates as
    polynomials of pixel x, y. Every Gaia source (with or without proper motion) counts for the blend test; in a
    crowded field only those that carry a tenth of the star's light or more (see _astrometry_pairs). The result's
    'crowded' says which rule was used."""
    if len(det) == 0 or len(gaia_ep) == 0:
        return None
    crowded = False
    got = _astrometry_pairs(det, h, gaia_ep, ra0, dec0, match_arcsec, False)
    if got is None or len(got[0]) < 6:
        crowded = True
        got = _astrometry_pairs(det, h, gaia_ep, ra0, dec0, match_arcsec, True)
    if got is None or len(got[0]) < 6:
        return None
    pairs, gxi, geta, gaia_ep = got
    pi = np.array([p[0] for p in pairs]); pj = np.array([p[1] for p in pairs])
    x = det[pi, 0]; y = det[pi, 1]
    xc = (h["NAXIS1"] + 1) / 2.0; yc = (h["NAXIS2"] + 1) / 2.0
    order = 2 if len(pairs) >= 25 else 1
    keep = np.ones(len(pairs), bool)
    M = design(x - xc, y - yc, order)

    def solve(k_):
        a, *_ = np.linalg.lstsq(M[k_], gxi[pj][k_], rcond=None)
        b, *_ = np.linalg.lstsq(M[k_], geta[pj][k_], rcond=None)
        return a, b
    for _ in range(8):  # per-coordinate robust 3-sigma clip
        cx, cy = solve(keep)
        rx = gxi[pj] - M @ cx; ry = geta[pj] - M @ cy
        sxr = 1.4826 * np.median(np.abs(rx[keep])); syr = 1.4826 * np.median(np.abs(ry[keep]))
        new = (np.abs(rx) < max(3.0 * sxr, 0.2)) & (np.abs(ry) < max(3.0 * syr, 0.2))
        if new.sum() < 6 or np.array_equal(new, keep):
            break
        keep = new
    cx, cy = solve(keep)  # final fit on the final set
    rx = gxi[pj] - M @ cx; ry = geta[pj] - M @ cy
    rms = math.sqrt(np.mean(rx[keep] ** 2 + ry[keep] ** 2) / 2.0)
    return dict(order=order, cx=cx, cy=cy, xc=xc, yc=yc, ra0=ra0, dec0=dec0, n=int(keep.sum()), rms=rms,
                gmag=gaia_ep[pj[keep], 2], flux=det[pi[keep], 2], matched_det=set(pi.tolist()),
                res_x=rx[keep], res_y=ry[keep], npar=M.shape[1], crowded=crowded)


def invert_astrometry_many(fit, h, ra, dec):
    """pixels (1-based) of many ra, dec at once: the same Newton steps as invert_astrometry, on arrays (audit 5, M4)"""
    ra = np.asarray(ra, float); dec = np.asarray(dec, float)
    if len(ra) == 0:
        return np.zeros(0), np.zeros(0)
    x, y = dss_sky2pix(h, ra, dec)
    x = np.array(x, float).reshape(-1); y = np.array(y, float).reshape(-1)
    txi, teta = tangent(ra, dec, fit["ra0"], fit["dec0"])
    live = np.ones(len(x), bool)
    for _ in range(10):
        M0 = design(x - fit["xc"], y - fit["yc"], fit["order"])
        Mx = design(x + 1 - fit["xc"], y - fit["yc"], fit["order"])
        My = design(x - fit["xc"], y + 1 - fit["yc"], fit["order"])
        xi0, et0 = M0 @ fit["cx"], M0 @ fit["cy"]
        a11, a21 = Mx @ fit["cx"] - xi0, Mx @ fit["cy"] - et0
        a12, a22 = My @ fit["cx"] - xi0, My @ fit["cy"] - et0
        det_ = a11 * a22 - a12 * a21
        rx, ry = txi - xi0, teta - et0
        dx = (a22 * rx - a12 * ry) / det_; dy = (-a21 * rx + a11 * ry) / det_
        x = np.where(live, x + dx, x); y = np.where(live, y + dy, y)
        live = live & ~((np.abs(dx) < 1e-4) & (np.abs(dy) < 1e-4))
        if not live.any():
            break
    return x, y


def invert_astrometry(fit, h, ra, dec):
    """pixel (1-based) of ra, dec under a fitted solution: Newton steps from the header solution's answer"""
    x, y = dss_sky2pix(h, ra, dec)
    x = float(x[0]); y = float(y[0])
    txi, teta = tangent(np.array([ra]), np.array([dec]), fit["ra0"], fit["dec0"])
    for _ in range(10):
        M = design(np.array([x, x + 1, x]) - fit["xc"], np.array([y, y, y + 1]) - fit["yc"], fit["order"])
        xi = M @ fit["cx"]; et = M @ fit["cy"]
        J = np.array([[xi[1] - xi[0], xi[2] - xi[0]], [et[1] - et[0], et[2] - et[0]]])
        d = np.linalg.solve(J, np.array([txi[0] - xi[0], teta[0] - et[0]]))
        x += d[0]; y += d[1]
        if abs(d[0]) < 1e-4 and abs(d[1]) < 1e-4:
            break
    return x, y


def design(x, y, order):
    cols = [np.ones_like(x), x, y]
    if order >= 2:
        cols += [x * x, x * y, y * y]
    return np.column_stack(cols)


def apply_astrometry(fit, x, y):
    M = design(np.asarray(x, float) - fit["xc"], np.asarray(y, float) - fit["yc"], fit["order"])
    return untangent(M @ fit["cx"], M @ fit["cy"], fit["ra0"], fit["dec0"])


def phot_zero(fit):
    """instrumental -2.5log(flux) against Gaia G for the matched stars: a rough magnitude scale (photographic)"""
    f = fit["flux"]; g = fit["gmag"]
    ok = (f > 0) & np.isfinite(g) & (g > 14) & (g < 20.5)
    if ok.sum() < 5:
        return None
    ins = -2.5 * np.log10(f[ok])
    A = np.column_stack([ins, np.ones_like(ins)])
    c, *_ = np.linalg.lstsq(A, g[ok], rcond=None)
    return c

# --------------------------------------------------------------------------------------------- the steps

def subject_paths(root, subject):
    if not SAFE.match(subject):
        raise ValueError("subject name must be letters, digits, _ . + - (got %r)" % subject)
    out = os.path.join(root, "output", "precovery", subject)
    os.makedirs(os.path.join(out, "cutouts"), exist_ok=True)
    os.makedirs(os.path.join(out, "pictures"), exist_ok=True)
    disk_ok(out)
    return out


class PlanIncomplete(RuntimeError):
    """some archive queries failed, so the list of plates would be incomplete"""


class FetchIncomplete(PlanIncomplete):
    """some downloads failed, so a plate could be measured without all of its other-date plates"""


class SubjectMismatch(ValueError):
    """the subject's names are not names of the object that JPL Horizons found"""


def read_plan(out):
    """plan.json, refused when the last planning run of this subject stopped incomplete"""
    st = os.path.join(out, "plan_status.txt")
    if os.path.exists(st) and open(st).read().startswith("INCOMPLETE"):
        raise PlanIncomplete("the last --plan of this subject was incomplete (%s); plan it again first" % st)
    return json.load(open(os.path.join(out, "plan.json")))


# a plate's band, from the emulsion its header names (DSS headers: POSS-I 103aE and 103aO, POSS-II and the UK Schmidt
# surveys IIIaF, IIIaJ and IVN, AAO-R Tech Pan 4415, Quick V IIaD)
EMULSION_BAND = {"103AE": "red", "103AF": "red", "IIIAF": "red", "4415": "red", "TECHPAN4415": "red",
                 "103AO": "blue", "IIAO": "blue", "IIIAJ": "blue",
                 "IVN": "ir", "IN": "ir", "IIAD": "V", "103AD": "V"}


def plate_band(h):
    """red, blue, ir or V from the header's EMULSION; a POSS-I plate without one by its region (XE red, XO blue);
    None when the emulsion is not one known here"""
    em = str(h.get("EMULSION", "") or "").strip().upper().replace(" ", "").replace("-", "")
    if em in EMULSION_BAND:
        return EMULSION_BAND[em]
    if "4415" in em:        # Tech Pan 4415 (AAO-R), however the header spells it
        return "red"
    if not em:
        reg = str(h.get("REGION", "") or "").strip()
        return {"XE": "red", "XO": "blue"}.get(reg[:2]) if re.match(r"^X[EO]\d{3}$", reg) else None
    return None


def shown_absent(static_test, band, bands):
    """True when a plate of another date in the candidate plate's own band shows the candidate absent. bands gives each
    comparison plate's band by its name. The other verdicts are no such test: "off" (its place is not on that cutout,
    or the cutout is blank there), "too shallow", "unclear" and "neighbor" (another source stands there). A plate of
    another band is none either: the expected depth assumes an ordinary color, so a very red or very blue fixed source
    reads "absent" on a plate of the other color (rc4 and dev20 reviews)."""
    return band is not None and any(t[2] == "absent" and bands.get(t[0]) == band for t in static_test)


def source_beside(static_test):
    """the plates of another date, in any band, that show a source beside the candidate's place (verdict "neighbor"):
    the candidate may be that source, seen a little off its place"""
    return [t for t in static_test if t[2] == "neighbor"]


NEAR_NOTE_ARCSEC = 6.0


def sources_near(b, comps, det, fit, h, r_img, sigma_px, noise_t):
    """sources that a plate of another date shows 1.5-6" from the candidate b's place, at least half as bright as the
    candidate would be there, and that this plate does not show (no other detection within 2" and, 4" or more from the
    candidate, a forced S/N under 2 at their place once the candidate's own image is taken out): the candidate may be
    such a source, moved or seen off its place. A plate of another date with no expected S/N (no zero point) is skipped.
    "neighbor" (static_test) reaches only about 3". These are for the check by hand and do not hold the plate back.
    Returns [survey, date, distance (arcsec), S/N there] for each."""
    exp = {t[0]: t[4] for t in b["static_test"] if len(t) > 4 and t[4] is not None and np.isfinite(t[4])}
    if not len(det):
        return []
    tra, tdec = apply_astrometry(fit, det[:, 0], det[:, 1])
    cd = math.cos(math.radians(b["dec"]))
    sep = lambda ra1, de1, ra2, de2: np.hypot(((ra1 - ra2 + 180.0) % 360.0 - 180.0) * cd, de1 - de2) * 3600.0  # noqa: E731
    others = sep(tra, tdec, b["ra"], b["dec"]) > 1.0          # this plate's detections other than the candidate
    out = []
    r_t = []       # this plate with the candidate's own image taken out, made when first needed (dev21 check, m1)

    def without_candidate():
        if not r_t:
            rr = np.array(r_img, float, copy=True)
            a = b.get("amp")
            if a is not None and np.isfinite(a) and np.isfinite(b.get("x", np.nan)) and np.isfinite(b.get("y", np.nan)):
                xc, yc = b["x"] - 1.0, b["y"] - 1.0
                n = int(math.ceil(5.0 * sigma_px))
                ya, yb = max(int(yc) - n, 0), min(int(yc) + n + 1, rr.shape[0])
                xa, xb = max(int(xc) - n, 0), min(int(xc) + n + 1, rr.shape[1])
                if ya < yb and xa < xb:
                    yy, xx = np.mgrid[ya:yb, xa:xb]
                    rr[ya:yb, xa:xb] -= a * np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigma_px ** 2))
            r_t.append(rr)
        return r_t[0]
    for cp in comps:
        e = exp.get(cp["name"])
        if e is None or not len(cp["det"]):
            continue
        cra, cdec = apply_astrometry(cp["fit"], cp["det"][:, 0], cp["det"][:, 1])
        d = sep(cra, cdec, b["ra"], b["dec"])
        for j in np.where((d > 1.5) & (d <= NEAR_NOTE_ARCSEC))[0]:
            snr = forced_amp(cp["r"], cp["det"][j, 0] - 1.0, cp["det"][j, 1] - 1.0, cp["spx"]) / cp["noise"]
            if not (np.isfinite(snr) and snr >= 0.5 * e):
                continue
            if np.any(others & (sep(tra, tdec, cra[j], cdec[j]) <= 2.0)):
                continue                                   # on this plate too: a field star
            if d[j] >= 4.0 and np.isfinite(noise_t) and noise_t > 0:
                try:
                    xt, yt = invert_astrometry(fit, h, float(cra[j]), float(cdec[j]))
                    at = forced_amp(without_candidate(), xt - 1.0, yt - 1.0, sigma_px)
                except Exception:  # noqa
                    at = float("nan")
                if np.isfinite(at) and at / noise_t >= 2.0:
                    continue                               # faint, but there on this plate too
            out.append([cp["name"], cp["date"], round(float(d[j]), 1), round(float(snr), 1)])
    return out


SUBJECT_KEYS = {"designation", "names", "horizons_command", "years", "surveys", "survey_years", "comparison_surveys",
                "box_factor", "min_box_arcsec", "cutout_arcmin", "nsig", "sample_deg", "min_move_arcsec", "min_elongation",
                "check_known", "blend_fwhm", "note"}


class SubjectError(ValueError):
    pass


def check_subject(cfg):
    """refuse a subject with a setting this version does not know (a misspelled one would be passed over without notice)
    or with a search box smaller than the 3-sigma region"""
    if not isinstance(cfg, dict) or not str(cfg.get("designation", "")).strip():
        raise SubjectError("the subject file needs a \"designation\"")
    unknown = sorted(set(cfg) - SUBJECT_KEYS)
    if unknown:
        raise SubjectError("unknown setting%s in the subject file: %s (known: %s)"
                           % ("s" if len(unknown) > 1 else "", ", ".join(unknown), ", ".join(sorted(SUBJECT_KEYS))))
    for k in ("surveys", "comparison_surveys"):   # a misspelled survey would read as an archive failure
        if k in cfg:
            v = cfg[k]
            if not isinstance(v, list) or not v or not all(isinstance(x, str) and x in SURVEYS for x in v):
                raise SubjectError("%s must be a list of survey names from %s (it is %r)" % (k, ", ".join(SURVEYS), v))
    for k, lo in (("box_factor", 1.0), ("min_box_arcsec", 0.0)):
        if k in cfg:
            v = cfg[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < lo:
                raise SubjectError("%s must be a number of %g or more (it is %r)" % (k, lo, v))
    return cfg


def search_half_box(cfg, pl):
    """half-widths (arcsec) of the search box in RA and Dec: box_factor x 3-sigma + 3", at least min_box_arcsec"""
    k = cfg.get("box_factor", 1.5)
    return (max(k * pl["ra3"] + 3.0, cfg.get("min_box_arcsec", 0.0)),
            max(k * pl["dec3"] + 3.0, cfg.get("min_box_arcsec", 0.0)))


def box_too_small(hb, pl, sig_ra, sig_dec):
    """None when the search half-box hb holds 3 sigma of a candidate (the prediction's error and the candidate's own, in
    quadrature), else the half-widths it would need. A box that is not a number, or an error that is not, is too small."""
    need = (3.0 * math.hypot(pl["ra3"] / 3.0, sig_ra), 3.0 * math.hypot(pl["dec3"] / 3.0, sig_dec))
    return None if (hb[0] >= need[0] and hb[1] >= need[1]) else need


def box_on_cutout(h, ra, dec, half_arcsec):
    """True if a square of half-width half_arcsec around ra, dec lies inside the cutout with header h"""
    try:
        x, y = dss_sky2pix(h, ra, dec)
        m = half_arcsec / (h["XPIXELSZ"] * h.get("PLTSCALE", 67.2) / 1000.0)  # in pixels
        return bool(1 + m <= float(x[0]) <= h["NAXIS1"] - m and 1 + m <= float(y[0]) <= h["NAXIS2"] - m)
    except Exception:  # noqa
        return False


def cutout_covers(path, ra, dec, half_arcsec):
    """True if the cutout file exists and holds the search box (a cutout kept from an earlier plan may not)"""
    if not os.path.exists(path):
        return False
    from astropy.io import fits
    try:
        h = fits.getheader(path)
    except Exception:  # noqa
        return False
    return box_on_cutout(h, ra, dec, half_arcsec)


def _incomplete(status, msg):
    log("PLAN INCOMPLETE: " + msg)
    with open(status, "w") as f:
        f.write("INCOMPLETE %sZ  %s\n" % (dt.datetime.now(dt.timezone.utc).isoformat()[:19], msg))
    raise PlanIncomplete(msg)


def check_target_names(cfg, target):
    """the subject's names must all be names of the object JPL Horizons found (target: its 'Target body name'), so that
    the known-object check sets aside that object and no other"""
    if not target:
        return
    hn, hm = name_keys([target])
    bad = [n for n in cfg.get("names", [cfg["designation"]]) if not (name_keys([n])[0] <= hn and name_keys([n])[1] <= hm)]
    if bad:
        raise SubjectMismatch("JPL Horizons found %s for %r, but the subject's names %s are not names of that object; "
                              "check the Horizons command and the names" % (target, cfg["horizons_command"], bad))


def require_target_names(desig, cmd, targets):
    """the trail mode's name check (audit 4, M3): the Horizons command must find one object (targets: the 'Target body
    name' of each plate's ephemeris, which must agree and not be empty), and the designation must be a name of it.
    Unlike check_target_names, a missing target name fails."""
    targets = sorted(set(t for t in targets if t))
    if not any(name_keys([desig])):
        raise SubjectMismatch("the designation %r gives no name to check" % desig)
    if not targets:
        raise SubjectMismatch("JPL Horizons gave no target name for %r, so the designation %r cannot be checked" % (cmd, desig))
    if len(targets) > 1:
        raise SubjectMismatch("JPL Horizons gave different targets for %r on the two plates: %s" % (cmd, targets))
    check_target_names(dict(designation=desig, names=[desig], horizons_command=cmd), targets[0])


def step_plan(cfg, out):
    cmd = cfg["horizons_command"]
    y0, y1 = cfg["years"]
    status = os.path.join(out, "plan_status.txt")
    with open(status, "w") as f:  # until the end says otherwise: a plan stopped part way must not be measured
        f.write("INCOMPLETE %sZ  plan started, not finished\n" % dt.datetime.now(dt.timezone.utc).isoformat()[:19])
    log("Track %s %d-%d ..." % (cfg["designation"], y0, y1))
    try:
        track = horizons_track(cmd, "%d-01-01" % y0, "%d-01-01" % (y1 + 1), "5 d")
    except Exception as ex:  # noqa
        _incomplete(status, "JPL Horizons failed (%s). Nothing was planned; run this subject again later." % str(ex)[:300])
    if track:
        log("  JPL Horizons: %s" % (track[0].get("target") or "(no target name given)"))
        try:
            check_target_names(cfg, track[0].get("target", ""))
        except SubjectMismatch as ex:
            with open(status, "w") as f:  # an earlier plan of this subject is not to be used either
                f.write("INCOMPLETE %sZ  %s\n" % (dt.datetime.now(dt.timezone.utc).isoformat()[:19], ex))
            raise
    track = [r for r in track if r["elong"] > cfg.get("min_elongation", 60)]  # night-time plates, twilight included
    step_deg = cfg.get("sample_deg", 1.0)  # DSS plate cells are ~5-6 deg, so 1 deg sampling finds them all
    windows = cfg.get("survey_years", {})
    plates = {}
    asked = failed = 0
    refused = {}  # plate -> why its header could not be read for measuring
    for sv in cfg.get("surveys", SURVEYS):
        ya, yb = windows.get(sv, [y0, y1])
        pts = []
        for r in track:
            if not (ya <= r["t"].year <= yb):
                continue
            if not pts or math.hypot((r["ra"] - pts[-1]["ra"]) * math.cos(math.radians(r["dec"])), r["dec"] - pts[-1]["dec"]) > step_deg:
                pts.append(r)
        log("  %s: %d sample points (%d-%d)" % (sv, len(pts), ya, yb))
        for k, p in enumerate(pts):
            asked += 1
            try:
                hdu = fetch_dss(sv, p["ra"], p["dec"], 1.0)
            except Exception as e:  # noqa
                failed += 1
                log("  %s point %d: %s" % (sv, k, e)); continue
            if hdu is None:
                continue
            try:
                info = plate_info(hdu.header)
            except Exception as e:  # noqa
                try:
                    pid = comparison_info(hdu.header)["plate"]
                    why = "used only as a comparison plate (%s)" % e
                except Exception:  # noqa
                    pid = "%s point %d" % (sv, k)
                    why = "header not readable (%s)" % e
                if pid not in refused:
                    refused[pid] = why
                    log("  %s: plate %s %s" % (sv, pid, why))
                continue
            key = info["plate"]  # one entry per physical plate, even if two survey names serve it
            if key not in plates:
                plates[key] = dict(survey=sv, also_in=[], **{k2: (v.isoformat() if isinstance(v, dt.datetime) else v)
                                                               for k2, v in info.items()})
                log("  plate %-16s (%s) start %s exp %4.0f min  %s  [%s]%s" % (
                    key, sv, info["start"].isoformat(), info["exp_min"], info["telescope"], info["time_note"],
                    ("  FLAG: " + info["flag"]) if info["flag"] else ""))
            elif sv != plates[key]["survey"] and sv not in plates[key]["also_in"]:
                plates[key]["also_in"].append(sv)
            time.sleep(0.3)
    if failed:
        # a plate missed here would silently read as "not on any plate": stop instead, and write nothing
        msg = ("%d of %d archive queries failed (errors on the archive's side, e.g. HTTP 500), so the list of plates "
               "would be incomplete. Nothing was planned or measured; run this subject again later." % (failed, asked))
        log("PLAN INCOMPLETE: " + msg)
        with open(status, "w") as f:
            f.write("INCOMPLETE %sZ  %s\n" % (dt.datetime.now(dt.timezone.utc).isoformat()[:19], msg))
        raise PlanIncomplete(msg)
    # keep plates whose date puts the object on the same plate
    keep = []
    cache = {}
    for key, pl in sorted(plates.items()):
        mid = dt.datetime.fromisoformat(pl["mid"])
        try:
            e = horizons_at(cmd, pl["site"], jd_from_datetime(mid), cache)
            hdu = fetch_dss(pl["survey"], e["ra"], e["dec"], 1.0)
        except Exception as ex:  # noqa
            _incomplete(status, "the archive query for plate %s at the object's position failed (%s), so whether the "
                        "object is on it is unknown. Nothing was planned; run this subject again later." % (key, str(ex)[:300]))
        same = False
        if hdu is not None:
            try:
                same = plate_info(hdu.header)["plate"] == pl["plate"]
            except Exception:  # noqa
                same = False
        pl.update(pred_ra=e["ra"], pred_dec=e["dec"], V=e["V"], ra3=e["ra3"], dec3=e["dec3"], smaa=e["smaa"],
                  smia=e["smia"], theta=e["theta"], rate=math.hypot(e["dra"], e["ddec"]), dra_rate=e["dra"],
                  ddec_rate=e["ddec"], on_plate=same, target_name=e.get("target", ""))
        log("  %-18s mid %s  pred %.5f %+.5f  V %.2f  3sig ellipse %5.1f\" x %4.1f\" at %+5.1f deg  %s%s" % (
            key, pl["mid"][:16], e["ra"], e["dec"], e["V"], e["smaa"], e["smia"], e["theta"],
            "ON PLATE" if same else "-", "" if pl["reportable"] else "  (not reportable: %s)" % (pl["flag"] or pl["time_note"])))
        if same:
            keep.append(pl)
        time.sleep(0.3)
    for fn_, obj_ in (("plates_all.json", plates), ("plan.json", keep)):   # written whole, then put in place
        with open(os.path.join(out, fn_ + ".part"), "w") as f:
            json.dump(obj_, f, indent=1)
        os.replace(os.path.join(out, fn_ + ".part"), os.path.join(out, fn_))
    with open(os.path.join(out, "fetch_status.txt"), "w") as f:  # a new plan needs a new fetch before measuring
        f.write("INCOMPLETE %sZ  new plan, not fetched yet\n" % dt.datetime.now(dt.timezone.utc).isoformat()[:19])
    unread = sorted(p_ for p_, w_ in refused.items() if not w_.startswith("used only"))
    with open(status, "w") as f:
        f.write("COMPLETE %sZ  %d archive queries, none failed%s\n" % (
            dt.datetime.now(dt.timezone.utc).isoformat()[:19], asked,
            ("; %d plate headers not readable, not searched: %s" % (len(unread), ", ".join(unread))) if unread else ""))
    log("Plan: %d plates seen, %d with the object on them -> plan.json%s" % (
        len(plates), len(keep), ("  (%d plate headers not readable; see plan_status.txt)" % len(unread)) if unread else ""))
    return keep


def step_fetch(cfg, out):
    plan = read_plan(out)
    failed = []
    status = os.path.join(out, "fetch_status.txt")
    with open(status, "w") as f:  # until the end says otherwise: an interrupted fetch must not be measured
        f.write("INCOMPLETE %sZ  fetch started, not finished\n" % dt.datetime.now(dt.timezone.utc).isoformat()[:19])
    for pl in plan:
        tag = "%s_%s" % (pl["survey"], pl["plate"])
        half = max(search_half_box(cfg, pl))
        size = cfg.get("cutout_arcmin", 10.0)
        if math.isfinite(half):
            size = max(size, 2 * half / 60.0 + 4.0)  # the whole search box plus a 2' margin
        if size > 60.0:
            log("  %s: the search box needs a %.0f' cutout, more than the DSS limit of 60'; not fetched" % (tag, size))
            continue
        tgt = os.path.join(out, "cutouts", tag + "__target.fits")
        if not cutout_covers(tgt, pl["pred_ra"], pl["pred_dec"], half):
            try:
                hdu = fetch_dss(pl["survey"], pl["pred_ra"], pl["pred_dec"], size)
            except Exception as e:  # noqa
                failed.append("%s: %s" % (tag, str(e)[:200])); log("  %s: download failed: %s" % (tag, e)); continue
            if hdu is None:  # this plate is then not measured (the measuring step says so)
                log("  %s: no cutout returned" % tag); continue
            try:
                got = plate_info(hdu.header)["plate"]
            except ValueError as e:
                log("  %s: the cutout's header can't be read (%s); skipped" % (tag, e)); continue
            if got != pl["plate"]:
                log("  %s: the archive returned plate %s at this position, not %s; skipped" % (tag, got, pl["plate"]))
                continue
            hdu.writeto(tgt + ".part", overwrite=True, output_verify="silentfix"); os.replace(tgt + ".part", tgt)
        for sv in cfg.get("comparison_surveys", SURVEYS):  # other-date plates from every survey, by default
            cp = os.path.join(out, "cutouts", tag + "__cmp_" + sv + ".fits")
            if cutout_covers(cp, pl["pred_ra"], pl["pred_dec"], half):
                continue
            try:
                hdu = fetch_dss(sv, pl["pred_ra"], pl["pred_dec"], size)
            except Exception as e:  # noqa
                failed.append("%s comparison %s: %s" % (tag, sv, str(e)[:200]))
                log("  %s comparison %s: download failed: %s" % (tag, sv, e)); continue
            if hdu is None:
                continue
            try:
                info = comparison_info(hdu.header)
            except Exception as e:  # noqa
                log("  %s comparison %s: header %s" % (tag, sv, e)); continue
            if info["plate"] == pl["plate"]:
                continue  # the target plate itself (served under another survey name)
            hdu.writeto(cp + ".part", overwrite=True, output_verify="silentfix"); os.replace(cp + ".part", cp)
            time.sleep(0.3)
        log("  fetched %s (%.1f')" % (tag, size))
    now = dt.datetime.now(dt.timezone.utc).isoformat()[:19]
    if failed:
        # a missing other-date plate could let a fixed source pass as the object: no measuring until all are in
        msg = ("%d downloads failed (%s). The cutouts already downloaded are kept; run --fetch again later, then "
               "--measure." % (len(failed), "; ".join(failed)[:600]))
        with open(status, "w") as f:
            f.write("INCOMPLETE %sZ  %s\n" % (now, msg))
        log("FETCH INCOMPLETE: " + msg)
        raise FetchIncomplete(msg)
    with open(status, "w") as f:
        f.write("COMPLETE %sZ\n" % now)


def ellipse_cov(pl):
    """the prediction's uncertainty as a 1-sigma covariance in (east, north) arcsec, from Horizons' 3-sigma ellipse
    (SMAA, SMIA, Theta from +RA toward +Dec); falls back to the RA/Dec marginals without correlation"""
    smaa, smia, th = pl.get("smaa"), pl.get("smia"), pl.get("theta")
    ok = lambda v: v is not None and isinstance(v, (int, float)) and np.isfinite(v)  # noqa: E731
    if ok(smaa) and ok(smia) and ok(th):
        t = math.radians(th)
        u = np.array([math.cos(t), math.sin(t)]); w = np.array([-math.sin(t), math.cos(t)])
        return (smaa / 3.0) ** 2 * np.outer(u, u) + (smia / 3.0) ** 2 * np.outer(w, w), "Horizons 3-sigma ellipse"
    if ok(pl.get("ra3")) and ok(pl.get("dec3")):
        return np.diag([(pl["ra3"] / 3.0) ** 2, (pl["dec3"] / 3.0) ** 2]), "RA/Dec marginals (no ellipse)"
    return None, "no uncertainty from Horizons"


def _parse_sexa(s, hours):
    v = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]*)?", str(s))]
    if len(v) < 3:
        return float("nan")
    x = v[0] + v[1] / 60.0 + v[2] / 3600.0
    x = x * 15.0 if hours else x
    return -x if str(s).strip().startswith("-") else x


def gaia_star_distance(gep, year, xi, eta, ra0, dec0):
    """distance (arcsec) to the nearest Gaia source, and the matching radius that applies to it (3" for stars with
    proper motion; 3" plus 10 mas/yr times the years from 2016 for those without)"""
    if len(gep) == 0:
        return 99.0, 3.0
    gx, gy = tangent(gep[:, 0], gep[:, 1], ra0, dec0)
    d = np.hypot(gx - xi, gy - eta)
    rad = np.where(gep[:, 3] > 0.5, 3.0, 3.0 + abs(year - 2016.0) * 0.010)
    j = int(np.argmin(d - rad))
    return float(d[j]), float(rad[j])


def amp_from_flux(flux_ap, sigma_px):
    return flux_ap / (2.0 * math.pi * sigma_px ** 2 * (1.0 - math.exp(-4.5 / sigma_px ** 2)))


def measure_one(cfg, out, pl, gaia_fn=gaia_cone, show=True, known_fn=None, gaia_faint_fn=None):
    from astropy.io import fits
    rng = np.random.default_rng(12345)  # fixed, so a rerun gives the same numbers
    tag = "%s_%s" % (pl["survey"], pl["plate"])
    tgt = os.path.join(out, "cutouts", tag + "__target.fits")
    hdu = fits.open(tgt)[0]
    h = hdu.header; img = hdu.data.astype(float)
    info = plate_info(h)
    if plate_info(h)["plate"] != pl["plate"]:
        raise RuntimeError("the target cutout is plate %s, not the planned %s" % (info["plate"], pl["plate"]))
    if abs((info["mid"] - dt.datetime.fromisoformat(pl["mid"])).total_seconds()) > 1.0:
        raise RuntimeError("plate time differs between the plan and the cutout header (%s vs %s)" % (pl["mid"], info["mid"]))
    res = dict(plate=tag, mid=info["mid"].isoformat(), exp_min=info["exp_min"], site=info["site"], mpc=info["mpc"],
               V=pl["V"], ra3=pl["ra3"], dec3=pl["dec3"], smaa=pl.get("smaa"), smia=pl.get("smia"),
               theta=pl.get("theta"), pred_ra=pl["pred_ra"], pred_dec=pl["pred_dec"], flag=info["flag"],
               time_note=info["time_note"], reportable=info["reportable"], header_dateobs=info["header_dateobs"],
               clock_sigma_min=info.get("clock_sigma_min"))
    res.update(region=str(h.get("REGION", "")).strip(), label=info["label"], emulsion=str(h.get("EMULSION", "")).strip(),
               clock_min=info.get("clock_min"), clock_source=info.get("clock_source"),
               clock_from_partner=info.get("clock_from_partner"),
               target_name=pl.get("target_name", ""))
    if blank_area(img):     # dev21 check, m3: the errors would be measured on padding as well as sky
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "the cutout has a blank area (padding or a dead patch)"
        res["reportable"] = False
    cov_o, cov_src = ellipse_cov(pl)
    res["uncertainty_source"] = cov_src
    if cov_o is None:
        res["status"] = "refused: no uncertainty for the prediction"
        return res, []
    year = decyear(info["mid"])
    ra0, dec0 = pl["pred_ra"], pl["pred_dec"]
    size_deg = max(h["NAXIS1"], h["NAXIS2"]) * h["XPIXELSZ"] * h.get("PLTSCALE", 67.2) / 1000.0 / 3600.0
    gcat = gaia_fn(ra0, dec0, size_deg * 0.75)
    gep = gaia_at_epoch(gcat, year)
    det, noise, sigma_px = detect(img, cfg.get("nsig", 4.0))
    det_cal = det.copy()  # every detection as first fitted, for the magnitude calibration
    r_img = residual_image(img)
    res["n_det"] = len(det)
    fit = fit_astrometry(det, h, gep, ra0, dec0)
    if fit is None:
        res["status"] = "astrometry failed (too few Gaia matches)"
        return res, []
    res.update(n_ref=fit["n"], rms_arcsec=round(fit["rms"], 3), order=fit["order"], psf_sigma_px=round(sigma_px, 3))
    if fit.get("crowded"):      # audit 5, M1: a crowded-field solution is never reported
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "plate solved with the crowded-field rule"
        res["reportable"] = False
    if ref_star_reason(fit["n"]):   # audit 5, m4
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + ref_star_reason(fit["n"])
        res["reportable"] = False
    ra, dec = apply_astrometry(fit, det[:, 0], det[:, 1])
    zp = phot_zero(fit)
    dxi, deta = tangent(ra, dec, ra0, dec0)
    bx, by = search_half_box(cfg, pl)
    res["box_arcsec"] = [round(bx, 1), round(by, 1)]
    if not box_on_cutout(h, ra0, dec0, max(bx, by)):
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "search box runs off the cutout (part not searched)"
        res["reportable"] = False
    scale = math.sqrt(abs(fit["cx"][1] * fit["cy"][2] - fit["cx"][2] * fit["cy"][1]))  # arcsec per pixel
    res["scale_arcsec_px"] = round(scale, 4)
    md = sorted(fit["matched_det"])
    star_conc = np.nanmedian(det[md, 4]) if md else float("nan")
    tr_err = fit["rms"] * math.sqrt(fit["npar"] / max(fit["n"], 1))  # error of the transformation itself
    # ---- comparison plates: only those taken when the object was far from here (moved > min_move arcsec), so a
    # same-night partner plate (POSS-I red/blue) never counts as another date; each is measured by forced photometry
    rate = pl.get("rate", float("nan"))
    min_move = cfg.get("min_move_arcsec", 30.0)
    comps = []; same_night = []
    seen = {}  # plate id -> the survey name it was first used under (the archive serves some plates under two names)
    for fn in sorted(os.listdir(os.path.join(out, "cutouts"))):
        if not fn.startswith(tag + "__cmp_") or not fn.endswith(".fits"):
            continue
        name = fn.split("__cmp_")[1][:-5]
        if name not in cfg.get("comparison_surveys", SURVEYS):   # a cutout from an earlier fetch with other settings
            continue
        ch = fits.open(os.path.join(out, "cutouts", fn))[0]
        try:
            cinfo = comparison_info(ch.header)
        except Exception as e:  # noqa
            log("    comparison %s skipped: %s" % (fn, e)); continue
        if cinfo["plate"] in seen:
            same_night.append("%s: the same plate %s as %s; counted once" % (name, cinfo["plate"], seen[cinfo["plate"]]))
            continue
        seen[cinfo["plate"]] = name
        reg_t, reg_c = str(h.get("REGION", "")).strip(), str(ch.header.get("REGION", "")).strip()
        if re.match(r"^X[EO]\d{3}$", reg_t) and re.match(r"^X[EO]\d{3}$", reg_c) and reg_t[2:] == reg_c[2:]:
            same_night.append("%s %s (the POSS-I partner plate of this field, same night)" % (name, cinfo["plate"])); continue
        dth = abs((cinfo["mid"] - info["mid"]).total_seconds()) / 3600.0
        if not np.isfinite(rate) or rate * dth < min_move:
            same_night.append("%s %s (%.1f h apart)" % (name, cinfo["mid"].isoformat()[:16], dth)); continue
        cimg = ch.data.astype(float)
        cdet, cnoise, cspx = detect(cimg, cfg.get("nsig", 4.0))
        cfit = fit_astrometry(cdet, ch.header, gaia_at_epoch(gcat, decyear(cinfo["mid"])), ra0, dec0)
        if cfit is None:
            same_night.append("%s %s (astrometry failed; not used)" % (name, cinfo["mid"].isoformat()[:10])); continue
        if cfit.get("crowded"):     # audit 5, M1: a comparison plate solved by the crowded-field rule is not used
            same_night.append("%s %s (crowded-field plate solution; not used)" % (name, cinfo["mid"].isoformat()[:10])); continue
        cr = residual_image(cimg)
        cnoise_f = forced_noise(cr, cdet, cspx, rng)
        if not (np.isfinite(cnoise_f) and cnoise_f > 0.0):
            same_night.append("%s %s (noise not measurable; not used)" % (name, cinfo["mid"].isoformat()[:10])); continue
        comps.append(dict(name=name, plate_id=cinfo["plate"], date=cinfo["mid"].isoformat()[:10], h=ch.header, fit=cfit, r=cr, det=cdet, img=cimg,
                          band=plate_band(ch.header),
                          note=("; header date implausible" if "implausible" in cinfo.get("flag", "") else ""),
                          spx=cspx, zp=phot_zero(cfit), noise=cnoise_f,
                          cscale=math.sqrt(abs(cfit["cx"][1] * cfit["cy"][2] - cfit["cx"][2] * cfit["cy"][1]))))
    # ---- sources in the box with a neighbor closer than blend_fwhm star FWHMs: fit them together (a one-source fit
    # is pulled toward the neighbor); keep the one-source position to size the effect
    blend_px = cfg.get("blend_fwhm", 2.0) * 2.3548 * sigma_px
    single = {}
    amp_one = {}  # the peak from the one-source fit, for the magnitude's deblending error
    for i in range(len(det)):
        if abs(dxi[i]) > bx or abs(deta[i]) > by or blend_px <= 0:
            continue
        dd = np.hypot(det[:, 0] - det[i, 0], det[:, 1] - det[i, 1])
        nbr = [int(j) for j in np.where((dd > 0.5) & (dd < blend_px))[0]]
        if not nbr:
            continue
        amp_of = lambda j: det[j, 9] if np.isfinite(det[j, 9]) else det[j, 6]  # noqa: E731
        pj = psf_fit_joint(r_img, det[i, 0] - 1.0, det[i, 1] - 1.0,
                           [(det[j, 0] - 1.0, det[j, 1] - 1.0, amp_of(j)) for j in nbr], sigma_px)
        if pj is None:
            continue
        single[i] = (float(det[i, 0]), float(det[i, 1]), [round(float(dd[j]) * scale, 1) for j in nbr])
        amp_one[i] = float(det[i, 9])
        det[i, 0], det[i, 1], det[i, 9] = pj[0] + 1.0, pj[1] + 1.0, pj[2]
    if single:
        ra, dec = apply_astrometry(fit, det[:, 0], det[:, 1])
        dxi, deta = tangent(ra, dec, ra0, dec0)
    # ---- candidates in the box
    cands = []
    for i in range(len(det)):
        if abs(dxi[i]) > bx or abs(deta[i]) > by:
            continue
        dstar, srad = gaia_star_distance(gep, year, dxi[i], deta[i], ra0, dec0)
        mag = float(zp[0] * (-2.5 * math.log10(det[i, 2])) + zp[1]) if (zp is not None and det[i, 2] > 0) else float("nan")
        conc_rel = det[i, 4] / star_conc if np.isfinite(star_conc) and star_conc > 0 else float("nan")
        gx, gy = tangent(gep[:, 0], gep[:, 1], ra0, dec0) if len(gep) else (np.array([99.0]), np.array([99.0]))
        dg = np.hypot(gx - dxi[i], gy - deta[i])
        nb = (dg > 3.0) & (dg < 12.0) & (gep[:, 2] < (mag - 1.5 if np.isfinite(mag) else 17.0)) if len(gep) else np.array([False])
        sx = math.hypot(det[i, 7] * scale, tr_err) if np.isfinite(det[i, 7]) else fit["rms"]
        sy = math.hypot(det[i, 8] * scale, tr_err) if np.isfinite(det[i, 8]) else fit["rms"]
        cands.append(dict(x=round(det[i, 0], 2), y=round(det[i, 1], 2), ra=float(ra[i]), dec=float(dec[i]),
                          dra_arcsec=round(float(dxi[i]), 2), ddec_arcsec=round(float(deta[i]), 2),
                          snr=round(float(det[i, 3]), 1), mag_g_scale=round(mag, 2), conc_rel=round(float(conc_rel), 2),
                          fwhm_px=round(float(det[i, 5]), 2), flux=float(det[i, 2]),
                          amp=float(det[i, 9]) if np.isfinite(det[i, 9]) else float(det[i, 6]), amp_fit=float(det[i, 9]),
                          gaia_star_within=round(dstar, 2), gaia_radius=round(srad, 2),
                          sig_ra_arcsec=sx, sig_dec_arcsec=sy, err_source="formal (provisional)",
                          bright_star_within_12=bool(np.any(nb)), static_test=[]))
        if i in single:
            sr, sd = apply_astrometry(fit, np.array([single[i][0]]), np.array([single[i][1]]))
            s_xi, s_eta = tangent(sr, sd, ra0, dec0)
            cands[-1]["blend"] = dict(neighbors_arcsec=single[i][2],
                                      shift_from_one_source_fit=[round(float(dxi[i] - s_xi[0]), 2), round(float(deta[i] - s_eta[0]), 2)])
            cands[-1]["amp_one_source"] = amp_one[i]

    def mahal(c):
        C = cov_o + np.diag([c["sig_ra_arcsec"] ** 2, c["sig_dec_arcsec"] ** 2])
        d = np.array([c["dra_arcsec"], c["ddec_arcsec"]])
        return float(math.sqrt(max(d @ np.linalg.solve(C, d), 0.0)))
    # ---- error bars from this plate: references of similar brightness, and stars injected at the same brightness
    for c in cands:
        c["dist_sigma"] = mahal(c)
        # every source in the box gets plate-based error bars: the formal error alone can be several times too small
        if c["gaia_star_within"] < c["gaia_radius"] or (np.isfinite(c["conc_rel"]) and c["conc_rel"] > 2.0):
            continue
        ix, iy, ninj = injection_errors(r_img, det, sigma_px, max(c["amp"], 1e-6), rng)  # fitted, not the noisy peak
        a_x = math.hypot(ix * scale, tr_err) if np.isfinite(ix) else float("nan")
        a_y = math.hypot(iy * scale, tr_err) if np.isfinite(iy) else float("nan")
        sim = np.abs(fit["gmag"] - c["mag_g_scale"]) < 1.0 if np.isfinite(c["mag_g_scale"]) else np.zeros(fit["n"], bool)
        b_x = b_y = float("nan")
        if sim.sum() >= 8:
            b_x = float(1.4826 * np.median(np.abs(fit["res_x"][sim])))
            b_y = float(1.4826 * np.median(np.abs(fit["res_y"][sim])))
        f_x, f_y = c["sig_ra_arcsec"], c["sig_dec_arcsec"]
        vx = [v for v in (f_x, a_x, b_x) if np.isfinite(v)]
        vy = [v for v in (f_y, a_y, b_y) if np.isfinite(v)]
        c["sig_ra_arcsec"], c["sig_dec_arcsec"] = max(vx), max(vy)
        c["err_parts"] = dict(formal=[round(f_x, 3), round(f_y, 3)], injected=[round(a_x, 3), round(a_y, 3), ninj],
                              similar_refs=[round(b_x, 3), round(b_y, 3), int(sim.sum())])
        c["err_source"] = "largest of formal, injected stars (%d), similar-brightness references (%d)" % (ninj, int(sim.sum()))
        if "blend" in c:  # plus half the shift that fitting the neighbor jointly made, as a deblending error
            hx, hy = [0.5 * abs(v) for v in c["blend"]["shift_from_one_source_fit"]]
            c["sig_ra_arcsec"] = math.hypot(c["sig_ra_arcsec"], hx); c["sig_dec_arcsec"] = math.hypot(c["sig_dec_arcsec"], hy)
            c["err_parts"]["deblend"] = [round(hx, 3), round(hy, 3)]
            c["err_source"] += "; plus half the shift from the joint fit with its neighbor(s)"
        c["dist_sigma"] = mahal(c)
    # ---- static test by forced photometry on the other-date plates
    for c in cands:
        for cp in comps:
            try:
                xc, yc = invert_astrometry(cp["fit"], cp["h"], c["ra"], c["dec"])
            except Exception:  # noqa
                c["static_test"].append([cp["name"], cp["date"], "off"]); continue
            x0, y0 = xc - 1.0, yc - 1.0
            amp = forced_amp(cp["r"], x0, y0, cp["spx"])
            if not np.isfinite(amp) or not np.isfinite(cp["noise"]) or blank_at(cp["img"], x0, y0):
                c["static_test"].append([cp["name"], cp["date"], "off"]); continue
            snr = amp / cp["noise"]
            exp_snr = float("nan")
            if cp["zp"] is not None and np.isfinite(c["mag_g_scale"]):
                fl = 10 ** (-((c["mag_g_scale"] - cp["zp"][1]) / cp["zp"][0]) / 2.5)
                exp_snr = amp_from_flux(fl, cp["spx"]) / cp["noise"]
            if snr >= 3.0:
                p = psf_fit(cp["r"], x0, y0, cp["spx"])
                off = math.hypot(p[0] - x0, p[1] - y0) * cp["cscale"] if p is not None else float("nan")
                verdict = "present" if (np.isfinite(off) and off <= 1.5) else "neighbor"
            elif snr < 2.0 and np.isfinite(exp_snr) and exp_snr >= 5.0:
                verdict = "absent"
            else:
                verdict = "too shallow" if (np.isfinite(exp_snr) and exp_snr < 5.0) else "unclear"
            c["static_test"].append([cp["name"], cp["date"], verdict, round(float(snr), 1),
                                     round(float(exp_snr), 1) if np.isfinite(exp_snr) else None])
    own_band = plate_band(h)
    bands = {cp["name"]: cp["band"] for cp in comps}
    res["plate_band"] = own_band       # (not "band", which is the magnitude band: Rc, Bj)
    res["comparison_bands"] = bands
    # ---- verdicts
    for c in cands:
        why = []
        if c["gaia_star_within"] < c["gaia_radius"]:
            why.append("Gaia star")
        pres = [t for t in c["static_test"] if t[2] == "present"]
        if pres:
            why.append("static (present on %s)" % ", ".join("%s %s" % (t[0], t[1]) for t in pres))
        if np.isfinite(c["conc_rel"]) and c["conc_rel"] > 2.0:
            why.append("too concentrated for a star image (flaw?)")
        c["rejected"] = "; ".join(why)
        notes = []
        if c["bright_star_within_12"]:
            notes.append("brighter star within 12\" (centroid may be pulled)")
        if "blend" in c:
            notes.append("blended: fitted jointly with a source %s\" away" % "/".join("%.1f" % v for v in c["blend"]["neighbors_arcsec"]))
        if not shown_absent(c["static_test"], own_band, bands):
            notes.append("not shown absent on any other-date plate in this plate's band")
        c["note"] = "; ".join(notes)
    # known asteroids and comets at that moment (SkyBoT), other than the target itself; the cone holds the whole box
    # plus 600", so every object whose place is known to 200" or better (3 sigma 600") and could reach into the box is in it
    known_checked = False
    if cfg.get("check_known", True) and (known_fn is not None or gaia_fn is gaia_cone):
        kfn = known_fn or known_objects
        try:
            kn = kfn(info["site"], jd_from_datetime(info["mid"]), ra0, dec0, math.hypot(bx, by) + KNOWN_CONE_MARGIN)
            keys = name_keys(list(cfg.get("names", [cfg["designation"]])) + [pl.get("target_name", "")])
            pv = pl.get("V")
            others, target, possible = known_object_verdicts(cands, kn, keys, info["exp_min"],
                                                             pv if isinstance(pv, (int, float)) else float("nan"), cov_o)
            res["known_objects_in_box"] = [o["name"] for o in others if abs(o["dra_arcsec"]) <= bx and abs(o["ddec_arcsec"]) <= by]
            res["known_objects"] = others
            res["skybot_target"] = target or "the target is not in SkyBoT's list"
            if possible:
                res["known_possible_target"] = possible
                res["flag"] = (res["flag"] + "; " if res["flag"] else "") + \
                    "the target is not in SkyBoT's list under its names, but %s fits the prediction; it may be the target " \
                    "under another name (check by hand)" % ", ".join(o["name"] for o in possible)
                res["reportable"] = False
            known_checked = True
        except Exception as e:  # noqa
            res["known_objects_in_box"] = "check failed: %s" % str(e)[:200]
            res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "known-object check failed"
    else:
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "known-object check not run"
    if not known_checked:
        res["reportable"] = False
    for c in cands:
        for kk in ("sig_ra_arcsec", "sig_dec_arcsec", "dist_sigma"):
            c[kk] = round(float(c[kk]), 3)
    # ---- magnitudes (POSS-I plates): each source calibrated on the isolated Gaia stars of similar brightness on this
    # plate; noise from fitted peaks at empty places (its own random draws, so the error bars above are unchanged)
    band = magnitudes.plate_band(h)
    res["band"] = band
    if band is not None:
        trail = pl.get("rate", float("nan")) * info["exp_min"] / 60.0
        fwhm = 2.3548 * sigma_px * scale
        res["trail_arcsec"] = round(trail, 2) if np.isfinite(trail) else float("nan")
        faint_fn = gaia_faint_fn or (gaia_faint_cone if gaia_fn is gaia_cone else (lambda *a_: np.zeros((0, 6))))
        why_not = ""
        if magnitudes.trail_too_long(trail, fwhm):
            why_not = "trailed image: the object moved %.1f\" during the exposure, more than %.1f star width" % (
                trail, magnitudes.TRAIL_LIMIT_FWHM)
        else:
            try:  # the Gaia sources fainter than G 21 count too for the calibration stars' isolation
                gall = np.vstack([gep, gaia_at_epoch(faint_fn(ra0, dec0, size_deg * 0.75), year)])
            except Exception as e:  # noqa
                why_not = "the Gaia query for faint sources failed (%s)" % str(e)[:120]
        if why_not:
            res["mag_note"] = why_not
            for c in cands:
                c.update(band=band, band_mag=float("nan"), rms_mag=float("nan"), mag_note=why_not)
        else:
            cra, cdec = apply_astrometry(fit, det_cal[:, 0], det_cal[:, 1])
            cxi, ceta = tangent(cra, cdec, ra0, dec0)
            gxi, geta = tangent(gall[:, 0], gall[:, 1], ra0, dec0)
            inst_s, cat_s, why = magnitudes.calibration_stars(cxi, ceta, det_cal[:, 9], det_cal[:, 2], gxi, geta,
                                                              gall[:, 2], gall[:, 4], gall[:, 3], band)
            res["mag_calibration_stars"] = int(len(inst_s)); res["mag_stars_set_aside"] = why
            amp_noise = forced_noise(r_img, det_cal, sigma_px, np.random.default_rng(54321))
            res["mag_peak_noise"] = round(amp_noise, 2) if np.isfinite(amp_noise) else float("nan")
            for c in cands:
                c.update(magnitudes.candidate_mag(inst_s, cat_s, c["amp_fit"], amp_noise, band, c.get("amp_one_source")))
    good = sorted([c for c in cands if not c["rejected"]], key=lambda c: c["dist_sigma"])
    inside = [c for c in good if c["dist_sigma"] <= 3.0]
    # a known object rejected inside the prediction's 3-sigma region: the target could be among them
    kin = [c for c in cands if "known object" in c["rejected"] and c["dist_sigma"] <= 3.0]
    if kin:
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "a source within 3 sigma of the prediction was " \
            "rejected as a known object (%s); check by hand" % "; ".join(c["rejected"] for c in kin)
        res["reportable"] = False
    res["n_in_box"] = len(cands); res["n_candidates"] = len(good); res["n_within_3sigma"] = len(inside)
    res["rate_arcsec_h"] = round(pl.get("rate", float("nan")), 3)
    res["rate_ra_arcsec_h"] = round(pl.get("dra_rate", float("nan")), 3)      # east (RA x cos Dec) and north, for the
    res["rate_dec_arcsec_h"] = round(pl.get("ddec_rate", float("nan")), 3)    # report's same-night comparison
    res["half_exposure_shift_arcsec"] = round(pl.get("rate", 0.0) * info["exp_min"] / 120.0, 2)
    res["comparison_dates"] = ["%s %s %s (noise %.0f%s)" % (c["name"], c["plate_id"], c["date"], c["noise"], c["note"]) for c in comps]
    res["n_comparison_plates"] = len(comps)  # distinct plates
    res["not_used_as_comparison"] = same_night
    if not comps:
        res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "no other-date plate to rule out static sources"
        res["reportable"] = False
    if len(inside) == 1:
        b = inside[0]
        res.update(best_ra=b["ra"], best_dec=b["dec"], best_dra=b["dra_arcsec"], best_ddec=b["ddec_arcsec"],
                   best_mag=b["mag_g_scale"], best_snr=b["snr"], best_sig_ra=b["sig_ra_arcsec"],
                   best_sig_dec=b["sig_dec_arcsec"], best_dist_sigma=b["dist_sigma"], best_note=b["note"],
                   best_band=b.get("band"), best_band_mag=b.get("band_mag", float("nan")),
                   best_rms_mag=b.get("rms_mag", float("nan")),
                   best_blend=b["blend"]["neighbors_arcsec"] if "blend" in b else None)
        res["result"] = "unique candidate within 3 sigma"
        if comps and not shown_absent(b["static_test"], own_band, bands):
            # a fixed source cannot be told from a slow object on one night's plates: only a plate of another date can,
            # and none here could (the place off its cutout, the plate too shallow, the reading unclear, another band)
            res["flag"] = (res["flag"] + "; " if res["flag"] else "") + \
                "no plate of another date in this plate's band (%s) could show the candidate absent" % (own_band or "band not known")
            res["reportable"] = False
        near = sources_near(b, comps, det, fit, h, r_img, sigma_px,
                            forced_noise(r_img, det, sigma_px, np.random.default_rng(271828))) if comps else []
        res["near_sources"] = near
        if near:    # (dev20 review, M1; Stefano 28 Nov: note it, don't hold it back)
            res["best_note"] = (res["best_note"] + "; " if res["best_note"] else "") + \
                "a plate of another date shows a source this plate does not show near the candidate (%s): check by hand" % \
                ", ".join("%.1f\" away on %s %s" % (n_[2], n_[0], n_[1]) for n_ in near[:3])
        inj = (b.get("err_parts") or {}).get("injected") or [float("nan")] * 2
        if not all(v is not None and np.isfinite(v) for v in inj[:2]):   # rc5 review: else only the formal error is left
            res["flag"] = (res["flag"] + "; " if res["flag"] else "") + \
                "the artificial-star errors could not be measured (the field is too crowded), so the error would be the formal one"
            res["reportable"] = False
        nb = source_beside(b["static_test"])
        if nb:      # rc4 review, major: one "absent" does not outweigh a source seen beside the place on another plate
            res["flag"] = (res["flag"] + "; " if res["flag"] else "") + "a plate of another date shows a source beside the candidate's place (%s): check by hand" \
                % ", ".join("%s %s" % (t[0], t[1]) for t in nb)
            res["reportable"] = False
        hb = search_half_box(cfg, pl)
        need = box_too_small(hb, pl, b["sig_ra_arcsec"], b["sig_dec_arcsec"])
        if need:
            res["flag"] = (res["flag"] + "; " if res["flag"] else "") + \
                "the search box (%.1f\" x %.1f\") is smaller than 3 sigma of the candidate (%.1f\" x %.1f\")" % (hb + need)
            res["reportable"] = False
        if b.get("known_uncertain"):
            res["flag"] = (res["flag"] + "; " if res["flag"] else "") + \
                "the candidate could be known object %s, whose place is uncertain; check by hand" % ", ".join(b["known_uncertain"])
            res["reportable"] = False
    elif len(inside) > 1:
        res["result"] = "ambiguous: %d candidates within 3 sigma" % len(inside)
    else:
        res["result"] = "no candidate within 3 sigma"
    if len(inside) != 1:
        res["reportable"] = False  # nothing to report
    res["status"] = "ok"
    if show:
        make_picture(out, tag, img, h, fit, pl, cands, bx, by)
    return res, cands


def make_picture(out, tag, img, h, fit, pl, cands, bx, by):
    from PIL import Image, ImageDraw
    v = img - np.median(img)
    s = np.percentile(v, 99.5) or 1.0
    a = np.arcsinh(np.clip(v, 0, None) / (0.1 * s)) / np.arcsinh(10.0)
    a = (np.clip(a, 0, 1) * 255).astype(np.uint8)[::-1]  # FITS y up -> picture y down
    im = Image.fromarray(a).convert("RGB")
    sc = 3 if im.size[0] < 500 else 2
    im = im.resize((im.size[0] * sc, im.size[1] * sc), Image.NEAREST)
    d = ImageDraw.Draw(im)
    ny = img.shape[0]

    def topix(ra_, dec_):
        """picture position of ra_, dec_ under the refitted astrometry (the header solution if that fails)"""
        try:
            x_, y_ = invert_astrometry(fit, h, float(ra_), float(dec_))
        except Exception:  # noqa
            px_, py_ = dss_sky2pix(h, ra_, dec_)
            x_, y_ = float(px_[0]), float(py_[0])
        return (x_ - 1) * sc, (ny - y_) * sc
    corners = [(-bx, -by), (bx, -by), (bx, by), (-bx, by)]
    pts = [topix(*untangent(cx_, cy_, pl["pred_ra"], pl["pred_dec"])) for cx_, cy_ in corners]
    d.polygon(pts, outline=(80, 160, 255))
    cov_o, _ = ellipse_cov(pl)
    if cov_o is not None:
        w_, v_ = np.linalg.eigh(cov_o)
        ep = []
        for t_ in np.linspace(0, 2 * math.pi, 73):
            e_ = 3.0 * (math.sqrt(w_[0]) * math.cos(t_) * v_[:, 0] + math.sqrt(w_[1]) * math.sin(t_) * v_[:, 1])
            ep.append(topix(*untangent(e_[0] + 1.0 * math.cos(t_), e_[1] + 1.0 * math.sin(t_), pl["pred_ra"], pl["pred_dec"])))
        d.line(ep, fill=(255, 210, 60))
    X, Y = topix(pl["pred_ra"], pl["pred_dec"])
    d.line([X - 12, Y, X - 5, Y], fill=(80, 160, 255)); d.line([X + 5, Y, X + 12, Y], fill=(80, 160, 255))
    for c in cands:
        X = (c["x"] - 1) * sc; Y = (ny - c["y"]) * sc
        col = (255, 80, 80) if c["rejected"] else (80, 255, 120)
        d.ellipse([X - 9, Y - 9, X + 9, Y + 9], outline=col)
    im.save(os.path.join(out, "pictures", tag + ".png"))


def step_measure(cfg, out):
    gaia0 = dict(GAIA_ANSWERS)
    plan = read_plan(out)
    st = os.path.join(out, "fetch_status.txt")  # (folders from version 1.0.0 have none)
    if os.path.exists(st) and not open(st).read().startswith("COMPLETE"):
        raise FetchIncomplete("the last --fetch of this subject did not finish, or the plan is newer (%s); run --fetch "
                              "first" % st)
    for fn in os.listdir(out):  # a report made from earlier results must not stay next to the new ones
        if fn.startswith("report_") and fn.endswith(".psv"):
            os.remove(os.path.join(out, fn))
    rows = []; allc = {}
    for pl in plan:
        try:
            r, c = measure_one(cfg, out, pl)
        except Exception as e:  # noqa
            r, c = dict(plate="%s_%s" % (pl["survey"], pl["plate"]), status="error: %s" % e), []
        rows.append(r); allc[r["plate"]] = c
        log("  %-26s %s  refs %s rms %s\"  in box %s, not rejected %s, within 3 sigma %s: %s%s" % (
            r["plate"], r.get("mid", "")[:16], r.get("n_ref"), r.get("rms_arcsec"), r.get("n_in_box"),
            r.get("n_candidates"), r.get("n_within_3sigma"), r.get("result", r.get("status")),
            (" -> %+.2f\" %+.2f\" (+-%.2f\", %.2f\") mag %.1f, %.1f sigma%s" % (
                r["best_dra"], r["best_ddec"], r["best_sig_ra"], r["best_sig_dec"], r["best_mag"], r["best_dist_sigma"],
                (", %s %.2f +- %.1f" % (r["best_band"], r["best_band_mag"], r["best_rms_mag"]))
                if r.get("best_band") and np.isfinite(r.get("best_band_mag", float("nan"))) else ""))
            if "best_dra" in r else ""))
    write_json(os.path.join(out, "results.json"), dict(version=VERSION, rules=RULES, subject=cfg["designation"], plates=rows, candidates=allc,
                                                       gaia_answers=gaia_answers_since(gaia0)))
    keys = ["plate", "mid", "exp_min", "site", "mpc", "V", "pred_ra", "pred_dec", "ra3", "dec3", "smaa", "smia", "theta",
            "n_ref", "rms_arcsec", "n_in_box", "n_candidates", "n_within_3sigma", "result", "best_ra", "best_dec",
            "best_dra", "best_ddec", "best_sig_ra", "best_sig_dec", "best_dist_sigma", "best_mag", "best_snr",
            "best_band", "best_band_mag", "best_rms_mag", "best_note", "known_objects_in_box", "comparison_dates", "status", "reportable", "flag", "time_note",
            "header_dateobs"]
    with open(os.path.join(out, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow(r)
    log("-> results.csv, results.json, pictures/")

def poss1_time_lines(rows):
    """comment lines on how each POSS-I plate's time was made, under this version's rule: a red plate with Hill's own
    clock takes it on the start as written (hours and hundredths), one without it takes the survey median on the start
    rounded to the whole minute, and a blue plate takes the start rounded to the whole minute with no correction. The
    first line names the date's sources, read from the part of each time note after '; date'."""
    srcs = set()
    for r in rows:
        note = str(r.get("date_source") or r.get("time_note") or "")
        dpart = note[note.find("; date"):] if "; date" in note else ""
        if "Hill 2026" in dpart:
            srcs.add("Hill (2026)")
        if "Palomar log" in dpart:
            srcs.add("the Palomar log")
    out = ["obsTime = mid-exposure. Start read as hours and hundredths; UT date from %s." % " and ".join(sorted(srcs) or ["Hill (2026)"])]
    for r in rows:
        tau, src, lab = r.get("clock_min"), str(r.get("clock_source") or ""), r.get("label")
        if not (isinstance(tau, (int, float)) and math.isfinite(tau)):
            continue
        if r.get("clock_from_partner"):
            out.append("%s: clock %+.2f min, taken from its red partner plate (Hill (2026))." % (lab, tau))
        elif src.startswith("written start") or str(r.get("region", "")).startswith("XO"):
            out.append("%s: written start, rounded to the whole minute; no clock correction." % lab)
        elif "median" in src:
            out.append("%s: start rounded to the whole minute, clock %+.2f min (the survey median of Hill (2026))." % (lab, tau))
        elif "on_line 0)" in src:   # Hill's prior for the plate, with no asteroid trail on it (audit 4, m5)
            out.append("%s: clock %+.2f min (Hill (2026), his prior for this plate), on the start as written." % (lab, tau))
        else:
            out.append("%s: clock %+.2f min (Hill (2026), this plate), on the start as written." % (lab, tau))
    return out


def star_comments(rows, display):
    """the comment block of a star-mode report: 1.2.0's (mpc_report.comment_lines) with the time lines of this version's
    clock rule (poss1_time_lines) in place of 1.2.0's, which gave every plate Hill's clock and dated it from Hill alone.
    The settings' own comment lines are added by the writer."""
    text = ["Precovery of %s on POSS-I plates %s." % (display, mpc_report._join([r.get("label", "") for r in rows])),
            "Measured on Digitized Sky Survey scans (STScI), DSS plates %s." % mpc_report._join([r.get("region", "") for r in rows]),
            "Each plate refit to Gaia DR3 stars propagated to the plate epoch with proper motions."]
    text += poss1_time_lines(rows)
    for r in rows:
        nb = r.get("best_blend")
        if nb:
            text.append("%s: fitted jointly with a source %s\" away that blends with the image." % (
                r.get("label"), "/".join("%.1f" % v for v in nb)))
    text.append("rmsRA (RA*cos Dec) and rmsDec from the plate solution and artificial images placed on the plate; "
                "rmsTime from the plate clock.")
    if any(mpc_report.row_has_mag(r) for r in rows):
        text.append("mag: fitted peak, calibrated on isolated Gaia DR3 stars within 1 mag on the same plate, with G "
                    "and BP-RP converted to Cousins R (red plates) and Johnson B (blue plates) with the relations of "
                    "the Gaia DR3 documentation; no color term.")
    out = []
    for t in text:
        out += mpc_report._wrap(t)
    return out


def step_report(out, settings):
    """the report file for the MPC from results.json: report_<folder>.psv in the output folder"""
    res = json.load(open(os.path.join(out, "results.json")))
    rows = res["plates"]
    target = next((r.get("target_name") for r in rows if r.get("target_name")), "")
    path = os.path.join(out, "report_%s.psv" % safe_name(os.path.basename(os.path.normpath(out))))
    for fn in os.listdir(out):  # a report from an earlier run must not stay next to new results
        if fn.startswith("report_") and fn.endswith(".psv"):
            os.remove(os.path.join(out, fn))
    try:
        keep, _ = mpc_report.select_rows(rows)
        comments = star_comments(keep, mpc_report.object_ids(target)[2]) if keep else None
        rep = mpc_report.write_report(rows, target, settings, VERSION, path, comments=comments)
    except ValueError as e:  # SettingsError included
        log("-> no report: %s" % e)
        return None
    for plate, why in rep["held_back"]:
        log("  report: %s held back (%s)" % (plate, why))
    for plate in rep["no_mag"]:
        log("  report: %s written without a magnitude (see results.json)" % plate)
    st, txt = rep["validation"]
    if rep["path"] is None and st != "failed":
        log("-> no report: no night with two or more reportable positions")
        return rep
    if st == "failed":
        log("-> REPORT FAILED VALIDATION, kept as %s for inspection; do not submit it:\n%s" % (
            os.path.basename(rep["invalid_path"]), txt))
        return rep
    log("-> %s: %d positions (%s); validation: %s" % (os.path.basename(path), len(rep["written"]),
                                                     ", ".join(rep["written"]), st))
    return rep


# --------------------------------------------------------------------------------------------- self-test

def self_test():
    """synthetic plates in a real DSS header layout, with DSS-like correlated noise. Covers real POSS-I and UK Schmidt
    header formats; Hill's date and clock tables; a same-night partner plate; a faint static source; a Gaia star
    without proper motion; a neighbor on the other-date plate; a long tilted error ellipse with an impostor near the
    center; a known asteroid; SkyBoT's answer format and the known-object rules; the JSON writer; --object; missing
    uncertainties; header errors; blended neighbors; archive errors while planning; and the stated error bars against
    the real scatter."""
    import tempfile
    from astropy.io import fits
    rng = np.random.default_rng(7)
    ok = True

    def check(cond, what):
        nonlocal ok
        log("  %-4s %s" % ("ok" if cond else "FAIL", what))
        ok = ok and bool(cond)

    def make_header(ra_c, dec_c, n=240, date="15/03/54", ut="06:00:00", exp=45.0):
        h = fits.Header()
        h["NAXIS"] = 2; h["NAXIS1"] = n; h["NAXIS2"] = n
        ra_h = ra_c / 15.0; hh = int(ra_h); mm = int((ra_h - hh) * 60); ss = ((ra_h - hh) * 60 - mm) * 60
        h["PLTRAH"] = hh; h["PLTRAM"] = mm; h["PLTRAS"] = ss
        h["PLTDECSN"] = "-" if dec_c < 0 else "+"; ad = abs(dec_c)
        h["PLTDECD"] = int(ad); h["PLTDECM"] = int((ad - int(ad)) * 60); h["PLTDECS"] = ((ad - int(ad)) * 60 - h["PLTDECM"]) * 60
        h["XPIXELSZ"] = 25.284450; h["YPIXELSZ"] = 25.284450; h["PLTSCALE"] = 67.2
        h["EMULSION"] = "103aE"     # a POSS-I red plate unless a scene says otherwise
        h["PPO3"] = 176616.98338; h["PPO6"] = 177193.56115606
        h["AMDX1"] = 67.226; h["AMDX2"] = -0.23; h["AMDX3"] = 1.09; h["AMDX4"] = 1.2e-6; h["AMDX8"] = 2.3e-6
        h["AMDY1"] = 67.233; h["AMDY2"] = 0.226; h["AMDY3"] = -0.527; h["AMDY4"] = -7.3e-6; h["AMDY8"] = 2.2e-6
        X0 = h["PPO3"] / h["XPIXELSZ"]; Y0 = h["PPO6"] / h["YPIXELSZ"]
        h["CNPIX1"] = int(X0 - n / 2); h["CNPIX2"] = int(Y0 - n / 2)
        h["DATE-OBS"] = date; h["UT"] = ut; h["EXPOSURE"] = exp; h["TELESCOP"] = "Palomar 48-inch Schmidt"
        h["REGION"] = "XP000"; h["PLATEID"] = "T1"
        return h

    def render(h, ra, dec, mags, fwhm_pix=2.2, flaw=None, corr=0.74):
        """stars plus noise correlated like a DSS scan (Gaussian kernel 0.74 px; lag-1 correlation ~0.63)"""
        n = h["NAXIS1"]
        w = rng.normal(0, 1, (n, n))
        if corr:
            w = ndimage.gaussian_filter(w, corr); w /= w.std()
        img = 5000 + 40 * w
        x, y = dss_sky2pix(h, ra, dec)
        yy, xx = np.mgrid[1:n + 1, 1:n + 1]
        s_ = fwhm_pix / 2.3548
        for xi_, yi_, m in zip(x, y, mags):
            if 0 < xi_ < n + 1 and 0 < yi_ < n + 1:
                amp = 6000 * 10 ** (-0.4 * (m - 16))  # V = 19 at S/N ~7, as on real 1950s plates
                x0, y0 = int(xi_), int(yi_)
                ya, yb = max(0, y0 - 8), min(n, y0 + 8); xa, xb = max(0, x0 - 8), min(n, x0 + 8)
                img[ya:yb, xa:xb] += amp * np.exp(-((xx[ya:yb, xa:xb] - xi_) ** 2 + (yy[ya:yb, xa:xb] - yi_) ** 2) / (2 * s_ * s_))
        if flaw is not None:
            img[flaw[1] - 1, flaw[0] - 1] += 2500
        return img

    # ---------------- 1. header reading (real DSS header formats; Palomar's log; Hill's tables)
    tmp = tempfile.mkdtemp()
    tab = os.path.join(tmp, "dates.csv")
    with open(tab, "w") as f:
        f.write("plate,label,header_date,offset_days,source\nXE733,1029.0,1954-04-02,1.0,block rule\n"
                "XE676,1600.0,1956-05-07,1.0,Palomar log\nXE723,1619.0,1958-12-10,,unresolved\n")
    load_poss1_dates(tab)
    load_poss1_clock(os.path.join(tmp, "none.csv"))  # no per-plate clock table for the first cases (survey median)

    def hdr(**kw):
        x = fits.Header()
        for k_, v_ in kw.items():
            x["DATE-OBS" if k_ == "DATE_OBS" else k_] = v_
        return x
    P = dict(TELESCOP="Palomar Schmidt")

    def as_logged(h_, rec_, want_):
        """a synthetic POSS-I header made like a real one: the plate center of Palomar log record rec_ (None: keep the
        header's), and an OBSHA that fits the start want_ (UT), as the hour-angle check reads it"""
        if rec_ is not None:
            row_ = next(r_ for r_ in load_poss1_log_rows() if r_["rec"] == rec_)
            ra_h = row_["ra"] / 15.0; hh2 = int(ra_h); mm2 = int((ra_h - hh2) * 60); ad = abs(row_["dec"])
            h_["PLTRAH"] = hh2; h_["PLTRAM"] = mm2; h_["PLTRAS"] = ((ra_h - hh2) * 60 - mm2) * 60
            h_["PLTDECSN"] = "-" if row_["dec"] < 0 else "+"; h_["PLTDECD"] = int(ad)
            h_["PLTDECM"] = int((ad - int(ad)) * 60); h_["PLTDECS"] = ((ad - int(ad)) * 60 - h_["PLTDECM"]) * 60
        h_["OBSHA"] = 0.0
        h_["OBSHA"] = -hour_angle_diff(h_, want_) / 60.0
        return h_
    cases = [  # header, expected start (UT), expected reportable
        (as_logged(hdr(DATE_OBS="1956-05-07T05:07:00", EXPOSURE=45.0, REGION="XE676", PLATEID="0DGZ", PLTLABEL="E1600", **P), 677,
                   dt.datetime(1956, 5, 8, 5, 3, 12)), dt.datetime(1956, 5, 8, 5, 3, 12), True),  # Palomar's log: 21:04 PST on the evening of 7 May
        # E1029: the log's start (22:56 PST) is 67 min from the header's; with no clock of Hill's from asteroid trails on
        # the plate, its time cannot be confirmed (audit 4, M1); with one, it can (below)
        (as_logged(hdr(DATE_OBS="1954-04-02T05:82:00", EXPOSURE=45.0, REGION="XE733", PLATEID="0EGW", PLTLABEL="E1029", **P), 795,
                   dt.datetime(1954, 4, 3, 5, 48, 12)), dt.datetime(1954, 4, 3, 5, 48, 12), False),
        (as_logged(hdr(DATE_OBS="1954-04-02T06:65:00", EXPOSURE=12.0, REGION="XO733", PLATEID="A3RO", PLTLABEL="O1029", **P), 795,
                   dt.datetime(1954, 4, 3, 6, 39, 0)), dt.datetime(1954, 4, 3, 6, 39, 0), True),  # a blue plate: the written start as it stands
        # the negative cases name the rule that must fire, so that another rule cannot pass them by itself
        (hdr(DATE_OBS="1958-12-10T08:20:00", EXPOSURE=45.0, REGION="XE723", PLATEID="0X", PLTLABEL="E1619", **P), None, False, "POSS-I date not established"),
        (as_logged(hdr(DATE_OBS="1954-04-02T05:82:00", EXPOSURE=4.5, REGION="XE733", PLATEID="0EGW", PLTLABEL="E1029", **P), 795,
                   dt.datetime(1954, 4, 3, 5, 48, 12)), None, False, "slipped decimal"),
        (hdr(DATE_OBS="1983-04-17T13:00", EXPOSURE=60.0, TELESCOP="UK Schmidt - Doubl", REGION="S789", PLATEID="024P",
             PLTLABEL="J8488"), dt.datetime(1983, 4, 17, 12, 30, 0), False),  # UK Schmidt: header time = mid-exposure
        (as_logged(hdr(DATE_OBS="1954-04-02T05:82:00", EXPOSURE=45.0, REGION="XO733", PLATEID="A3RO", PLTLABEL="O1030", **P), 795,
                   dt.datetime(1954, 4, 3, 5, 49, 0)), None, False, "differs from the red plate's 1029"),
        (hdr(DATE_OBS="11/03/76", UT="17:38:00.00", EXPOSURE=70.0, EPOCH=1976.1932373047, TELESCOP="UK 48-inch Schmidt",
             REGION="S134", PLATEID="0025", PLTLABEL="J 2098"), dt.datetime(1976, 3, 11, 17, 3, 0), False),
        (hdr(DATE_OBS="11/03/76", UT="17:38:00.00", EXPOSURE=70.0, EPOCH=1976.2032, TELESCOP="UK 48-inch Schmidt",
             REGION="S134", PLATEID="0025", PLTLABEL="J 2098"), None, False),  # EPOCH 3.7 days off
    ]
    for case_ in cases:
        hh_, want, rep = case_[:3]
        why_ = case_[3] if len(case_) > 3 else None
        inf_ = plate_info(hh_)
        good = (inf_["reportable"] == rep) and (want is None or abs((inf_["start"] - want).total_seconds()) < 1) and (why_ is None or why_ in inf_["flag"])
        check(good, "header %-20s %-6s -> start %s, reportable %s %s" % (
            hh_["DATE-OBS"], hh_["PLTLABEL"], inf_["start"].isoformat(), inf_["reportable"], inf_["flag"]))
    if [x for x in cases[-1:] if "EPOCH" not in plate_info(x[0])["flag"]]:
        check(False, "EPOCH 3.7 days off is flagged")
    bad = [("minutes > 59 on a non-POSS-I plate", dict(DATE_OBS="1983-04-17T13:75", EXPOSURE=60.0, TELESCOP="UK Schmidt")),
           ("no EXPOSURE", dict(DATE_OBS="1983-04-17T13:10", TELESCOP="UK Schmidt")),
           ("no time of day", dict(DATE_OBS="1983-04-17", EXPOSURE=60.0, TELESCOP="UK Schmidt")),
           ("ISO time and UT disagree", dict(DATE_OBS="1983-04-17T13:10:00", UT="14:10:00", EXPOSURE=60.0, TELESCOP="UK Schmidt")),
           ("unknown telescope", dict(DATE_OBS="1983-04-17T13:10", EXPOSURE=60.0, TELESCOP="Oschin 48-inch"))]
    for what, kw in bad:
        try:
            plate_info(hdr(REGION="S1", PLATEID="1", PLTLABEL="J1", **kw))
            check(False, "%s refused" % what)
        except ValueError:
            check(True, "%s refused" % what)
    # Hill's per-plate clock: used for the red plate when the table has it (its blue partner keeps the written start);
    # a plate whose mid-exposure disagrees with Hill's time by more than 1 min is not reportable
    clk = os.path.join(tmp, "clock.csv")
    with open(clk, "w") as f:
        f.write("plate,on_line,tau_median,tau_q16,tau_q84,from_prior_centre,ut\n"
                "XE733,1,-0.60,-1.22,0.02,0.0,1954-04-03 06:11:06.000000000\n"
                "XE676,0,-1.11,-1.73,-0.48,0.0,1956-05-08 05:40:00.000000000\n")
    load_poss1_clock(clk)
    ck = [(as_logged(hdr(DATE_OBS="1954-04-02T05:82:00", EXPOSURE=45.0, REGION="XE733", PLATEID="0EGW", PLTLABEL="E1029", **P), 795,
                     dt.datetime(1954, 4, 3, 5, 48, 36)), dt.datetime(1954, 4, 3, 5, 48, 36), True),
          (as_logged(hdr(DATE_OBS="1954-04-02T06:65:00", EXPOSURE=12.0, REGION="XO733", PLATEID="A3RO", PLTLABEL="O1029", **P), 795,
                     dt.datetime(1954, 4, 3, 6, 39, 0)), dt.datetime(1954, 4, 3, 6, 39, 0), True),
          (as_logged(hdr(DATE_OBS="1956-05-07T05:07:00", EXPOSURE=45.0, REGION="XE676", PLATEID="0DGZ", PLTLABEL="E1600", **P), 677,
                     dt.datetime(1956, 5, 8, 5, 3, 5, 400000)), dt.datetime(1956, 5, 8, 5, 3, 5, 400000), False)]
    for hh_, want, rep_ in ck:
        inf_ = plate_info(hh_)
        check(abs((inf_["start"] - want).total_seconds()) < 1 and inf_["reportable"] == rep_ and
              ("no correction" if hh_["REGION"].startswith("XO") else "per-plate clock") in inf_["time_note"],
              "per-plate clock: %s %s -> start %s, reportable %s %s" % (hh_["REGION"], hh_["PLTLABEL"], inf_["start"].isoformat(),
                                                                         inf_["reportable"], inf_["flag"]))
    # audit 4, M1: a plate in Hill's table whose exposure the log does not confirm is not reportable, unless Hill timed it
    # from asteroid trails on it, when his plate time catches a wrong exposure (55 min instead of 45: the mid moves 5 min)
    m1a = plate_info(as_logged(hdr(DATE_OBS="1956-05-07T05:07:00", EXPOSURE=50.0, REGION="XE676", PLATEID="0DGZ", PLTLABEL="E1600", **P), 677,
                               dt.datetime(1956, 5, 8, 5, 3, 5, 400000)))
    m1b = plate_info(as_logged(hdr(DATE_OBS="1954-04-02T05:82:00", EXPOSURE=55.0, REGION="XE733", PLATEID="0EGW", PLTLABEL="E1029", **P), 795,
                               dt.datetime(1954, 4, 3, 5, 48, 36)))
    check(not m1a["reportable"] and "not tied to a Palomar log row" in m1a["flag"] and not m1b["reportable"] and "Hill's plate time" in m1b["flag"]
          and ck[0][0] is not None and plate_info(ck[0][0])["reportable"],
          "a plate the log does not confirm (exposure 50 min, the log's 45): not reportable (%s); one timed by Hill's trails stands, "
          "and an exposure off by 10 min there fails his plate time (%s)" % (m1a["flag"][:60], m1b["flag"][:60]))
    # the exception holds only when a log row of the field has the plate's number and its exposure (follow-up check,
    # finding 3): XE733 with EXPOSURE 55 and Hill's plate time made from it stays held
    clk55 = os.path.join(tmp, "clock55.csv")
    with open(clk55, "w") as f:
        f.write("plate,on_line,tau_median,tau_q16,tau_q84,from_prior_centre,ut\nXE733,1,-0.60,-1.22,0.02,0.0,1954-04-03 06:16:06.000000000\n")
    load_poss1_clock(clk55)
    m1c = plate_info(as_logged(hdr(DATE_OBS="1954-04-02T05:82:00", EXPOSURE=55.0, REGION="XE733", PLATEID="0EGW", PLTLABEL="E1029", **P), 795,
                               dt.datetime(1954, 4, 3, 5, 48, 36)))
    load_poss1_clock(clk)
    check(not m1c["reportable"] and "not tied to a Palomar log row" in m1c["flag"] and "Hill's plate time" not in m1c["flag"],
          "the trail-clock exception needs the log's plate number and exposure: an exposure of 55 min against the log's 45, with Hill's "
          "time made from it, is held (%s)" % m1c["flag"][:70])
    # an OBSHA of 'nan' is no hour angle (follow-up check, finding 6)
    h_nan = as_logged(hdr(DATE_OBS="1956-05-07T05:07:00", EXPOSURE=45.0, REGION="XE676", PLATEID="0DGZ", PLTLABEL="E1600", **P), 677,
                      dt.datetime(1956, 5, 8, 5, 3, 12))
    h_nan["OBSHA"] = "nan"           # as a header string; float("nan") from it
    check("no header hour angle" in plate_info(h_nan)["flag"], "OBSHA nan: no hour angle to check")
    try:
        require_target_names("()", "4197;", ["4197 Morpheus (1982 TA)"]); empty_ok = True
    except SubjectMismatch:
        empty_ok = False
    check(not empty_ok, "an empty designation gives no name to check")
    # audit 4, m1: a header without OBSHA cannot have its date and start checked
    h_noha = as_logged(hdr(DATE_OBS="1956-05-07T05:07:00", EXPOSURE=45.0, REGION="XE676", PLATEID="0DGZ", PLTLABEL="E1600", **P), 677,
                       dt.datetime(1956, 5, 8, 5, 3, 12))
    del h_noha["OBSHA"]
    i_noha = plate_info(h_noha)
    check(not i_noha["reportable"] and "no header hour angle" in i_noha["flag"], "no OBSHA in the header: not reportable (%s)" % i_noha["flag"])
    # the header hour angle against the written start (E1067: 19 min east at 07:24 UT on 25 May 1954)
    C564 = dict(PLTRAH=16, PLTRAM=7, PLTRAS=8.46, PLTDECSN="+", PLTDECD=5, PLTDECM=36, PLTDECS=26.2)
    for oh, rep_ in ((0.316667, True), (0.416667, False)):
        inf_ = plate_info(hdr(DATE_OBS="1954-05-24T07:40:00", EXPOSURE=45.0, REGION="XE564", PLATEID="099K", PLTLABEL="E1067", OBSHA=oh, **C564, **P))
        check(inf_["reportable"] == rep_ and (abs(inf_["hour_angle_diff_min"]) < 1.0) == rep_ and ("hour angle" in inf_["flag"]) != rep_,
              "hour angle check: OBSHA %.0f min -> difference %+.1f min, reportable %s %s" % (oh * 60, inf_["hour_angle_diff_min"], inf_["reportable"], inf_["flag"]))
    # a large clock offset (-3 min) can let the hour angle fit the next date too: then it cannot confirm the date, unless
    # Hill's clock for the plate comes from asteroid trails on it
    for on_line, rep_ in ((0, False), (2, True)):
        ck = os.path.join(tmp, "clock_ha_%d.csv" % on_line)
        with open(ck, "w") as f:
            f.write("plate,on_line,tau_median,tau_q16,tau_q84,from_prior_centre,ut\nXE564,%d,-3.00,-3.3,-2.7,0.0,1954-05-25 07:43:30\n" % on_line)
        load_poss1_clock(ck)
        inf_ = plate_info(hdr(DATE_OBS="1954-05-24T07:40:00", EXPOSURE=45.0, REGION="XE564", PLATEID="099K", PLTLABEL="E1067", OBSHA=0.305, **C564, **P))
        check(inf_["reportable"] == rep_ and ("cannot confirm the date" in inf_["flag"]) != rep_,
              "hour angle and a -3 min clock, %d asteroid trails on the plate -> reportable %s %s" % (on_line, inf_["reportable"], inf_["flag"]))
    load_poss1_clock(os.path.join(tmp, "none.csv"))
    # southern rows: the date comes from the Palomar log; reportable once a known answer has passed (Aten, 17 Nov 2026)
    C931 = dict(PLTRAH=21, PLTRAM=47, PLTRAS=16.7, PLTDECSN="-", PLTDECD=29, PLTDECM=25, PLTDECS=15.0)    # the log's field center, record 931
    for hh_, want in ((as_logged(hdr(DATE_OBS="1954-09-03T05:92:00", EXPOSURE=40.0, REGION="XE931", PLATEID="A2TN", PLTLABEL="ES8", **P, **C931), None,
                                 dt.datetime(1954, 9, 4, 5, 54, 12)), dt.datetime(1954, 9, 4, 5, 54, 12)),
                      (as_logged(hdr(DATE_OBS="1954-09-03T06:65:00", EXPOSURE=10.0, REGION="XO931", PLATEID="A3WU", PLTLABEL="OQ08", **P, **C931), None,
                                 dt.datetime(1954, 9, 4, 6, 39, 0)), dt.datetime(1954, 9, 4, 6, 39, 0))):
        inf_ = plate_info(hh_)
        check(abs((inf_["start"] - want).total_seconds()) < 1 and ("southern row" in inf_["flag"]) != SOUTH_ROWS_TESTED and "not established" not in inf_["flag"]
              and inf_["reportable"] == SOUTH_ROWS_TESTED and "record 931" in inf_["time_note"],
              "southern row %s -> start %s, reportable %s %s" % (hh_["PLTLABEL"], inf_["start"].isoformat(), inf_["reportable"], inf_["flag"]))
    # the log row is tied by field and time; in the block of fields whose log record equals the DSS region, the log's
    # plate number is one less than the label (record 866: the log's 174 is the header's E175, 22:17 PST, 45 min)
    C866 = dict(PLTRAH=17, PLTRAM=53, PLTRAS=39.5, PLTDECSN="-", PLTDECD=24, PLTDECM=1, PLTDECS=45.0)
    for hh_, want, rep_, what in (
            (as_logged(hdr(DATE_OBS="1950-07-13T06:28:00", EXPOSURE=45.0, REGION="XE866", PLATEID="0B1", PLTLABEL="E175", **P, **C866), None,
                       dt.datetime(1950, 7, 14, 6, 16, 12)), dt.datetime(1950, 7, 14, 6, 16, 12), True, "log 866"),
            (as_logged(hdr(DATE_OBS="1950-07-13T07:17:00", EXPOSURE=12.0, REGION="XO866", PLATEID="A1", PLTLABEL="O175", **P, **C866), None,
                       dt.datetime(1950, 7, 14, 7, 10, 0)), dt.datetime(1950, 7, 14, 7, 10, 0), True, "log 866"),
            (hdr(DATE_OBS="1950-07-13T06:28:00", EXPOSURE=45.0, REGION="XE866", PLATEID="0B1", PLTLABEL="E176", **P, **C866), None, False, "does not fit the label"),
            (hdr(DATE_OBS="1950-07-13T06:45:00", EXPOSURE=45.0, REGION="XE866", PLATEID="0B1", PLTLABEL="E175", **P, **C866), None, False, "not confirmed by the Palomar log"),
            (hdr(DATE_OBS="1950-07-13T07:17:00", EXPOSURE=12.0, REGION="XO866", PLATEID="A1", PLTLABEL="O176", **P, **C866), None, False, "not confirmed by the Palomar log")):
        inf_ = plate_info(hh_)
        txt = inf_["time_note"] + " " + inf_["flag"]
        check(inf_["reportable"] == rep_ and (want is None or abs((inf_["start"] - want).total_seconds()) < 1) and (what in txt or ("record 866" in txt and what == "log 866")),
              "log tie %s %s %s -> start %s, reportable %s; %s" % (hh_["REGION"], hh_["PLTLABEL"], hh_["DATE-OBS"], inf_["start"].isoformat(), inf_["reportable"], txt[-110:]))
    badclk = os.path.join(tmp, "badclock.csv")
    with open(badclk, "w") as f:
        f.write("plate,on_line,tau_median,tau_q16,tau_q84,from_prior_centre,ut\nXE733,1,-0.60,x,0.02,0.0,1954-04-03 06:11:06\n")
    try:
        load_poss1_clock(badclk)
        check(False, "a clock table with an unreadable row is refused")
    except ValueError:
        check(True, "a clock table with an unreadable row is refused")
    load_poss1_clock(os.path.join(tmp, "none.csv"))
    # a comparison plate with a telescope not known for reporting (POSS-II) is still used, dated by EPOCH
    hp2 = hdr(DATE_OBS="1991-06-10T08:30:00", EXPOSURE=50.0, EPOCH=1991.4389, TELESCOP="Oschin Schmidt - D",
              REGION="XP564", PLATEID="A1B2", PLTLABEL="F1234")
    try:
        plate_info(hp2); check(False, "POSS-II (Oschin) is not a reporting telescope")
    except ValueError:
        check(True, "POSS-II (Oschin) is not a reporting telescope")
    ci = comparison_info(hp2)
    check(ci["plate"] == "XP564_A1B2" and not ci["reportable"] and abs(decyear(ci["mid"]) - 1991.4389) < 1e-6,
          "POSS-II plate used as a comparison, dated by EPOCH (%s, %s)" % (ci["plate"], ci["mid"].isoformat()[:16]))
    ci2 = comparison_info(hdr(DATE_OBS="1991-06-10T08:30:00", EXPOSURE=50.0, TELESCOP="Oschin Schmidt - D", REGION="XP564",
                              PLATEID="A1B2", PLTLABEL="F1234"))
    check(ci2["mid"] == dt.datetime(1991, 6, 10, 8, 30) and not ci2["reportable"],
          "POSS-II plate without EPOCH dated by DATE-OBS (%s)" % ci2["mid"].isoformat()[:16])
    try:
        comparison_info(hdr(DATE_OBS="1991-06-10", EXPOSURE=50.0, TELESCOP="Oschin Schmidt - D", REGION="XP564",
                            PLATEID="A1B2", PLTLABEL="F1234"))
        check(False, "a comparison plate with no usable date or time is refused")
    except ValueError:
        check(True, "a comparison plate with no usable date or time is refused")
    bad_date = comparison_info(hdr(DATE_OBS="1952-08-22T05:53:00", EXPOSURE=55.0, TELESCOP="Oschin Schmidt - D", REGION="XP799",
                                   PLATEID="A0TP", PLTLABEL="SF05757", EMULSION="IIIaF"))
    good_date = comparison_info(hdr(DATE_OBS="1991-06-16T05:43:00", EXPOSURE=110.0, TELESCOP="Oschin Schmidt - D", REGION="XI799",
                                    PLATEID="A0SS", PLTLABEL="SN04021", EMULSION="IVN"))
    check("implausible" in bad_date["flag"] and "implausible" not in good_date["flag"],
          "a 1952 date on a POSS-II IIIaF plate is flagged; 1991 is not (%s)" % bad_date["flag"])
    load_poss1_dates(os.path.join(tmp, "none.csv"))  # an empty table for the rest of the test
    # ---------------- 2. SkyBoT's answer and the known-object rules
    # SkyBoT's real answers (VOTable), cut to the columns used here: a cone of 300" around RA 190.35549, Dec -3.96212 at
    # JD 2434887.688819 from Palomar (POSS-I plate XE675, Quaoar); and a field with nothing in it (RA 10, Dec +85)
    vo_head = ('<?xml version="1.0" encoding="UTF-8" ?>\n<vot:VOTABLE version="1.3" xsi:schemaLocation="http://www.ivoa.net/'
               'xml/VOTable/v1.3 http://www.ivoa.net/xml/VOTable/VOTable-1.3.xsd" xmlns:xsi="http://www.w3.org/2001/'
               'XMLSchema-instance" xmlns:vot="http://www.ivoa.net/xml/VOTable/v1.3" xmlns:stc="http://www.ivoa.net/xml/STC">\n'
               '<vot:INFO ID="status" name="QUERY_STATUS" value="OK"/>\n<vot:INFO ID="ticket" name="Ticket" value="%s"/>\n'
               '<vot:INFO ID="reqTarget" name="-c" value="%s"/>\n<vot:INFO ID="reqEpoch" name="Epoch" value="%s"/>\n'
               '<vot:INFO ID="supplier" name="Supplier" value="Provided by LTE/OBSPM/CNRS"/>\n<vot:RESOURCE name="Skybot.ConeSearch">'
               '<vot:DESCRIPTION>SkyBoT - List of the targets located in the FOV</vot:DESCRIPTION>\n')
    vo_fields = ('<vot:FIELD ID="num" name="Num" datatype="char" arraysize="6"/>\n'
                 '<vot:FIELD ID="name" name="Name" datatype="char" arraysize="32"/>\n'
                 '<vot:FIELD ID="ra" name="RA" ref="Ephemeris" datatype="char" arraysize="13" unit="h:m:s"/>\n'
                 '<vot:FIELD ID="de" name="DEC" ref="Ephemeris" datatype="char" arraysize="13" unit="d:m:s"/>\n'
                 '<vot:FIELD ID="class" name="Class" datatype="char" arraysize="24"/>\n'
                 '<vot:FIELD ID="magV" name="Mv" datatype="float" width="13" precision="2"/>\n'
                 '<vot:FIELD ID="errpos" name="ErrPos" datatype="float" width="10" precision="3" unit="arcsec"/>\n'
                 '<vot:FIELD ID="angdist" name="d" datatype="float" width="8" precision="3" unit="arcsec"/>\n'
                 '<vot:FIELD ID="dracosdec" name="dRAcosDec" datatype="double" width="12" unit="arcsec/h"/>\n'
                 '<vot:FIELD ID="ddec" name="dDEC" datatype="double" width="12" unit="arcsec/h"/>\n')
    vo_rows = [("50000", "Quaoar", "12 41 25.2785", "-03 57 43.369", "KBO&gt;Classical&gt;Main", "19.04", "3.637", "0.642",
                "-1.4334", "0.643"),
               ("409671", "2005 YY236", "12 41 23.4548", "-03 57 41.769", "MB&gt;Outer", "21.51", "0.427", "27.938", "-0.0715",
                "0.977"),
               ("-", "2008 UX294", "12 41 31.4411", "-03 53 35.424", "MB&gt;Middle", "22.57", "13.986", "264.584", "-8.5744",
                "-2.665")]
    q_cone, q_ep = "190.35548999999997-3.9621200000000001,rs=300", "2434887.688819"

    def votable(rows, nrows=None, res_info='<vot:INFO name="QUERY_STATUS" value="OK"/>\n', fields=None, data=None, cone=q_cone,
                ep=q_ep):
        tr = "".join("<vot:TR>%s</vot:TR>\n" % "".join("<vot:TD>%s</vot:TD>" % x for x in r) for r in rows)
        nr = "" if nrows == "absent" else ' nrows="%d"' % (len(rows) if nrows is None else nrows)
        return (vo_head % ("188053159621697502", cone, ep) + res_info +
                '<vot:TABLE ID="SkybotConeSearch_results" name="SkybotConeSearch"%s>\n' % nr + (fields or vo_fields)
                + (data or "<vot:DATA><vot:TABLEDATA>\n" + tr + "</vot:TABLEDATA>\n</vot:DATA>\n") + "</vot:TABLE>\n"
                "</vot:RESOURCE>\n</vot:VOTABLE>\n").encode()
    sky_ans = votable(vo_rows)
    sky_none = (vo_head % ("188053157801019808", "10+85,rs=120", q_ep) + '<vot:INFO name="QUERY_STATUS" value="ERROR">No '
                'solar system object was found in the requested FOV: RA(deg,hms) DEC(deg,dms): 10 (00:40:00.00) 85 '
                '(+85:00:00.00) EPOCH: 1954-05-25 04:31:53.96</vot:INFO>\n<vot:TABLE ID="SkybotConeSearch_results" '
                'name="SkybotConeSearch" nrows="0"><vot:DATA><vot:TABLEDATA></vot:TABLEDATA>\n</vot:DATA>\n</vot:TABLE>\n'
                '</vot:RESOURCE>\n</vot:VOTABLE>\n').encode()
    urls = []
    g = globals(); saved = g["http_get"]
    try:
        g["http_get"] = lambda url, **k_: (urls.append(url), sky_ans)[1]
        kn = known_objects("675", 2434887.688819, 190.35549, -3.96212, 300.0)
    finally:
        g["http_get"] = saved
    sky_err = (vo_head % ("1", q_cone, q_ep)).replace(  # the error SkyBoT gave once for a 1994 plate (the same query worked later)
        '<vot:INFO ID="status" name="QUERY_STATUS" value="OK"/>', '<vot:INFO ID="status" name="QUERY_STATUS" value="ERROR">'
        'SkyBoT comet conesearch -&gt; Bad request: Epoch 2434887.688819 not available...</vot:INFO>', 1).encode() + \
        b"</vot:RESOURCE></vot:VOTABLE>"
    seq = [sky_err, sky_ans]; n_sky = []; wait0 = g["SKYBOT_RETRY_WAIT"]
    try:
        g["SKYBOT_RETRY_WAIT"] = 0.0
        g["http_get"] = lambda url, **k_: (n_sky.append(1), seq[min(len(n_sky), 2) - 1])[1]
        kn_r = known_objects("675", 2434887.688819, 190.35549, -3.96212, 300.0); n_retry_sky = len(n_sky); del n_sky[:]
        g["http_get"] = lambda url, **k_: (n_sky.append(1), sky_err)[1]
        try:
            known_objects("675", 2434887.688819, 190.35549, -3.96212, 300.0); r_sky = None
        except RuntimeError as e:
            r_sky = str(e)
    finally:
        g["http_get"], g["SKYBOT_RETRY_WAIT"] = saved, wait0
    check(len(kn_r) == 3 and n_retry_sky == 2 and r_sky is not None and "not available" in r_sky and len(n_sky) == 3,
          "SkyBoT: an error answer is asked again (SkyBoT sometimes fails a query that works later); after 3 the check fails")
    qa = urllib.parse.parse_qs(urllib.parse.urlsplit(urls[0]).query) if urls else {}
    check(urls and urls[0].startswith(SKYBOT_URL) and qa.get("-ep") == ["2434887.688819"] and qa.get("-observer") == ["675"]
          and qa.get("-rs") == ["300"] and qa.get("-filter") == ["0"] and qa.get("-mime") == ["votable"],
          "SkyBoT asked for the plate's time, site (-observer; SkyBoT ignores -loc) and cone, with no filter on errors")
    dk = [math.hypot(k["xi"], k["eta"]) for k in kn]
    check([k["label"] for k in kn] == ["50000 Quaoar", "409671 2005 YY236", "2008 UX294"] and kn[0]["V"] == 19.04
          and abs(kn[2]["err"] - 13.986) < 1e-9 and kn[0]["cls"] == "KBO>Classical>Main" and kn[2]["dra"] == -8.5744
          and max(abs(d_ - float(r_[7])) for d_, r_ in zip(dk, vo_rows)) < 0.01,
          "SkyBoT rows read: names, V, error, class, motion, and distances as SkyBoT gives them (%s)"
          % ", ".join("%.3f\"" % d_ for d_ in dk))
    check(abs(kn[0]["xi"] + 0.585) < 0.01 and abs(kn[0]["eta"] - 0.263) < 0.01,
          "SkyBoT offsets have the right signs: Quaoar %+.3f\" east, %+.3f\" north of the center" % (kn[0]["xi"], kn[0]["eta"]))
    check(parse_skybot(sky_none, expect=(2434887.688819, 10.0, 85.0, 120)) == [],
          "SkyBoT: 'No solar system object was found' is 'no objects'")
    bad_vo = [("an HTML page", b"<html><body>Service unavailable</body></html>"),
              ("JSON", b'[{"Name": "x"}]'),
              ("a failed query", (vo_head % ("1", "x", q_ep)).replace('value="OK"', 'value="ERROR"', 1).encode()
               + b"</vot:RESOURCE></vot:VOTABLE>"),
              ("a resource error other than 'none found'", votable([], res_info='<vot:INFO name="QUERY_STATUS" value="ERROR">'
                                                                         'Epoch out of range</vot:INFO>\n')),
              ("'none found' with rows", votable(vo_rows[:1], res_info='<vot:INFO name="QUERY_STATUS" value="ERROR">No solar '
                                                 'system object was found</vot:INFO>\n')),
              ("an OK answer with no rows", votable([])),
              ("an answer without nrows", votable(vo_rows, nrows="absent")),
              ("fewer rows than nrows", votable(vo_rows, nrows=4)),
              ("rows not as TABLEDATA", votable(vo_rows, data="<vot:DATA><vot:BINARY><vot:STREAM encoding=\"base64\">AAAA"
                                                "</vot:STREAM></vot:BINARY></vot:DATA>\n")),
              ("no position-error column", votable([r[:6] for r in vo_rows], fields="".join(vo_fields.split("\n")[:6]) + "\n")),
              ("a row without a place", votable([("1", "x", "", "", "", "", "", "", "", "")])),
              ("an answer for another epoch", votable(vo_rows, ep="2434888.688819")),
              ("an answer for another cone", votable(vo_rows, cone="190.36548999999997-3.9621200000000001,rs=300"))]
    for what, raw_ in bad_vo:
        try:
            parse_skybot(raw_, expect=(2434887.688819, 190.35549, -3.96212, 300))
            check(False, "SkyBoT: %s is an error, not 'no objects'" % what)
        except RuntimeError:
            check(True, "SkyBoT: %s is an error, not 'no objects'" % what)
    nk = [name_keys([x]) for x in ("50000 Quaoar (2002 LM60)", "(2026 ED138)", "2026", "2026ED138", "185643 (2040 P-L)",
                                   "(50000) Quaoar")]
    check(nk == [({"50000"}, {"quaoar", "2002 lm60"}), (set(), {"2026 ed138"}), ({"2026"}, set()), (set(), {"2026 ed138"}),
                 ({"185643"}, {"2040 p-l"}), ({"50000"}, {"quaoar"})],
          "names read as numbers, names and designations (Horizons' '50000 Quaoar (2002 LM60)'; '2026 ED138' is not 2026)")
    check(_is_target(dict(num="50000", name="Quaoar"), name_keys(["2002 LM60", "50000 Quaoar (2002 LM60)"]))
          and not _is_target(dict(num="", name="2026 BC12"), name_keys(["2026"]))
          and not _is_target(dict(num="150000", name="Beta"), name_keys(["50000"]))
          and not _is_target(dict(num="", name="C/2026 A1"), name_keys(["2026"])),
          "the target is found by its exact number or name: '50000' is not '150000', '2026' is not '2026 BC12'")

    def kobj(name, x, y, V, err, num="", cls="MB>Outer", dra=float("nan"), ddec=float("nan")):
        return dict(num=num, name=name, label=(num + " " + name).strip(), xi=x, eta=y, V=V, err=err, cls=cls, dra=dra,
                    ddec=ddec, ra=float("nan"), dec=float("nan"))
    kc = [dict(dra_arcsec=0.0, ddec_arcsec=0.0, mag_g_scale=19.0),      # 0 the target's image
          dict(dra_arcsec=50.0, ddec_arcsec=0.0, mag_g_scale=18.0),     # 1 at a well-placed known asteroid
          dict(dra_arcsec=-50.0, ddec_arcsec=0.0, mag_g_scale=19.0),    # 2 at a known asteroid predicted 4.5 mag fainter
          dict(dra_arcsec=0.0, ddec_arcsec=50.0, mag_g_scale=19.0),     # 3 40" from an object placed to 15" (3 sigma 45")
          dict(dra_arcsec=100.0, ddec_arcsec=-100.0, mag_g_scale=19.0),  # 4 12" from a well-placed object
          dict(dra_arcsec=-100.0, ddec_arcsec=100.0, mag_g_scale=19.0),  # 5 3" from a comet predicted much fainter
          dict(dra_arcsec=150.0, ddec_arcsec=0.0, mag_g_scale=19.0),    # 6 20" from a moving asteroid's mid-exposure place,
          dict(dra_arcsec=130.0, ddec_arcsec=20.0, mag_g_scale=19.0)]   # 7 5" from its path; 20" off its path
    for c_ in kc:
        c_.update(rejected="", note="")
    objs = [kobj("Quaoar", 0.3, -0.2, 19.0, 3.6, num="50000", cls="KBO>Classical>Main"), kobj("Alpha", 52.0, 3.0, 18.5, 0.5, "12345"),
            kobj("2010 AB1", -48.0, 1.0, 23.5, 0.4), kobj("2011 CD2", 0.0, 90.0, 19.0, 15.0),
            kobj("2012 EF3", 30.0, 30.0, 19.0, 300.0), kobj("2013 GH4", 112.0, -100.0, 18.0, 1.0),
            kobj("C/1954 A1", -103.0, 100.0, 25.0, 2.0, cls="Comet"), kobj("2015 XY1", 130.0, 0.0, 19.5, 1.0, dra=40.0, ddec=0.0),
            kobj("2016 ZZ9", 20.0, 0.0, 24.5, 50.0), kobj("Beta", 400.0, 400.0, 18.0, 1.0, "150000")]
    pcov = np.diag([(2.0 / 3.0) ** 2, (2.0 / 3.0) ** 2])  # a prediction good to 2" (3 sigma)
    others, target, possible = known_object_verdicts(kc, objs, name_keys(["Quaoar", "50000"]), 45.0, 19.0, pcov)
    rj = [c_["rejected"] for c_ in kc]
    check([t_["name"] for t_ in target] == ["50000 Quaoar"] and len(others) == 9 and not possible,
          "the target is set aside (and '50000' is not '150000 Beta')")
    check(rj == ["", "known object 12345 Alpha", "", "", "", "", "known object 2015 XY1", ""]
          and "too faint" in kc[2]["note"],
          "asteroids placed to 5\": rejected within max(10\", 3 x error) of their path during the exposure; not one "
          "2 mag fainter than the source, not 12\" away")
    check(kc[3].get("known_uncertain") == ["2011 CD2"] and kc[5].get("known_uncertain") == ["C/1954 A1"]
          and not any(c_.get("known_uncertain") for c_ in kc[:3] + kc[4:5] + kc[6:]),
          "asteroids placed to 5-200\" and comets reject nothing and mark the sources they could be (an asteroid not if "
          "far too faint); an asteroid placed to 300\" only listed")
    ck_ = name_keys(["60558", "Echeclus", "60558 Echeclus (2000 EC98)"])  # SkyBoT's real rows for Echeclus, 1954 May 25
    check(_is_target(dict(num="P/Echeclus", name="174P"), ck_) and _is_target(dict(num="60558", name="Echeclus"), ck_)
          and not _is_target(dict(num="P/NEAT", name="166P"), ck_),
          "the target's comet entry ('P/Echeclus 174P' for (60558) Echeclus) is the target too")
    kc3 = [dict(dra_arcsec=5.0, ddec_arcsec=0.0, mag_g_scale=19.0, rejected="", note="") for _ in range(3)]
    for c_, e_ in zip(kc3, (199.0, 201.0, 2000.0)):
        known_object_verdicts([c_], [kobj("Quaoar", 0.3, -0.2, 19.0, 3.6, num="50000"),     # the target listed, as SkyBoT does
                                     kobj("C/1954 Z9", 0.0, 0.0, 18.0, e_, cls="Comet"), kobj("2017 AA1", 0.0, 0.0, 19.0, e_)],
                              name_keys(["Quaoar"]), 45.0, 19.0, pcov)
    check([c_.get("known_uncertain") for c_ in kc3] == [["C/1954 Z9", "2017 AA1"], ["C/1954 Z9"], ["C/1954 Z9"]],
          "a comet marks the sources near its path however uncertain its place; an asteroid placed worse than 200\" does not "
          "(%s)" % [c_.get("known_uncertain") for c_ in kc3])
    kc2 = [dict(dra_arcsec=0.0, ddec_arcsec=0.0, mag_g_scale=19.0, rejected="", note="")]
    others2, target2, possible2 = known_object_verdicts(kc2, objs, name_keys(["2002 LM60"]), 45.0, 19.0, pcov)
    check(not target2 and [p_["name"] for p_ in possible2] == ["50000 Quaoar"] and not kc2[0]["rejected"],
          "a target listed by SkyBoT under another name is taken as possibly the target: it rejects nothing")
    # ---------------- the DSS archive's pages: 'no plate here' against error pages (real answers of 31 Oct 2026:
    # POSS-I red at RA 100, Dec -70, where POSS-I has no plates; and a request with Dec 95)
    dss_none = (b'<HTML>\n'
                b'<HEAD> <TITLE>ERROR</TITLE> </HEAD>\n'
                b'<BODY>\n'
                b'<H1>ERROR</H1>\n'
                b'<P><HR><P>\n'
                b'Something went wrong; the image file was not created.\n'
                b'<PRE>\n'
                b'data +06 40 00.00 -70 00 00.00 1.00 1.00\n'
                b'Calibration and image data not available for field data...\n'
                b'\n'
                b'\n'
                b'\t\t\t        GetImage\n'
                b'\n'
                b'\t\t\t       Version 3.0\n'
                b'\n'
                b'\t\t        Copyright (c) 1993-2005,\n'
                b'      Association of Universities for Research in Astronomy, Inc.\n'
                b'\t\t          All Rights Reserved.\n'
                b'\n'
                b'Reading plate list: /ifs/archive/ops/mast/public/dss/headers/poss1_red.v30.lis...\n'
                b'List version 3\n'
                b'\n'
                b'\n'
                b'Field                  RA(J2000)   Dec(J2000)  Region PlId   Epoch    X     Y   Width  Hght Dsc\n'
                b'----                 ------------ ------------ ------ ---- -------- ----- ----- ----- ----- ---\n'
                b'\n'
                b'FATAL ERROR:\n'
                b'\n'
                b'\t"Aborting GetImage..."\n'
                b'\n'
                b'Program aborted.\n'
                b'\n'
                b'\n'
                b'\n'
                b'  REQUEST_URI: /cgi-bin/dss_search?v=poss1_red&r=100.000000&d=-70.000000&h=1.00&w=1.00&e=J2000&f=fits&c=none\n'
                b'  UNIQUE_ID: auVY9VQzi-ZSJGI8zSk8UAAAAc4\n'
                b'</PRE>\n'
                b'<P><HR><P>\n'
                b'<ADDRESS><A HREF="mailto:archive@stsci.edu">archive@stsci.edu</A></ADDRESS>\n'
                b'\n'
                b'</BODY>\n'
                b'</HTML>\n')
    dss_bad = (b'<HTML>\n'
               b'<HEAD><TITLE>Error</TITLE></HEAD>\n'
               b'<BODY>\n'
               b'<H1>Error</H1>\n'
               b'<P><HR><P>\n'
               b'<PRE>\n'
               b'RA out of range: 100.000000\n'
               b'(0 < RA <= 24h or 360&deg;)\n'
               b'\n'
               b'<a href="/dss/dss_help.html#coordinates">Help on coordinates...</a>\n'
               b'\n'
               b'</PRE>\n'
               b'<P><HR><P>\n'
               b'<ADDRESS><A HREF="mailto:archive@stsci.edu">archive@stsci.edu</A></ADDRESS>\n'
               b'\n'
               b'</BODY>\n'
               b'</HTML>\n')
    dss_lost = dss_none.replace(b"----                 ------------ ------------ ------ ---- -------- ----- ----- ----- ----- ---\n",
                                b"----                 ------------ ------------ ------ ---- -------- ----- ----- ----- ----- ---\n"
                                b"XE111                06 40 00.00 -70 00 00.00 XE111  0ABC 1954.123 10000 10000   300   300  1\n")
    dss_busy = b"<HTML><BODY><H1>Busy</H1>The jukebox is busy; please try again later.</BODY></HTML>"
    check(dss_page(dss_none)[0] == "none" and all(dss_page(x)[0] == "error" for x in (dss_bad, dss_lost, dss_busy, b"")),
          "DSS: the 'no plate here' page is told apart from error pages (busy, bad request, a listed plate not made)")
    calls = []
    g = globals(); saved = (g["http_get"], g["DSS_RETRY_WAIT"])
    fake_fits = io.BytesIO()
    hf = make_header(169.85, -10.95, n=40)
    fits.PrimaryHDU(np.zeros((40, 40), np.int16), hf).writeto(fake_fits)
    try:
        g["DSS_RETRY_WAIT"] = 0.0
        g["http_get"] = lambda url, **k_: (calls.append(url), dss_none)[1]
        r_none = fetch_dss("poss1_red", 100.0, -70.0, 1.0); n_none = len(calls); del calls[:]
        answers = [dss_busy, dss_busy, fake_fits.getvalue()]
        g["http_get"] = lambda url, **k_: (calls.append(url), answers[len(calls) - 1])[1]
        r_retry = fetch_dss("poss1_red", 169.85, -10.95, 1.0); n_retry = len(calls); del calls[:]
        g["http_get"] = lambda url, **k_: (calls.append(url), dss_busy)[1]
        try:
            fetch_dss("poss1_red", 169.85, -10.95, 1.0); r_err = None
        except RuntimeError as e:
            r_err = str(e)
        n_err = len(calls)
    finally:
        g["http_get"], g["DSS_RETRY_WAIT"] = saved
    check(r_none is None and n_none == 1, "DSS: 'no plate here' is no plate, asked once")
    bare = io.BytesIO(); fits.PrimaryHDU(np.zeros((10, 10), np.int16)).writeto(bare)
    try:
        g["http_get"] = lambda url, **k_: bare.getvalue()
        try:
            fetch_dss("poss1_red", 169.85, -10.95, 1.0); r_bare = "no error"
        except RuntimeError as e:
            r_bare = str(e)
    finally:
        g["http_get"] = saved[0]
    check("plate solution" in r_bare, "DSS: a FITS answer without a plate solution is an error, not 'no plate'")
    check(r_retry is not None and n_retry == 3 and r_err is not None and "error page" in r_err and n_err == 3,
          "DSS: an error page is asked again, and after 3 an error, never 'no plate' (%s)" % (r_err or "")[:60])
    # ---------------- Gaia: ESA's archive first, ARI Heidelberg's copy when ESA does not answer with the table
    tab_ = (b"source_id,ra,dec,pmra,pmdec,phot_g_mean_mag,bp_rp\r\n"
            b"30,10.7,-20.35,,,,\r\n9,10.5,-20.25,3.5,-1.25,15.5,0.9\r\n10,10.6,-20.3,,,20.75,\r\n\r\n")
    page_ = b"<!doctype html><html><head><title>Gaia Science Archive</title></head><body>down</body></html>"
    other_ = b"source_id,ra,dec\n1,10.5,-20.25\n"
    cut_ = tab_ + b"4,10.8,-20.4"                    # cut inside its last row
    errl_ = tab_ + b"ERROR: the query was aborted\r\n"
    nopos_ = tab_ + b"5,,,1.0,2.0,19.5,0.5\r\n"
    noid_ = tab_ + b"x5,10.8,-20.4,1.0,2.0,19.5,0.5\r\n"
    cr_ = tab_ + b"4,10.8\r,-20.4,,,,\r\n"            # a stray CR inside a row: the CSV reader stops
    ESA_, ARI_ = "gea.esac.esa.int", "gaia.ari.uni-heidelberg.de"
    down_ = RuntimeError("GET failed after 3 tries: (timed out)")
    g = globals(); saved = (g["http_get"], dict(GAIA_ANSWERS), set(_GAIA_FAILED), g["GAIA_CAP"])
    asked = []

    def gstep_(script, fn=gaia_cone):
        """one query with the servers answering as in script: (array or None, error text, hosts asked, queries sent,
        tables counted by server)"""
        def get_(url, **k_):
            host_ = urllib.parse.urlsplit(url).hostname
            asked.append((host_, url.split("?", 1)[1]))
            if isinstance(script[host_], Exception):
                raise script[host_]
            return script[host_]
        g["http_get"] = get_; before_ = dict(GAIA_ANSWERS)
        try:
            r_, e_ = fn(10.6, -20.3, 0.2), ""
        except Exception as e:  # noqa  (any error is for the checks below to judge, not a crash)
            r_, e_ = None, "%s: %s" % (type(e).__name__, e)
        a_ = [h_ for h_, _ in asked]; q_ = [u_ for _, u_ in asked]; del asked[:]
        return r_, e_, a_, q_, gaia_answers_since(before_)
    try:
        GAIA_ANSWERS.clear(); _GAIA_FAILED.clear()
        s1_ = gstep_({ESA_: tab_, ARI_: down_})
        s2_ = gstep_({ESA_: page_, ARI_: tab_}, gaia_faint_cone)
        s3_ = gstep_({ESA_: tab_, ARI_: tab_})
        s4_ = gstep_({ESA_: tab_, ARI_: down_})
        s5_ = gstep_({ESA_: down_, ARI_: other_})
        broken_ = []
        for bad_ in (cut_, errl_, nopos_, noid_, cr_):
            _GAIA_FAILED.clear(); broken_.append(gstep_({ESA_: bad_, ARI_: tab_}))
        _GAIA_FAILED.clear(); s9_ = gstep_({ESA_: cut_, ARI_: errl_})
        _GAIA_FAILED.clear(); s10_ = gstep_({ESA_: nopos_, ARI_: down_})
        _GAIA_FAILED.clear(); gstep_({ESA_: down_, ARI_: down_})
        s11_ = gstep_({ESA_: page_, ARI_: tab_})
        s12_ = gstep_({ESA_: tab_, ARI_: tab_})
        g["GAIA_CAP"] = 3; _GAIA_FAILED.clear()
        s13_ = gstep_({ESA_: tab_, ARI_: tab_})
        s14_ = gstep_({ESA_: page_, ARI_: tab_})
    finally:
        g["http_get"], g["GAIA_CAP"] = saved[0], saved[3]
        GAIA_ANSWERS.clear(); GAIA_ANSWERS.update(saved[1]); _GAIA_FAILED.clear(); _GAIA_FAILED.update(saved[2])
    nan_ = lambda a_: [bool(np.isnan(v_)) for v_ in a_]  # noqa: E731
    c1_ = s1_[0]
    check(c1_ is not None and c1_.shape == (3, 6) and np.allclose(c1_[0], [10.5, -20.25, 3.5, -1.25, 15.5, 0.9])
          and nan_(c1_[1]) == [False, False, True, True, False, True] and nan_(c1_[2]) == [False, False, True, True, True, True]
          and np.allclose(c1_[:, 0], [10.5, 10.6, 10.7]) and s1_[2] == [ESA_] and s1_[4] == {"ESA": 1},
          "Gaia: ESA's table is read in numeric source_id order (empty fields nan, a blank last line passed over), counted, "
          "and ARI is not asked %s" % (s1_[1:3],))
    check(s2_[2] == [ESA_, ARI_] and len(set(s2_[3])) == 1 and "phot_g_mean_mag+%3E%3D+21.00" in s2_[3][0]
          and c1_ is not None and s2_[0] is not None and np.array_equal(s2_[0], c1_, equal_nan=True) and s2_[4] == {"ARI": 1},
          "Gaia: ESA's maintenance page sends the same query to ARI, whose table is used and counted %s" % (s2_[1:3],))
    check(s3_[2] == [ARI_] and s4_[2] == [ARI_, ESA_] and s4_[0] is not None and s4_[4] == {"ESA": 1},
          "Gaia: after ESA failed, ARI is asked first for the rest of the run, and ESA again when ARI fails %s" % ((s3_[2], s4_[2]),))
    check(s5_[0] is None and s5_[2] == [ESA_, ARI_] and "ESA: GET failed" in s5_[1] and "ARI: unexpected answer" in s5_[1],
          "Gaia: no table from either server (one down, one a table without the columns) is an error naming both")
    check(all(r_ is not None and np.array_equal(r_, c1_, equal_nan=True) and a_ == [ESA_, ARI_] for r_, _, a_, _, _ in broken_)
          and "ESA: line 6 has 3 fields, not 7" in s9_[1] and "ARI: line 6 has 1 fields, not 7" in s9_[1]
          and "ESA: line 6 has no position" in s10_[1] and "source_id 'x5'" in (gaia_table(noid_.decode())[1] or "")
          and (gaia_table(cr_.decode())[1] or "").startswith("not readable as CSV"),
          "Gaia: a table cut inside a row, ending in an error line, with a row without position or a source_id that is "
          "not a number, or that the CSV reader cannot read, is not used; the other server is asked (%s | %s)"
          % (s9_[1][:90], s10_[1][:50]))
    check(s11_[2] == [ESA_, ARI_] and s12_[2] == [ARI_],
          "Gaia: a server that answers again is no longer asked last (%s)" % (s12_[2],))
    check(s13_[0] is None and "row cap" in s13_[1] and s13_[2] == [ESA_] and s13_[4] == {}
          and s14_[0] is None and "row cap" in s14_[1] and s14_[2] == [ESA_, ARI_] and s14_[4] == {},
          "Gaia: a table at the row cap is refused from either server, not counted, and the other server is not asked "
          "(%s, %s)" % (s13_[2], s14_[2]))
    check(all(urllib.parse.urlsplit(u_).hostname in HOSTS for _, u_ in GAIA_TAP),
          "Gaia: both servers are on the list of hosts the tool may ask")
    # ---------------- the JSON writer and --object
    jp = os.path.join(tmp, "nan.json")
    write_json(jp, dict(a=float("nan"), b=[float("inf"), np.float64("nan"), np.int64(5), 1.5], c=(1, "x")))

    def strict(c_):
        raise ValueError(c_)
    try:
        jr = json.loads(open(jp).read(), parse_constant=strict)
        check(jr == dict(a=None, b=[None, None, 5, 1.5], c=[1, "x"]), "results.json is standard JSON: NaN and infinity as null")
    except ValueError as e:
        check(False, "results.json is standard JSON: NaN and infinity as null (%s)" % e)
    oc = [object_subject("2026ED138", [1950, 1958]), object_subject("(50000) Quaoar", [1950, 1958], ["poss1_red"]),
          object_subject("Quaoar", [1975, 2000]), object_subject("2026", [1954, 1954]), object_subject("2040 P-L", [1960, 1960]),
          object_subject("2026 ed138", [1954, 1954]), object_subject("(2026 ED138)", [1954, 1954]),
          object_subject("1125 t-2", [1954, 1954])]
    check(oc[0][0]["horizons_command"] == "DES=2026 ED138;" and oc[0][0]["names"] == ["2026 ED138"]
          and oc[0][1] == "2026_ED138_1950-1958" and "surveys" not in oc[0][0]
          and oc[1][0]["horizons_command"] == "50000;" and oc[1][0]["names"] == ["50000", "Quaoar"]
          and oc[1][0]["surveys"] == ["poss1_red"] and oc[2][0]["horizons_command"] == "Quaoar;"
          and oc[3][0]["horizons_command"] == "2026;" and oc[4][0]["horizons_command"] == "DES=2040 P-L;"
          and oc[5][0]["horizons_command"] == oc[6][0]["horizons_command"] == "DES=2026 ED138;"
          and oc[5][1] == "2026_ED138_1954-1954" and oc[7][0]["horizons_command"] == "DES=1125 T-2;",
          "--object: designation, number and name read (%s)" % "; ".join(o_[0]["horizons_command"] for o_ in oc))
    nbad = 0
    for args_ in (("C/2019 Y4", [1950, 1958]), ("2026 ED138", [1958, 1950]), ("2026 ED138", [1950, 1958], ["poss3"]),
                  ("2026 A1", [1950, 1958])):
        try:
            object_subject(*args_)
        except ValueError:
            nbad += 1
    check(nbad == 4, "--object refuses a comet designation, reversed years, an unknown survey and '2026 A1'")
    mm = []
    for cf_, tg_ in ((dict(designation="x", names=["Quaoar", "50000"], horizons_command="50000;"), "50000 Quaoar (2002 LM60)"),
                     (dict(designation="x", names=["2026", "ed138"], horizons_command="2026;"), "2026 Cottrell (1955 FF)"),
                     (dict(designation="x", names=["Eris"], horizons_command="Eris;"), "136199 Eris (2003 UB313)")):
        try:
            check_target_names(cf_, tg_); mm.append(True)
        except SubjectMismatch:
            mm.append(False)
    check(mm == [True, False, True], "the plan stops when the subject's names are not names of the object Horizons found")
    # ---------------- 3. the measuring scenario
    ra_c, dec_c = 169.85, -10.95
    h1 = make_header(ra_c, dec_c)
    N = 140
    gra = ra_c + rng.uniform(-0.055, 0.055, N) / math.cos(math.radians(dec_c))
    gdec = dec_c + rng.uniform(-0.055, 0.055, N)
    gcat = np.column_stack([gra, gdec, rng.normal(0, 15, N), rng.normal(0, 15, N), rng.uniform(15.5, 19.5, N)])
    pra, pdec = dss_pix2sky(h1, (h1["NAXIS1"] + 1) / 2.0, (h1["NAXIS2"] + 1) / 2.0)
    pra = float(pra); pdec = float(pdec)
    ep1 = gaia_at_epoch(gcat, 1954.2); ep2 = gaia_at_epoch(gcat, 1989.3)
    e1x, e1y = tangent(ep1[:, 0], ep1[:, 1], pra, pdec); e2x, e2y = tangent(ep2[:, 0], ep2[:, 1], pra, pdec)
    used = []

    def clear(x, y, r=15.0):
        return (min(np.min(np.hypot(e1x - x, e1y - y)), np.min(np.hypot(e2x - x, e2y - y))) > r and
                all(math.hypot(x - u[0], y - u[1]) > 25 for u in used) and abs(x) < 95 and abs(y) < 95)
    # a long thin error ellipse tilted at -40 deg: 3-sigma 90" x 3"
    TH = -40.0; ux, uy = math.cos(math.radians(TH)), math.sin(math.radians(TH)); vx, vy = -uy, ux

    def pick(cands_):
        for c_ in cands_:
            if clear(*c_):
                used.append(c_); return c_
        raise RuntimeError("self-test: no clear spot")
    OBJ = pick([(a_ * ux, a_ * uy) for a_ in list(np.arange(40, 66, 1.0)) + list(np.arange(-40, -66, -1.0))])  # on the line
    IMP = pick([(a_ * ux + p_ * vx, a_ * uy + p_ * vy) for p_ in (12, -12, 14, -14, 16, -16) for a_ in range(-15, 16, 3)])
    STA = pick([(a_, b_) for a_ in np.arange(-80, 81, 7.0) for b_ in np.arange(-80, 81, 7.0)])
    NOPM = pick([(a_, b_) for a_ in np.arange(-80, 81, 7.0) for b_ in np.arange(-80, 81, 7.0)])
    KNO = pick([(a_, b_) for a_ in np.arange(-80, 81, 7.0) for b_ in np.arange(-80, 81, 7.0)])
    sky = lambda s_: tuple(float(v) for v in untangent(s_[0], s_[1], pra, pdec))  # noqa: E731
    o_ = sky(OBJ); i_ = sky(IMP); s0 = sky(STA); n_ = sky(NOPM); k_ = sky(KNO)
    nb_ = sky((OBJ[0] + 3.2, OBJ[1]))  # a neighbor 3.2" from the object's place, on the other-date plate only
    gcat = np.vstack([gcat, [n_[0], n_[1], np.nan, np.nan, 19.0]])  # a Gaia star without proper motion
    ep1 = gaia_at_epoch(gcat, 1954.2); ep2 = gaia_at_epoch(gcat, 1989.3)
    log("  injected: object %+.0f\" %+.0f\" (on the ellipse's long axis), impostor %+.0f\" %+.0f\", static %+.0f\" %+.0f\", "
        "no-PM Gaia star %+.0f\" %+.0f\", known asteroid %+.0f\" %+.0f\"" % (OBJ + IMP + STA + NOPM + KNO))
    img1 = render(h1, np.r_[ep1[:-1, 0], o_[0], i_[0], s0[0], n_[0], k_[0]], np.r_[ep1[:-1, 1], o_[1], i_[1], s0[1], n_[1], k_[1]],
                  np.r_[ep1[:-1, 2], 18.6, 18.6, 18.9, 19.0, 18.5], flaw=(60, 150))
    # crowded-field fallback (dev8): with a faint Gaia neighbour 2-5" from every star the normal blend test leaves no
    # pairs; the fallback solves the plate and agrees with the normal solution; a normal plate keeps the normal rule
    det1, _, _ = detect(img1, 4.0)
    f_n = fit_astrometry(det1, h1, ep1, pra, pdec)
    crng = np.random.default_rng(7); nst = len(gcat)
    cang = crng.uniform(0, 2 * math.pi, nst); cr = crng.uniform(2.0, 5.0, nst) / 3600.0
    comp = np.column_stack([gcat[:, 0] + cr * np.cos(cang) / math.cos(math.radians(dec_c)), gcat[:, 1] + cr * np.sin(cang),
                            np.full(nst, np.nan), np.full(nst, np.nan), np.full(nst, 20.8)])
    ep_c = gaia_at_epoch(np.vstack([gcat, comp]), 1954.2)
    f_c = fit_astrometry(det1, h1, ep_c, pra, pdec)
    strict_c = _astrometry_pairs(det1, h1, ep_c, pra, pdec, 3.0, False)
    agree = None
    if f_n is not None and f_c is not None:
        # compared where the plate has stars: at every detection the normal solution used (a first version compared
        # at points up to 300 px from the center, outside this star field of about +-115 px, and failed at 0.30")
        ui = sorted(f_n["matched_det"]); qx_ = det1[ui, 0] - f_n["xc"]; qy_ = det1[ui, 1] - f_n["yc"]
        Mn = design(qx_, qy_, f_n["order"]); Mc = design(qx_, qy_, f_c["order"])
        agree = float(np.max(np.hypot(Mn @ f_n["cx"] - Mc @ f_c["cx"], Mn @ f_n["cy"] - Mc @ f_c["cy"])))
    check(f_n is not None and f_n["crowded"] is False and (strict_c is None or len(strict_c[0]) < 6) and f_c is not None
          and f_c["crowded"] is True and f_c["n"] >= 0.5 * f_n["n"] and agree is not None and agree < 0.1,
          "crowded-field plate solution: used only when the normal blend test leaves too few stars, and agrees with it "
          "(normal %s, crowded %s, largest difference %s\")" % (None if f_n is None else (f_n["n"], f_n["crowded"]),
                                                               None if f_c is None else (f_c["n"], f_c["crowded"]),
                                                               None if agree is None else round(agree, 3)))
    check(ref_star_reason(24) is not None and ref_star_reason(25) is None and f_n is not None and ref_star_reason(f_n["n"]) is None,
          "a plate solution from fewer than %d stars is not reportable (this plate: %s stars)" % (MIN_REF_STARS, None if f_n is None else f_n["n"]))
    h2 = make_header(ra_c, dec_c, date="02/04/89", ut="15:10:00", exp=60.0); h2["PLATEID"] = "T2"; h2["EMULSION"] = "IIIaF"
    h2["AMDX3"] = 3.5; h2["AMDY3"] = -2.1  # this plate's header solution is a few arcsec off
    # and it is a POSS-II plate (telescope not known for reporting): usable only as a comparison, dated by EPOCH
    h2["TELESCOP"] = "Oschin Schmidt - D"; h2["EPOCH"] = decyear(dt.datetime(1989, 4, 2, 15, 10))
    img2 = render(h2, np.r_[ep2[:-1, 0], s0[0], nb_[0]], np.r_[ep2[:-1, 1], s0[1], nb_[1]], np.r_[ep2[:-1, 2], 18.9, 17.6])
    h3 = make_header(ra_c, dec_c, date="15/03/54", ut="06:40:00", exp=12.0); h3["PLATEID"] = "T3"; h3["EMULSION"] = "103aO"
    o3 = sky((OBJ[0] + 0.8, OBJ[1]))  # a slow mover: 0.8" between the partner plates
    img3 = render(h3, np.r_[ep1[:-1, 0], o3[0], s0[0]], np.r_[ep1[:-1, 1], o3[1], s0[1]], np.r_[ep1[:-1, 2], 18.6, 18.9])
    out = subject_paths(tmp, "selftest")
    fits.PrimaryHDU(img1, h1).writeto(os.path.join(out, "cutouts", "poss1_red_XP000_T1__target.fits"))
    fits.PrimaryHDU(img2, h2).writeto(os.path.join(out, "cutouts", "poss1_red_XP000_T1__cmp_poss2ukstu_red.fits"))
    fits.PrimaryHDU(img3, h3).writeto(os.path.join(out, "cutouts", "poss1_red_XP000_T1__cmp_poss1_blue.fits"))
    # the archive serves some plates under two survey names: the same other-date plate again, to be counted once
    fits.PrimaryHDU(img2, h2).writeto(os.path.join(out, "cutouts", "poss1_red_XP000_T1__cmp_phase2_gsc1.fits"))
    inf = plate_info(h1)
    check(inf["start"] == dt.datetime(1954, 3, 15, 6, 0, 0) and inf["mid"] == dt.datetime(1954, 3, 15, 6, 22, 30)
          and inf["site"] == "675" and inf["mpc"] == "261", "synthetic plate time and site")
    xx, yy = dss_sky2pix(h1, o_[0], o_[1]); rr, dd = dss_pix2sky(h1, xx, yy)
    check(math.hypot((float(rr[0]) - o_[0]) * 3600 * math.cos(math.radians(pdec)), (float(dd[0]) - o_[1]) * 3600) < 0.01,
          "plate solution inverse")
    check(box_on_cutout(h1, pra, pdec, 100.0) and not box_on_cutout(h1, pra, pdec, 300.0)
          and not box_on_cutout(h1, pra + 1.0, pdec, 10.0), "a search box inside, partly off and off the cutout")
    pl = dict(survey="poss1_red", plate="XP000_T1", pred_ra=pra, pred_dec=pdec, V=18.9,
              ra3=math.hypot(90 * ux, 3 * vx), dec3=math.hypot(90 * uy, 3 * vy), smaa=90.0, smia=3.0, theta=TH,
              rate=3.0, mid=inf["mid"].isoformat())
    known = lambda site, jd, ra, dec, rad: [kobj("selftest", OBJ[0] + 0.4, OBJ[1], 18.6, 1.0, cls="KBO"),  # noqa: E731
                                            kobj("Test", KNO[0], KNO[1], 18.5, 0.5, num="12345")]
    cfg = dict(designation="selftest", names=["selftest"], box_factor=1.5, nsig=4.0)
    res, cands = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=True)
    log("  astrometry: %s refs, rms %s\"; in box %s, not rejected %s, within 3 sigma %s: %s" % (
        res.get("n_ref"), res.get("rms_arcsec"), res.get("n_in_box"), res.get("n_candidates"), res.get("n_within_3sigma"),
        res.get("result")))

    def at(s_, r=2.5):
        m_ = [c for c in cands if math.hypot(c["dra_arcsec"] - s_[0], c["ddec_arcsec"] - s_[1]) < r]
        return m_[0] if m_ else None
    for nm, s_ in (("object", OBJ), ("impostor", IMP), ("static", STA), ("no-PM star", NOPM), ("known asteroid", KNO)):
        c = at(s_)
        log("   %-14s %s" % (nm, "not detected" if c is None else "%+.2f\" %+.2f\"  %.1f sigma  snr %.1f  -> %s  %s" % (
            c["dra_arcsec"], c["ddec_arcsec"], c["dist_sigma"], c["snr"], c["rejected"] or "CANDIDATE",
            [t[2] for t in c["static_test"]])))
    c = at(OBJ)
    check(c is not None and not c["rejected"], "the object is kept (same-night partner and neighbor do not reject it)")
    check(res.get("result") == "unique candidate within 3 sigma" and c is not None and
          abs(res.get("best_dra", 99) - c["dra_arcsec"]) < 1e-6, "the object is the unique candidate within 3 sigma")
    if c is not None:
        err = math.hypot(c["dra_arcsec"] - OBJ[0], c["ddec_arcsec"] - OBJ[1])
        check(err <= 3.0 * math.hypot(c["sig_ra_arcsec"], c["sig_dec_arcsec"]),
              "object position %.2f\" from the truth (stated %.2f\", %.2f\")" % (err, c["sig_ra_arcsec"], c["sig_dec_arcsec"]))
    c = at(IMP)
    check(c is not None and c["dist_sigma"] > 3.0, "the impostor near the center is outside the ellipse (%.1f sigma)"
          % (c["dist_sigma"] if c else float("nan")))
    c = at(STA)
    check(c is not None and "static" in c["rejected"], "the faint static source is rejected by forced photometry")
    check(res.get("n_comparison_plates") == 1 and len(c["static_test"] if c else []) == 1
          and any("counted once" in s_ for s_ in res.get("not_used_as_comparison", [])),
          "a plate served under two survey names counts as one comparison (%s)" % res.get("comparison_dates"))
    c = at(NOPM)
    check(c is not None and "Gaia star" in c["rejected"], "the Gaia star without proper motion is rejected")
    c = at(KNO)
    check(c is not None and "known object" in c["rejected"], "the known asteroid is rejected")
    st_ = res.get("skybot_target")
    check(isinstance(st_, list) and len(st_) == 1 and st_[0]["name"] == "selftest" and res.get("known_objects_in_box")
          == ["12345 Test"], "SkyBoT's entry for the target is kept apart (%s)" % (st_,))
    prov = [c for c in cands if "Gaia star" not in c["rejected"] and "flaw" not in c["rejected"]
            and not (c.get("err_parts") and np.all(np.isfinite(c["err_parts"]["injected"][:2])))]
    check(not prov, "every source in the box gets plate-based error bars, however far (%d left with formal only)" % len(prov))
    fl = [c for c in cands if abs(c["x"] - 60) < 1.5 and abs(c["y"] - 150) < 1.5]
    check(bool(fl) and "flaw" in fl[0]["rejected"], "the plate flaw is found and rejected")
    pl2 = dict(pl, ra3=float("nan"), dec3=float("nan"), smaa=float("nan"), smia=float("nan"), theta=float("nan"))
    r2, _ = measure_one(cfg, out, pl2, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
    check(r2["status"].startswith("refused"), "no uncertainty from Horizons -> refused (%s)" % r2["status"])
    known_u = lambda site, jd, ra, dec, rad: known(site, jd, ra, dec, rad) + [kobj("2014 XY9", OBJ[0] + 20.0, OBJ[1], 18.7, 100.0)]  # noqa: E731
    ru, cu = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known_u, show=False)
    check(ru.get("result") == "unique candidate within 3 sigma" and "could be known object 2014 XY9" in ru.get("flag", "")
          and ru.get("reportable") is False, "a candidate that could be a known object with an uncertain place stays the "
          "candidate, flagged and not reportable")
    known_b = lambda site, jd, ra, dec, rad: known(site, jd, ra, dec, rad) + [kobj("Other", OBJ[0], OBJ[1], 18.6, 0.5, "23456")]  # noqa: E731
    rb_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known_b, show=False)
    check(rb_.get("result") == "no candidate within 3 sigma" and "rejected as a known object" in rb_.get("flag", "")
          and rb_.get("reportable") is False, "a known object rejected inside the prediction's 3-sigma region flags the plate, "
          "and a plate with no candidate is not reportable")
    known_c = lambda site, jd, ra, dec, rad: [kobj("Alias", OBJ[0] + 0.4, OBJ[1], 18.6, 1.0, "99999", cls="KBO"),  # noqa: E731
                                              kobj("Test", KNO[0], KNO[1], 18.5, 0.5, num="12345")]
    rc_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known_c, show=False)
    check(rc_.get("result") == "unique candidate within 3 sigma" and "under another name" in rc_.get("flag", "")
          and rc_.get("reportable") is False and [o_["name"] for o_ in rc_.get("known_possible_target", [])] == ["99999 Alias"],
          "the target listed by SkyBoT under a name the subject doesn't give is not rejected; the plate is flagged")
    check("no other-date plate to rule out" not in res.get("flag", "") and "runs off" not in res.get("flag", ""),
          "with a comparison plate and the box on the cutout, neither the missing-plate flag nor the off-cutout flag is set")
    # the 25-star rule applied by measure_one itself (release check, m1): the same plate solved from about 20 stars
    rf_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat[:20], known_fn=known, show=False)
    # (the full synthetic plate is not reportable for its own reasons, so the flag is what shows the rule)
    check("fewer than %d" % MIN_REF_STARS not in res.get("flag", "") and rf_.get("n_ref") is not None
          and rf_["n_ref"] < MIN_REF_STARS and rf_.get("reportable") is False and "fewer than %d" % MIN_REF_STARS in rf_.get("flag", ""),
          "a plate solved from too few stars is flagged and not reportable (full plate %s stars, flag %r; cut %s stars, "
          "flag %r, reportable %s)" % (res.get("n_ref"), res.get("flag"), rf_.get("n_ref"), rf_.get("flag"), rf_.get("reportable")))
    # ... and that the rule itself refuses the plate (short check of dev11, finding 2): with the plate's own time and date
    # taken as established, the full plate is reportable and the cut one is not
    # (from the robustness review of 27 Nov 2026, C1: a plate is reportable only when a plate of another date shows the
    # candidate absent. On the scene's other-date plate a neighbor stands 3.2" from the object's place, so that plate
    # cannot; the same plate without the neighbor can.)
    cmp_files_ = [os.path.join(out, "cutouts", "poss1_red_XP000_T1__cmp_%s.fits" % sv_) for sv_ in ("poss2ukstu_red", "phase2_gsc1")]
    rst_ = rng.bit_generator.state   # the later scenes keep the random numbers they had before this check was added
    img2b_ = render(h2, np.r_[ep2[:-1, 0], s0[0]], np.r_[ep2[:-1, 1], s0[1]], np.r_[ep2[:-1, 2], 18.9])
    rng.bit_generator.state = rst_

    def put_cmp_(im_):
        for f_ in cmp_files_:
            fits.PrimaryHDU(im_, h2).writeto(f_, overwrite=True)
    g_ = globals(); saved_pi_ = g_["plate_info"]
    g_["plate_info"] = lambda h_, *a_, **k_: dict(saved_pi_(h_, *a_, **k_), reportable=True)
    try:
        rnb_, cnb_ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        put_cmp_(img2b_ + np.random.default_rng(5).normal(0.0, 600.0, img2b_.shape))   # the same plate, too shallow to tell
        rsh_, csh_ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        # one plate shows the place empty, the other a source beside it; then only an infrared plate shows it empty
        # (each plate under its own plate id: two files of one plate count once)
        h2r_ = h2.copy(); h2r_["PLATEID"] = "T2R"; h2i_ = h2.copy(); h2i_["PLATEID"] = "T2I"; h2i_["EMULSION"] = "IVN"
        h2j_ = h2.copy(); h2j_["PLATEID"] = "T2J"; h2j_["EMULSION"] = "IIIaJ"
        fits.PrimaryHDU(img2b_, h2).writeto(cmp_files_[1], overwrite=True)
        fits.PrimaryHDU(img2, h2r_).writeto(cmp_files_[0], overwrite=True)
        rmix_, cmix_ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        put_cmp_(img2b_ + np.random.default_rng(5).normal(0.0, 600.0, img2b_.shape))
        ir_file_ = cmp_files_[0].replace("poss2ukstu_red", "poss2ukstu_ir")
        j_file_ = cmp_files_[0].replace("poss2ukstu_red", "poss2ukstu_blue")
        fits.PrimaryHDU(img2b_, h2i_).writeto(ir_file_, overwrite=True)
        fits.PrimaryHDU(img2b_, h2j_).writeto(j_file_, overwrite=True)
        try:
            rir_, cir_ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        finally:
            os.remove(ir_file_); os.remove(j_file_)
        # (dev20 review, M1) a source 4.5" from the object on the other-date plate only gets a note, not a hold;
        far_ = sky((OBJ[0] + 4.5, OBJ[1]))
        rst2_ = rng.bit_generator.state
        img2f_ = render(h2, np.r_[ep2[:-1, 0], s0[0], far_[0]], np.r_[ep2[:-1, 1], s0[1], far_[1]], np.r_[ep2[:-1, 2], 18.9, 18.6])
        rng.bit_generator.state = rst2_
        put_cmp_(img2f_)
        rfar_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        put_cmp_(img2b_)
        saved_ie_ = g_["injection_errors"]
        g_["injection_errors"] = lambda *a__, **k__: (float("nan"), float("nan"), 0)
        try:
            rinj_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        finally:
            g_["injection_errors"] = saved_ie_
        rsel_, csel_ = measure_one(dict(cfg, comparison_surveys=["poss1_blue"]), out, pl, gaia_fn=lambda ra, dec, r: gcat,
                                   known_fn=known, show=False)
        tgt_ = os.path.join(out, "cutouts", "poss1_red_XP000_T1__target.fits")      # a padded strip on the target cutout
        img1p_ = img1.copy(); img1p_[:, :18] = 0.0
        fits.PrimaryHDU(img1p_, h1).writeto(tgt_, overwrite=True)
        try:
            rpad_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        finally:
            fits.PrimaryHDU(img1, h1).writeto(tgt_, overwrite=True)
        rbox_, _ = measure_one(dict(cfg, box_factor=0.9), out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        rr_, cr_ = measure_one(cfg, out, dict(pl, dra_rate=3.0, ddec_rate=-1.0), gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
        rr20_, _ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat[:20], known_fn=known, show=False)
        # the same plate with a blank patch (one value) where the object was: no plate there, so no test
        xd_, yd_ = dss_sky2pix(h2, np.array([rr_["best_ra"]]), np.array([rr_["best_dec"]]))
        img2d_ = img2b_.copy()
        img2d_[int(round(yd_[0])) - 16:int(round(yd_[0])) + 15, int(round(xd_[0])) - 16:int(round(xd_[0])) + 15] = 5000.0
        put_cmp_(img2d_)
        rdead_, cdead_ = measure_one(cfg, out, pl, gaia_fn=lambda ra, dec, r: gcat, known_fn=known, show=False)
    finally:
        g_["plate_info"] = saved_pi_
        put_cmp_(img2)
    verd_ = lambda cs_: sorted({t_[2] for c_ in cs_ if abs(c_["dra_arcsec"] - OBJ[0]) < 1.5 and abs(c_["ddec_arcsec"] - OBJ[1]) < 1.5  # noqa: E731
                                for t_ in c_["static_test"]})
    check(verd_(cnb_) == ["neighbor"] and rnb_.get("result") == "unique candidate within 3 sigma" and rnb_.get("reportable") is False
          and (rnb_.get("flag") or "").startswith("no plate of another date in this plate's band (red) could show the candidate absent; a plate of another date shows a source beside")
          and verd_(cr_) == ["absent"] and rr_.get("reportable") is True and not rr_.get("flag")
          and (rr_.get("rate_ra_arcsec_h"), rr_.get("rate_dec_arcsec_h")) == (3.0, -1.0),
          "a candidate that no other-date plate shows absent stays the candidate, flagged and not reportable; shown absent, "
          "it is reportable (with the neighbor: %s, %r; without: %s, %r)" % (verd_(cnb_), rnb_.get("flag"), verd_(cr_), rr_.get("flag")))
    check(verd_(csh_) and set(verd_(csh_)) <= {"too shallow", "unclear"} and rsh_.get("result") == "unique candidate within 3 sigma"
          and rsh_.get("reportable") is False and rsh_.get("flag") == "no plate of another date in this plate's band (red) could show the candidate absent",
          "an other-date plate too shallow to tell does not make the candidate reportable (%s, %r)" % (verd_(csh_), rsh_.get("flag")))
    check(verd_(cdead_) == ["off"] and rdead_.get("result") == "unique candidate within 3 sigma" and rdead_.get("reportable") is False
          and rdead_.get("flag") == "no plate of another date in this plate's band (red) could show the candidate absent",
          "an other-date cutout that is blank at the candidate's place is no test (%s, %r)" % (verd_(cdead_), rdead_.get("flag")))
    # (rc4 review, major) a source beside the place on one red or blue plate holds the plate back though another shows
    # the place empty; an infrared plate alone showing it empty does not make it reportable
    byname_ = lambda cs_: sorted({(t_[0], t_[2]) for c_ in cs_ if abs(c_["dra_arcsec"] - OBJ[0]) < 1.5 and abs(c_["ddec_arcsec"] - OBJ[1]) < 1.5  # noqa: E731
                                  for t_ in c_["static_test"]})
    check(byname_(cmix_) == [("phase2_gsc1", "absent"), ("poss2ukstu_red", "neighbor")] and rmix_.get("reportable") is False
          and (rmix_.get("flag") or "").startswith("a plate of another date shows a source beside the candidate's place (poss2ukstu_red")
          and ("poss2ukstu_ir", "absent") in byname_(cir_) and ("poss2ukstu_blue", "absent") in byname_(cir_)
          and not any(v_ == "absent" for n_, v_ in byname_(cir_) if n_ not in ("poss2ukstu_ir", "poss2ukstu_blue"))
          and rir_.get("reportable") is False and rir_.get("flag") == "no plate of another date in this plate's band (red) could show the candidate absent",
          "a source beside the place on a red plate, or only an infrared and a blue plate showing it empty for a red plate: not reportable (%s, %r; %s, %r)"
          % (byname_(cmix_), rmix_.get("flag"), byname_(cir_), rir_.get("flag")))
    check(rinj_.get("result") == "unique candidate within 3 sigma" and rinj_.get("reportable") is False
          and "the artificial-star errors could not be measured" in (rinj_.get("flag") or "")
          and rr_.get("reportable") is True and "artificial-star" not in (rr_.get("flag") or ""),
          "a plate whose artificial-star errors could not be measured is not reportable on the formal error alone (%r)" % rinj_.get("flag"))
    check(verd_(csel_) == [] and rsel_.get("reportable") is False and verd_(cr_) == ["absent"],
          "comparison_surveys also limits the comparison cutouts already in the folder (%s)" % verd_(csel_))
    nf_ = rfar_.get("near_sources") or []
    check(rfar_.get("result") == "unique candidate within 3 sigma" and rfar_.get("reportable") is True and not rfar_.get("flag")
          and len(nf_) == 1 and abs(nf_[0][2] - 4.5) < 1.0 and "does not show near the candidate (4." in (rfar_.get("best_note") or "")
          and rr_.get("near_sources") == [],
          "a source 4.5\" away on a plate of another date only, as bright as the candidate, is noted for a check by hand and does "
          "not hold the plate back (%s, %r)" % (nf_, rfar_.get("flag")))
    # the same rule on hand-made plates (1.7"/px, a linear solution): which sources it notes
    fl_ = dict(ra0=pra, dec0=pdec, xc=120.5, yc=120.5, order=1, cx=np.array([0.0, 1.7, 0.0]), cy=np.array([0.0, 0.0, 1.7]))
    yy_, xx_ = np.mgrid[0:240, 0:240]
    gs_ = lambda x_, y_, a_: a_ * np.exp(-((xx_ - (x_ - 1.0)) ** 2 + (yy_ - (y_ - 1.0)) ** 2) / (2 * 1.2 ** 2))  # noqa: E731
    bt_ = dict(ra=pra, dec=pdec, static_test=[["poss2ukstu_red", "1989-04-02", "absent", 0.4, 10.0]])
    def near_(d_arc, a_cmp=10.0, on_target=None, cand=0.0):
        xs__ = 120.5 + d_arc / 1.7
        cp__ = dict(name="poss2ukstu_red", date="1989-04-02", det=np.array([[xs__, 120.5] + [0.0] * 8]), fit=fl_,
                    r=gs_(xs__, 120.5, a_cmp), spx=1.2, noise=1.0)
        dt__ = [[120.5, 120.5] + [0.0] * 8] + ([[xs__ + 0.3, 120.5] + [0.0] * 8] if on_target == "detected" else [])
        rt__ = (gs_(xs__, 120.5, 3.0) if on_target == "faint" else np.zeros((240, 240))) + gs_(120.5, 120.5, cand)
        return sources_near(dict(bt_, x=120.5, y=120.5, amp=cand), [cp__], np.array(dt__), fl_, h1, rt__, 1.2, 1.0)
    nr_ = [near_(5.0), near_(5.0, on_target="detected"), near_(5.0, on_target="faint"), near_(5.0, a_cmp=3.0), near_(1.0), near_(7.0),
           near_(3.0, on_target="faint"), near_(4.3, cand=60.0), near_(4.3, on_target="faint", cand=60.0)]
    check([len(v_) for v_ in nr_] == [1, 0, 0, 0, 0, 0, 1, 1, 0] and nr_[0][0][:3] == ["poss2ukstu_red", "1989-04-02", 5.0],
          "noted: a source 1.5-6\" away, at least half as bright as the candidate would be, that this plate does not show "
          "(not: one this plate shows, one too faint, one too near or too far; within 4\" the candidate's own light is no "
          "counterpart; from 4\" its image is taken out first, so a bright candidate neither hides nor stands in for one) %s"
          % [len(v_) for v_ in nr_])
    # padding (one value) is no sky: not in the noise estimate, and a target cutout with a blank area is not reportable
    dn_ = []
    for d_, tel_ in (("02/04/77", "UK Schmidt"), ("02/04/70", "UK Schmidt"), ("02/04/80", "Palomar 48-inch Oschin Schmidt")):
        hd_ = make_header(ra_c, dec_c, date=d_, ut="15:10:00", exp=60.0); hd_["EMULSION"] = "IIIaJ"; hd_["TELESCOP"] = tel_
        dn_.append("implausible" in (comparison_info(hd_)["flag"] or ""))
    check(dn_ == [False, True, True], "a 1977 UK Schmidt plate's date is plausible; a 1970 one and a 1980 POSS-II one are not (%s)" % dn_)
    gn_ = np.random.default_rng(8).normal(0.0, 10.0, (240, 240)); pd_ = gn_.copy(); pd_[:, :120] = 0.0
    nf0_ = forced_noise(gn_, np.zeros((0, 10)), 1.2, np.random.default_rng(1))
    nfp_ = forced_noise(pd_, np.zeros((0, 10)), 1.2, np.random.default_rng(1))
    dead_ = gn_.copy(); dead_[50:70, 80:100] = 7.0
    check(abs(nfp_ / nf0_ - 1.0) < 0.25 and not blank_area(gn_) and blank_area(pd_) and blank_area(dead_) and not blank_area(gn_[:, :200] + 1e-3)
          and blank_area(np.where(np.arange(240)[None, :] == 33, np.nan, gn_))
          and rpad_.get("reportable") is False and "the cutout has a blank area (padding or a dead patch)" in (rpad_.get("flag") or "")
          and "blank area" not in (rr_.get("flag") or ""),
          "a blank area is left out of the noise (noise %.2f of the unpadded %.2f) and makes a target cutout not reportable (%r)"
          % (nfp_, nf0_, rpad_.get("flag")))
    st_ = lambda *v_: [["poss2ukstu_red", "1989-04-02", x_, 1.0, 9.0] for x_ in v_]  # noqa: E731
    ir_ = lambda v_: ["poss2ukstu_ir", "1995-04-02", v_, 1.0, 9.0]  # noqa: E731
    bl_ = lambda v_: ["phase2_gsc1", "1983-04-02", v_, 1.0, 9.0]  # noqa: E731
    bd_ = dict(poss2ukstu_red="red", poss2ukstu_ir="ir", phase2_gsc1="blue")
    sa_ = lambda st__, band__="red": shown_absent(st__, band__, bd_)  # noqa: E731
    pb_ = [plate_band(fits.Header([("EMULSION", e_)] + ([("REGION", r_)] if r_ else [])))
           for e_, r_ in (("103aE", ""), ("IIIa-F", ""), ("IIIaJ", ""), ("103aO", ""), ("IVN", ""), ("IIaD", ""), ("", "XO123"), ("", "XE001"),
                          ("", "S724"), ("Kodak 999", "XE001"), ("TP4415", ""), ("Tech-Pan 4415", ""))]
    flat_ = np.full((40, 40), 5000.0); live_ = flat_.copy(); live_[20, 20] += 1.0; nan_ = flat_.copy(); nan_[18, 22] = np.nan
    check(not sa_([ir_("absent")]) and not sa_(st_("neighbor") + [ir_("absent")]) and sa_(st_("absent") + [ir_("neighbor")])
          and not sa_([bl_("absent")]) and sa_([bl_("absent")], "blue") and not sa_(st_("absent"), "blue") and not sa_(st_("absent"), None)
          and not shown_absent(st_("absent"), "red", {}) and not shown_absent([["odd", "1990-01-01", "absent", 0.4, 9.0]], None, dict(odd=None))
          and pb_ == ["red", "red", "blue", "blue", "ir", "V", "blue", "red", None, None, "red", "red"]
          and [t_[0] for t_ in source_beside(st_("absent", "neighbor") + [ir_("neighbor")])] == ["poss2ukstu_red", "poss2ukstu_ir"]
          and [t_[0] for t_ in source_beside(st_("absent") + [ir_("neighbor")])] == ["poss2ukstu_ir"]
          and blank_at(flat_, 20.0, 20.0) and blank_at(nan_, 20.0, 20.0) and blank_at(flat_, 80.0, 80.0) and not blank_at(live_, 18.0, 22.0)
          and box_too_small((3.45, 3.45), dict(ra3=0.3, dec3=0.3), 1.5, 1.5) is not None and box_too_small((3.45, 3.45), dict(ra3=0.3, dec3=0.3), 0.3, 0.3) is None
          and box_too_small((3.45, 3.45), dict(ra3=0.3, dec3=0.3), float("nan"), 0.3) is not None,
          "only a plate in the candidate plate's own band can show it absent, and a source beside it on any plate holds it back; a blank "
          "patch of a cutout is no empty sky; the box rule counts the candidate's own error (bands read: %s)" % pb_)
    check(not any(sa_(st_(v_)) for v_ in ("off", "too shallow", "unclear", "neighbor", "present")) and not sa_([])
          and not sa_(st_("off", "too shallow", "neighbor")) and sa_(st_("off", "absent", "neighbor")),
          "only the verdict 'absent' counts as a plate of another date showing the candidate absent")
    check(rbox_.get("result") == "unique candidate within 3 sigma" and rbox_.get("reportable") is False
          and (rbox_.get("flag") or "").startswith("the search box (") and "smaller than 3 sigma of the candidate" in rbox_["flag"],
          "a search box smaller than 3 sigma of the candidate is flagged and not reportable (%r)" % rbox_.get("flag"))
    sub_ = []
    for bad_ in (dict(designation="x", min_box_arsec=138), dict(designation="x", box_factor=0.9), dict(designation="x", box_factor=-1.5),
                 dict(designation="x", min_box_arcsec="138"), dict(names=["x"]), dict(designation="x", surveys=["poss1_rde"]),
                 dict(designation="x", comparison_surveys="poss2ukstu_red"), dict(designation="x", surveys=[])):
        try:
            check_subject(bad_); sub_.append("accepted")
        except SubjectError as e:
            sub_.append(str(e)[:30])
    try:
        ok_sub_ = check_subject(dict(designation="x", names=["x"], box_factor=1.5, min_box_arcsec=138, note="n",
                                     surveys=["poss1_red", "poss1_blue"], comparison_surveys=list(SURVEYS))) is not None
    except SubjectError:
        ok_sub_ = False
    check("accepted" not in sub_ and sub_[0].startswith("unknown setting") and ok_sub_ and len(sub_) == 8
          and all(x_.startswith(("surveys must", "comparison_surveys must")) for x_ in sub_[5:]),
          "a subject file with a misspelled setting or a box factor under 1 is refused (%s)" % sub_)
    check(rr_.get("reportable") is True and rr20_.get("reportable") is False and rr20_.get("flag") == ref_star_reason(rr20_.get("n_ref")),
          "the 25-star rule alone refuses a plate that would be reportable (full plate: reportable %s; cut plate: reportable %s, "
          "flag %r)" % (rr_.get("reportable"), rr20_.get("reportable"), rr20_.get("flag")))
    # ---- blends: a candidate 1.05 FWHM from a brighter fixed source
    # (a) the joint fit itself, on plain images with the real scans' 3.8 px FWHM: unbiased, where a one-source fit is
    #     pulled ~2 px toward the neighbor
    sg = 3.8 / 2.3548; sep = 1.05 * 3.8
    yy_, xx_ = np.mgrid[0:60, 0:60]
    d1, dj = [], []
    for _ in range(12):
        x0_, y0_ = 26.0 + rng.uniform(-0.5, 0.5), 30.0 + rng.uniform(-0.5, 0.5)
        w = ndimage.gaussian_filter(rng.normal(0, 1, (60, 60)), 0.74); w /= w.std()
        im = 40 * w + 415 * np.exp(-((xx_ - x0_) ** 2 + (yy_ - y0_) ** 2) / (2 * sg * sg)) \
            + 600 * np.exp(-((xx_ - x0_ - sep) ** 2 + (yy_ - y0_) ** 2) / (2 * sg * sg))
        p1_ = psf_fit(im, x0_, y0_, sg); pj_ = psf_fit_joint(im, x0_, y0_, [(x0_ + sep, y0_, 600.0)], sg)
        if p1_ is not None:
            d1.append(p1_[0] - x0_)
        if pj_ is not None:
            dj.append(pj_[0] - x0_)
    check(len(dj) >= 10 and abs(np.mean(dj)) < 0.25 and (not d1 or np.mean(d1) > 1.0),
          "joint fit of a source 1.05 FWHM from a brighter one: bias %+.2f px (one-source fit %s)" % (
              np.mean(dj) if dj else float("nan"), ("%+.2f px" % np.mean(d1)) if d1 else "fails"))
    # (b) the measuring step uses it: a candidate 6.5" from a brighter fixed neighbor is fitted jointly, its error
    #     includes the deblending, it stays within 3 sigma of the truth, and the neighbor is rejected as static
    OB2 = pick([(a_, b_) for a_ in np.arange(-70, 71, 7.0) for b_ in np.arange(-70, 71, 7.0)
                if clear(a_ + 6.5, b_, 12.0) and clear(a_, b_, 15.0)])
    o2 = sky(OB2); n2 = sky((OB2[0] + 6.5, OB2[1]))
    out4 = subject_paths(tmp, "selftest_blend")
    im4 = render(h1, np.r_[ep1[:-1, 0], o2[0], n2[0]], np.r_[ep1[:-1, 1], o2[1], n2[1]], np.r_[ep1[:-1, 2], 18.9, 18.5])
    im5 = render(h2, np.r_[ep2[:-1, 0], n2[0]], np.r_[ep2[:-1, 1], n2[1]], np.r_[ep2[:-1, 2], 18.5])
    fits.PrimaryHDU(im4, h1).writeto(os.path.join(out4, "cutouts", "poss1_red_XP000_T1__target.fits"))
    fits.PrimaryHDU(im5, h2).writeto(os.path.join(out4, "cutouts", "poss1_red_XP000_T1__cmp_poss2ukstu_red.fits"))
    plb = dict(pl, pred_ra=o2[0], pred_dec=o2[1], smaa=6.0, smia=6.0, theta=0.0, ra3=6.0, dec3=6.0)
    rb, cb = measure_one(dict(cfg, check_known=False), out4, plb, gaia_fn=lambda ra, dec, r: gcat[:-1], show=False)
    cj = [c for c in cb if math.hypot(c["dra_arcsec"], c["ddec_arcsec"]) < 3.0]
    nj = [c for c in cb if math.hypot(c["dra_arcsec"] - 6.5, c["ddec_arcsec"]) < 2.5]
    cj = cj[0] if cj else None; nj = nj[0] if nj else None
    ej = math.hypot(cj["dra_arcsec"], cj["ddec_arcsec"]) if cj else 99.0
    check(cj is not None and "blend" in cj and "deblend" in cj.get("err_parts", {}) and not cj["rejected"]
          and ej <= 3.0 * math.hypot(cj["sig_ra_arcsec"], cj["sig_dec_arcsec"]),
          "a candidate 6.5\" from a brighter neighbor is fitted jointly: %.2f\" from the truth (stated %.2f\", %.2f\"; %s)"
          % (ej, cj["sig_ra_arcsec"] if cj else float("nan"), cj["sig_dec_arcsec"] if cj else float("nan"),
             cj.get("blend") if cj else "not found"))
    check(nj is not None and "static" in nj["rejected"], "the blended neighbor is rejected as static")
    # ---- archive errors while planning must stop the run, not read as "no plates"
    out3 = subject_paths(tmp, "selftest_plan")
    g = globals(); saved = (g["horizons_track"], g["fetch_dss"])
    try:
        g["horizons_track"] = lambda *a_, **k_: [dict(t=dt.datetime(1954, 1, 1) + dt.timedelta(days=5 * j), ra=150.0 + 1.5 * j,
                                                   dec=10.0, elong=150.0) for j in range(6)]

        def boom(*a_, **k_):
            raise IOError("GET failed after 3 tries: (HTTP Error 500: Internal Server Error)")
        g["fetch_dss"] = boom
        stopped = False
        try:
            step_plan(dict(designation="selftest", horizons_command="x;", years=[1954, 1954], surveys=["poss1_red"]), out3)
        except PlanIncomplete:
            stopped = True
        st = open(os.path.join(out3, "plan_status.txt")).read() if os.path.exists(os.path.join(out3, "plan_status.txt")) else ""
        check(stopped and not os.path.exists(os.path.join(out3, "plan.json")) and st.startswith("INCOMPLETE"),
              "archive errors stop the plan (no plan.json, status INCOMPLETE) instead of reporting no plates")
    finally:
        g["horizons_track"], g["fetch_dss"] = saved
    # ---- an error at the check that the object is on a plate also stops the plan, and so does a Horizons failure
    out6 = subject_paths(tmp, "selftest_plan2")
    saved = (g["horizons_track"], g["fetch_dss"], g["horizons_at"])
    try:
        def h_fail(*a_, **k_):
            raise RuntimeError("GET failed after 3 tries: (HTTP Error 503)")
        g["horizons_track"] = h_fail
        try:
            step_plan(dict(designation="selftest", horizons_command="x;", years=[1954, 1954], surveys=["poss1_red"]), out6)
            h_stopped = False
        except PlanIncomplete:
            h_stopped = True
        check(h_stopped and open(os.path.join(out6, "plan_status.txt")).read().startswith("INCOMPLETE"),
              "a JPL Horizons failure stops the plan as incomplete")
        with open(os.path.join(out6, "plan_status.txt"), "w") as f:      # a finished plan, then a new one stopped part way
            f.write("COMPLETE 2026-11-28T00:00:00Z  12 archive queries, none failed\n")

        def h_stop(*a_, **k_):
            raise KeyboardInterrupt
        g["horizons_track"] = h_stop
        try:
            step_plan(dict(designation="selftest", horizons_command="x;", years=[1954, 1954], surveys=["poss1_red"]), out6)
            i_stopped = False
        except KeyboardInterrupt:
            i_stopped = True
        check(i_stopped and open(os.path.join(out6, "plan_status.txt")).read().startswith("INCOMPLETE"),
              "a new plan stopped part way leaves the plan marked incomplete, not the earlier plan's COMPLETE")
        g["horizons_track"] = lambda *a_, **k_: [dict(t=dt.datetime(1954, 3, 10) + dt.timedelta(days=5 * j), ra=169.85,
                                                   dec=-10.95, elong=150.0) for j in range(2)]
        g["horizons_at"] = lambda *a_, **k_: dict(ra=pra, dec=pdec, dra=1.0, ddec=0.5, V=19.0, ra3=2.0, dec3=2.0, smaa=2.0,
                                                  smia=1.0, theta=0.0)
        n_calls = []

        def dss_then_error(*a_, **k_):
            n_calls.append(1)
            if len(n_calls) > 1:
                raise RuntimeError("DSS poss1_red: the archive answered with an error page, not an image, 3 times")
            return fits.PrimaryHDU(img1, h1)
        g["fetch_dss"] = dss_then_error
        stopped = False
        try:
            step_plan(dict(designation="selftest", horizons_command="x;", years=[1954, 1954], surveys=["poss1_red"]), out6)
        except PlanIncomplete:
            stopped = True
        st = open(os.path.join(out6, "plan_status.txt")).read() if os.path.exists(os.path.join(out6, "plan_status.txt")) else ""
        check(stopped and len(n_calls) == 2 and not os.path.exists(os.path.join(out6, "plan.json")) and st.startswith("INCOMPLETE"),
              "an archive error while checking that the object is on a plate stops the plan")
        g["fetch_dss"] = lambda *a_, **k_: fits.PrimaryHDU(img1, h1)
        with open(os.path.join(out6, "fetch_status.txt"), "w") as f:
            f.write("COMPLETE earlier\n")
        step_plan(dict(designation="selftest", horizons_command="x;", years=[1954, 1954], surveys=["poss1_red"]), out6)
        check(os.path.exists(os.path.join(out6, "plan.json")) and
              open(os.path.join(out6, "fetch_status.txt")).read().startswith("INCOMPLETE"),
              "a new plan needs a new fetch before measuring")
    finally:
        g["horizons_track"], g["fetch_dss"], g["horizons_at"] = saved
    # ---- fetching: the cutout holds the whole search box, a kept cutout that doesn't is fetched again, other-date
    # plates come from every survey, and an incomplete plan stops fetching
    out5 = subject_paths(tmp, "selftest_fetch")
    with open(os.path.join(out5, "plan.json"), "w") as f:
        json.dump([dict(survey="poss1_red", plate="XP000_T1", pred_ra=pra, pred_dec=pdec, ra3=2.0, dec3=2.0)], f)
    calls = []

    def fake_dss(sv, ra, dec, size, path=None):
        calls.append((sv, size))
        return fits.PrimaryHDU(img1, h1) if sv == "poss1_red" else None
    cf = dict(cutout_arcmin=10.0, box_factor=1.5, min_box_arcsec=400.0, surveys=["poss1_red", "poss1_blue"])
    saved = g["fetch_dss"]
    try:
        g["fetch_dss"] = fake_dss
        step_fetch(cf, out5); run1 = list(calls); del calls[:]
        step_fetch(cf, out5); run2 = list(calls); del calls[:]
        step_fetch(dict(cf, min_box_arcsec=20.0), out5); run3 = list(calls); del calls[:]
        step_fetch(dict(cf, min_box_arcsec=2000.0), out5); run4 = list(calls); del calls[:]
        def dss_err(sv, ra, dec, size, path=None):
            if sv == "quickv":
                raise RuntimeError("DSS quickv: the archive answered with an error page, not an image, 3 times")
            return fake_dss(sv, ra, dec, size, path)
        g["fetch_dss"] = dss_err
        os.remove(os.path.join(out5, "cutouts", "poss1_red_XP000_T1__target.fits"))
        try:
            step_fetch(cf, out5); f_stopped = False
        except FetchIncomplete:
            f_stopped = True
        fst = open(os.path.join(out5, "fetch_status.txt")).read()
        try:
            step_measure(cf, out5); m_stopped = False
        except FetchIncomplete:
            m_stopped = True
        g["fetch_dss"] = fake_dss
        step_fetch(cf, out5); del calls[:]
        fst2 = open(os.path.join(out5, "fetch_status.txt")).read()

        def dss_stop(sv, ra, dec, size, path=None):
            raise KeyboardInterrupt
        g["fetch_dss"] = dss_stop
        os.remove(os.path.join(out5, "cutouts", "poss1_red_XP000_T1__target.fits"))
        try:
            step_fetch(cf, out5)
        except KeyboardInterrupt:
            pass
        try:
            step_measure(cf, out5); i_stopped = False
        except FetchIncomplete:
            i_stopped = True
        g["fetch_dss"] = fake_dss
        step_fetch(cf, out5); del calls[:]
        with open(os.path.join(out5, "plan_status.txt"), "w") as f:
            f.write("INCOMPLETE test\n")
        try:
            step_fetch(cf, out5); stopped = False
        except PlanIncomplete:
            stopped = True
    finally:
        g["fetch_dss"] = saved
    check(f_stopped and fst.startswith("INCOMPLETE") and "quickv" in fst and m_stopped and fst2.startswith("COMPLETE"),
          "a failed download stops the fetch and the measuring until a later --fetch gets everything")
    check(i_stopped, "an interrupted fetch is not measured")
    check(run1 and run1[0][0] == "poss1_red" and run1[0][1] >= 2 * 400.0 / 60.0 + 4.0 - 1e-9,
          "the target cutout holds the whole search box (%.1f')" % (run1[0][1] if run1 else float("nan")))
    check(sorted(sv for sv, _ in run1[1:]) == sorted(SURVEYS), "other-date plates are asked from every survey (%s)"
          % [sv for sv, _ in run1[1:]])
    check(run2 and run2[0][0] == "poss1_red" and len(run2) == len(SURVEYS) + 1 and len(run3) == len(SURVEYS),
          "a kept cutout is fetched again only when it doesn't hold the search box")
    check(not run4 and stopped, "a box larger than the DSS limit is not fetched; an incomplete plan stops fetching")
    # ---------------- 4. stated error bars against the real scatter, with correlated noise
    pulls = []; errs = []
    picks = [(a_, b_) for a_ in np.arange(-84, 85, 21.0) for b_ in np.arange(-84, 85, 21.0)]
    picks = [p_ for p_ in picks if min(np.min(np.hypot(e1x - p_[0], e1y - p_[1])), 99) > 12.0][:24]
    out2 = subject_paths(tmp, "selftest_err")
    plw = dict(pl, smaa=400.0, smia=400.0, theta=0.0, ra3=400.0, dec3=400.0)
    for draw in range(3):
        mags = rng.uniform(18.4, 19.0, len(picks))
        pr = [sky(p_) for p_ in picks]
        im = render(h1, np.r_[ep1[:-1, 0], [q[0] for q in pr]], np.r_[ep1[:-1, 1], [q[1] for q in pr]], np.r_[ep1[:-1, 2], mags])
        for fn in os.listdir(os.path.join(out2, "cutouts")):
            os.remove(os.path.join(out2, "cutouts", fn))
        fits.PrimaryHDU(im, h1).writeto(os.path.join(out2, "cutouts", "poss1_red_XP000_T1__target.fits"))
        rw, cw = measure_one(dict(cfg, check_known=False), out2, plw, gaia_fn=lambda ra, dec, r: gcat[:-1], show=False)
        for p_ in picks:
            m_ = [c for c in cw if math.hypot(c["dra_arcsec"] - p_[0], c["ddec_arcsec"] - p_[1]) < 3.0 and not c["rejected"]]
            if not m_:
                continue
            c = m_[0]
            pulls += [(c["dra_arcsec"] - p_[0]) / c["sig_ra_arcsec"], (c["ddec_arcsec"] - p_[1]) / c["sig_dec_arcsec"]]
            errs.append(math.hypot(c["dra_arcsec"] - p_[0], c["ddec_arcsec"] - p_[1]))
    pulls = np.array(pulls)
    check("no other-date plate" in rw.get("flag", "") and "runs off" in rw.get("flag", ""),
          "no other-date plate and a box off the cutout are both flagged (%s)" % rw.get("flag"))
    if len(errs) < 0.8 * 3 * len(picks):
        check(False, "faint objects found: %d of %d" % (len(errs), 3 * len(picks)))
    else:
        ps = float(np.std(pulls)); pm = float(np.mean(pulls))
        check(0.7 < ps < 1.4 and abs(pm) < 0.3, "error bars (correlated noise): %d of %d faint objects found; median error "
              "%.2f\"; pulls mean %+.2f, sd %.2f (want 0, 0.7-1.4)" % (len(errs), 3 * len(picks), float(np.median(errs)), pm, ps))
    # ---------------- 5. magnitudes on POSS-I plates, and the report file for the MPC
    x_ = np.array([1.0, 4.5, -0.3])
    rc_ = magnitudes.catalog_mag(np.full(3, 18.0), x_, "Rc"); bj_ = magnitudes.catalog_mag(np.full(3, 18.0), x_, "Bj")
    check(abs(rc_[0] - 17.761135) < 1e-6 and abs(bj_[0] - 18.972201) < 1e-6 and np.isnan(rc_[1]) and np.isnan(bj_[1])
          and np.isnan(rc_[2]) and np.isfinite(bj_[2]),
          "Gaia G and BP-RP to Rc and Bj (Gaia DR3 documentation, Table 5.9); nothing outside each relation's color range")
    pb = [magnitudes.plate_band(hdr(REGION=r_, TELESCOP=t_)) for r_, t_ in (
        ("XE733", "Palomar Schmidt"), ("XO733", "Palomar Schmidt"), ("S789", "UK Schmidt - Doubl"), ("XP564", "Oschin Schmidt - D"))]
    check(pb == ["Rc", "Bj", None, None], "band from the plate: Rc on red POSS-I plates, Bj on blue ones, none on others (%s)" % pb)
    check(res.get("band") is None and not any("band_mag" in c for c in cands), "no magnitudes on plates that are not POSS-I")

    def phot_scene(region, band, label, extra=False):
        """a POSS-I plate with Gaia stars of known color, seen through a photographic response (slope 0.85), an
        object of known magnitude in clear sky, and a second one 6.8" from a fixed source as bright (one fitted
        jointly with it)"""
        hP = make_header(ra_c, dec_c); hP["REGION"] = region; hP["PLATEID"] = "PH"; hP["PLTLABEL"] = label
        n_ = 160
        sra = ra_c + rng.uniform(-0.06, 0.06, n_) / math.cos(math.radians(dec_c)); sdec = dec_c + rng.uniform(-0.06, 0.06, n_)
        sg = rng.uniform(15.5, 19.8, n_); sx = rng.uniform(0.3, 1.6, n_)
        sx[:8] = 4.5  # outside both relations' color range: never calibration stars
        cat6 = np.column_stack([sra, sdec, rng.normal(0, 15, n_), rng.normal(0, 15, n_), sg, sx])
        epP = gaia_at_epoch(cat6, 1954.2)
        mcat = magnitudes.catalog_mag(sg, np.where(sx > 4.0, 1.0, sx), band)
        sxi, seta = tangent(epP[:, 0], epP[:, 1], pra, pdec)
        spots = []

        def free(r_):
            for a_ in np.arange(-70, 71, 7.0):
                for b_ in np.arange(-70, 71, 7.0):
                    if np.min(np.hypot(sxi - a_, seta - b_)) > r_ and all(math.hypot(a_ - u[0], b_ - u[1]) > 30 for u in spots):
                        spots.append((a_, b_)); return a_, b_
            raise RuntimeError("self-test: no clear spot")
        P1 = free(15.0); P2 = free(15.0); B2 = (P2[0] + 6.8, P2[1])
        m1, m2 = 18.6, 18.9
        mr = lambda m: 16.0 + 0.85 * (np.asarray(m) - 16.0)  # noqa: E731
        o1, o2, b2 = sky(P1), sky(P2), sky(B2)
        imgP = render(hP, np.r_[epP[:, 0], o1[0], o2[0], b2[0]], np.r_[epP[:, 1], o1[1], o2[1], b2[1]],
                      np.r_[mr(mcat), mr(m1), mr(m2), mr(m2)])
        outP = subject_paths(tmp, "selftest_phot_" + band)
        fits.PrimaryHDU(imgP, hP).writeto(os.path.join(outP, "cutouts", "poss1_red_%s_PH__target.fits" % region), overwrite=True)
        plP = dict(survey="poss1_red", plate="%s_PH" % region, pred_ra=pra, pred_dec=pdec, V=18.6, ra3=400.0, dec3=400.0,
                   smaa=400.0, smia=400.0, theta=0.0, rate=1.0, mid=plate_info(hP)["mid"].isoformat())
        cfgP = dict(cfg, check_known=False)
        rP, cP = measure_one(cfgP, outP, plP, gaia_fn=lambda ra, dec, r: cat6, show=False)

        def near_(cs, s_):
            return ([c for c in cs if math.hypot(c["dra_arcsec"] - s_[0], c["ddec_arcsec"] - s_[1]) < 2.5] or [None])[0]
        more = {}
        if extra:
            # a fast object: 8"/h over 45 min is a 6" trail, longer than half a star width (3.7"): no magnitude
            rT, cT = measure_one(cfgP, outP, dict(plP, rate=8.0), gaia_fn=lambda ra, dec, r: cat6, show=False)
            more["trailed"] = (rT, near_(cT, P1))
            # a Gaia source fainter than G 21 (gaia_cone leaves those out) 5" from the most isolated usable star
            ok_ = (sx < 4.0) & (sg > 16.0) & (sg < 18.0) & (np.abs(sxi) < 150.0) & (np.abs(seta) < 150.0)
            dn = [np.min(np.hypot(sxi[j] - np.delete(sxi, j), seta[j] - np.delete(seta, j))) if ok_[j] else 0.0 for j in range(n_)]
            j0 = int(np.argmax(dn))
            fr, fd = untangent(sxi[j0] + 5.0, seta[j0], pra, pdec)
            faint = np.array([[float(fr), float(fd), np.nan, np.nan, 21.5, np.nan]])
            rF, _ = measure_one(cfgP, outP, plP, gaia_fn=lambda ra, dec, r: cat6, show=False, gaia_faint_fn=lambda *a_: faint)
            more["faint"] = (rF, dn[j0])
        return rP, near_(cP, P1), near_(cP, P2), m1, m2, more
    for region_, band_, label_ in (("XE733", "Rc", "E1029"), ("XO733", "Bj", "O1029")):
        rP, c1, c2, m1, m2, more = phot_scene(region_, band_, label_, extra=(band_ == "Rc"))
        why_ = rP.get("mag_stars_set_aside", {})
        check(rP.get("band") == band_ and rP.get("mag_calibration_stars", 0) >= 30 and why_.get("color_range", 0) >= 1
              and why_.get("crowded", 0) >= 1,
              "%s plate: %s calibration stars; set aside: %s" % (band_, rP.get("mag_calibration_stars"), why_))
        e1 = (c1["band_mag"] - m1) if c1 and np.isfinite(c1.get("band_mag", float("nan"))) else float("nan")
        check(c1 is not None and c1.get("band") == band_ and abs(e1) <= min(0.12, 3.0 * c1["band_mag_err"])
              and c1["rms_mag"] >= c1["band_mag_err"] and abs(c1["rms_mag"] * 10 - round(c1["rms_mag"] * 10)) < 1e-6,
              "%s plate: object of %.1f measured %.2f (error %.2f, rmsMag %s)" % (
                  band_, m1, c1["band_mag"] if c1 else float("nan"), c1.get("band_mag_err", float("nan")) if c1 else float("nan"),
                  c1.get("rms_mag") if c1 else None))
        e2 = (c2["band_mag"] - m2) if c2 and np.isfinite(c2.get("band_mag", float("nan"))) else float("nan")
        check(c2 is not None and "blend" in c2 and c2["mag_calibration"]["deblend"] > 0
              and abs(e2) <= min(0.4, 3.0 * c2["band_mag_err"]),
              "%s plate: object of %.1f 6.8\" from a source as bright, fitted jointly: %.2f (error %.2f, deblending part %s)" % (
                  band_, m2, c2["band_mag"] if c2 else float("nan"), c2.get("band_mag_err", float("nan")) if c2 else float("nan"),
                  c2.get("mag_calibration", {}).get("deblend") if c2 else None))
        if "trailed" in more:
            rT, cT = more["trailed"]
            check(cT is not None and not np.isfinite(cT.get("band_mag", 0.0)) and "trailed" in cT.get("mag_note", "")
                  and "trailed" in rT.get("mag_note", ""), "a 6\" trail (half a star width is 1.9\") gets no magnitude (%s)"
                  % (cT.get("mag_note") if cT else "object not found"))
        if "faint" in more:
            rF, dnear = more["faint"]
            wF = rF.get("mag_stars_set_aside", {})
            check(wF.get("crowded", 0) == why_.get("crowded", 0) + 1
                  and rF.get("mag_calibration_stars", 0) == rP.get("mag_calibration_stars", 0) - 1,
                  "a Gaia source fainter than G 21, 5\" from a calibration star (nearest other star %.0f\"), sets that star "
                  "aside (%s -> %s calibration stars)" % (dnear, rP.get("mag_calibration_stars"), rF.get("mag_calibration_stars")))
    # the calibration rules on their own: star selection, the window, the slope, the error terms
    dxy = [(0, 0), (100, 0), (0, 100), (100, 100), (106, 100), (-100, 0), (-100, -100), (0, -100), (200, 200)]
    gsrc = [(0.5, 0, 17, 1.0, 1), (102, 0, 17, 1.0, 1), (0, 100.3, 17, 1.0, 1), (6, 100, 17, 1.0, 1), (100, 100.2, 17, 1.0, 1),
            (-100, 0.2, 17, 1.0, 0), (-100, -100.2, 17, np.nan, 1), (0.2, -100, 17, 4.5, 1), (200.1, 200, 17, 1.0, 1),
            (205, 200, 21.5, np.nan, 1)]
    G_ = np.array(gsrc, float)
    idx_, cat0_, why0_ = magnitudes.select_stars(np.array([p_[0] for p_ in dxy], float), np.array([p_[1] for p_ in dxy], float),
                                                 G_[:, 0], G_[:, 1], G_[:, 2], G_[:, 3], G_[:, 4], "Rc")
    check(list(idx_) == [0] and why0_ == dict(not_matched=2, crowded=3, no_color_or_pm=2, color_range=1),
          "calibration stars: matched within 1.5\", no other Gaia source or detection within 10\" (a G 21.5 one too), "
          "proper motion and color in range (kept %s; set aside %s)" % (list(idx_), why0_))
    rng3 = np.random.default_rng(5)
    catc = rng3.uniform(14.0, 21.0, 300)
    resp = lambda m: -10.0 + (m - 18.0) - 0.15 * (m - 18.0) ** 2  # noqa: E731  (a curved photographic response)
    instc = resp(catc) + rng3.normal(0.0, 0.03, 300)
    cc_ = magnitudes.calibrate(instc, catc, resp(17.0))
    catl = np.r_[rng3.uniform(14.0, 17.6, 120), rng3.uniform(17.6, 21.0, 6)]
    instl = 0.7 * (catl - 18.0) - 10.0 + rng3.normal(0.0, 0.02, len(catl))
    cl_ = magnitudes.calibrate(instl, catl, 0.7 * (17.5 - 18.0) - 10.0)
    catf = np.r_[rng3.uniform(14.0, 16.5, 40), [18.4, 18.6, 18.8, 19.0, 19.2, 19.4]]
    cf_, wf_ = magnitudes.calibrate(catf - 28.0, catf, 18.9 - 28.0), magnitudes.calibration_problem(catf - 28.0, catf, 18.9 - 28.0)
    check(cc_ is not None and abs(cc_["mag"] - 17.0) < 0.08 and cl_ is not None and abs(cl_["mag"] - 17.5) < 0.05
          and cf_ is None and "within 1 mag" in wf_,
          "calibration: a curved response is followed within 1 mag (%.3f), the slope is fitted (%.3f), and with fewer than "
          "8 stars within 1 mag there is no magnitude (%s)" % (cc_["mag"] - 17.0 if cc_ else float("nan"),
                                                             cl_["mag"] - 17.5 if cl_ else float("nan"), wf_))
    cat_e = np.linspace(17.0, 19.0, 41); inst_e = (cat_e - 25.0) / 1.2 + 0.03 * np.sin(np.arange(41) * 1.7)
    amp_e = 10.0 ** (-((18.0 - 25.0) / 1.2) / 2.5)
    o_ = magnitudes.candidate_mag(inst_e, cat_e, amp_e, 0.08 * amp_e, "Rc", amp_one_source=1.25 * amp_e)
    cal_e = magnitudes.calibrate(inst_e, cat_e, -2.5 * math.log10(amp_e))
    w_n = cal_e["a"] * 2.5 / math.log(10.0) * 0.08; w_d = 0.5 * cal_e["a"] * 2.5 * math.log10(1.25)
    w_t = math.sqrt(cal_e["scatter"] ** 2 + w_n ** 2 + w_d ** 2)
    check(abs(o_["band_mag_err"] - w_t) < 1e-9 and o_["rms_mag"] == math.ceil(w_t * 10 - 1e-6) / 10.0
          and abs(o_["mag_calibration"]["noise"] - round(w_n, 3)) < 1e-9 and abs(o_["mag_calibration"]["deblend"] - round(w_d, 3)) < 1e-9,
          "rmsMag: scatter %.3f, noise %.3f (slope x 1.086 x peak noise / peak), deblending %.3f (half the joint/one-source "
          "change), combined %.3f, rounded up to %s" % (cal_e["scatter"], w_n, w_d, w_t, o_["rms_mag"]))
    # the settings for the report's header
    S_ok = dict(submitter="B. C. Tester", measurers=["B. C. Tester"],
                telescope=dict(name="Palomar 48-inch (1.2-m) Schmidt", aperture="1.2", design="Schmidt", detector="PHO"))
    bads = [("a prog key", dict(S_ok, prog="0a")),
            ("a prog key inside", dict(S_ok, observatory_names={"261": "Palomar Mountain-DSS", "PROG": "0a"})),
            ("an email address", dict(S_ok, submitter="observer@example.org")), ("an unknown key", dict(S_ok, program="0a")),
            ("a comment line over 100 characters", dict(S_ok, comment_lines=["x" * 101])), ("no measurers", dict(S_ok, measurers=[])),
            ("a line break in a name", dict(S_ok, measurers=["B. C. Tester\n# observatory\n! mpcCode 999"])),
            ("a '|' in a name", dict(S_ok, submitter="B. C. | Tester")), ("an empty comment line", dict(S_ok, comment_lines=["  "])),
            ("the example's placeholder name", dict(S_ok, submitter="A. N. Observer"))]
    refused = []
    for what, s_ in bads:
        try:
            mpc_report.check_settings(s_)
        except mpc_report.SettingsError as e:
            if "prog" not in what or "no 'prog'" in str(e):  # a prog key is refused as such, not for another reason
                refused.append(what)
    check(len(refused) == len(bads), "settings refused: %s" % ", ".join(refused))
    try:
        mpc_report.read_settings(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ades_settings.example.json"))
        ex_why = "accepted"
    except mpc_report.SettingsError as e:
        ex_why = str(e)
    check("placeholder" in ex_why, "the example settings file is refused until its names are filled in (%s)" % ex_why[:70])
    ids = [mpc_report.object_ids(t_) for t_ in ("120178 (2003 OP32)", "50000 Quaoar (2002 LM60)", "(2026 ED138)", "2003 OP32",
                                                "2040 P-L")]
    check(ids == [("120178", "2003 OP32", "(120178) 2003 OP32"), ("50000", "2002 LM60", "(50000) Quaoar"), ("", "2026 ED138", "2026 ED138"),
                  ("", "2003 OP32", "2003 OP32"), ("", "2040 P-L", "2040 P-L")],
          "permID and provID from Horizons' target names (%s)" % ids)
    rt_ = [mpc_report.rms_time(dict(region=r_, clock_sigma_min=s_, clock_min=t_)) for r_, s_, t_ in (
        ("XE564", 0.42, -0.04), ("XO564", 0.42, -0.04), ("XO587", 0.30, -7.73), ("XE889", 0.6, -0.8), ("XE1", 0.0, 0.0))]
    check(rt_ == [30, 60, 470, 40, None], "rmsTime: red, the clock's uncertainty; blue, at least 60 s and the red plate's correction (%s)" % rt_)
    # the comment lines follow this version's clock rule (blue: written start rounded, no correction; red: Hill's own
    # clock on the start as written, or the survey median on the rounded start) and name the date's sources
    tl_ = poss1_time_lines([
        dict(label="E1067", region="XE564", clock_min=-0.04, clock_source="Hill 2026 per-plate clock (this plate, on_line 2)", clock_from_partner=False,
             time_note="POSS-I: hours+hundredths, start, clock -0.04 min (...); date +1 d from Hill 2026 (Palomar log)"),
        dict(label="E1193", region="XE704", clock_min=-0.80, clock_source="survey median", clock_from_partner=False,
             time_note="POSS-I: hours+hundredths, start, clock -0.80 min (survey median); date +1 d from Palomar log record 1, plate 1193, tied by field and time"),
        dict(label="O1193", region="XO704", clock_min=0.0, clock_source="written start, no correction", clock_from_partner=False, time_note="")])
    check(tl_[0].endswith("UT date from Hill (2026) and the Palomar log.") and "on the start as written" in tl_[1]
          and "rounded to the whole minute, clock -0.80 min (the survey median" in tl_[2]
          and tl_[3] == "O1193: written start, rounded to the whole minute; no clock correction."
          and not any("per-plate value" in t_ for t_ in tl_),
          "comment lines: each plate's clock and rounding under this version's rule (%s)" % " | ".join(tl_))
    sc_ = star_comments([dict(label="E1193", region="XE704", clock_min=-0.80, clock_source="survey median", clock_from_partner=False,
                              time_note="; date +1 d from Hill 2026 (asteroids)", best_band="Rc", best_band_mag=18.0, best_rms_mag=0.3),
                         dict(label="O1193", region="XO704", clock_min=0.0, clock_source="written start, no correction",
                              clock_from_partner=False, time_note="")], "(4197) Morpheus")
    check(any("O1193: written start, rounded" in t_ for t_ in sc_) and not any("per-plate value" in t_ for t_ in sc_)
          and all(len(t_) <= mpc_report.MAX_COMMENT for t_ in sc_),
          "star-mode comments: a blue plate's written start, no Hill clock claimed for it; lines of %d characters or fewer" % mpc_report.MAX_COMMENT)

    def prow(plate, mid, ra, dec, region, label, mag, rep=True):
        return dict(plate=plate, status="ok", reportable=rep, mpc="261", mid=mid, best_ra=ra, best_dec=dec, best_sig_ra=0.21,
                    best_sig_dec=0.16, best_band="Rc" if region.startswith("XE") else "Bj", best_band_mag=mag,
                    best_rms_mag=0.3 if mag is not None else None, region=region, label=label, emulsion="",
                    exp_min=45.0 if region.startswith("XE") else 12.0, clock_sigma_min=0.42, clock_min=-0.04,
                    clock_source="Hill 2026 per-plate value", target_name="123456 (2001 AB12)", best_blend=None)
    rows_ = [prow("poss1_red_XE733_A", "1954-04-03T06:11:06.400000", 169.479091, -10.803498, "XE733", "E1029", 18.31),
             prow("poss1_blue_XO733_B", "1954-04-03T06:44:12.000000", 169.478716, -10.80338, "XO733", "O1029", None),
             prow("poss1_red_XE734_C", "1955-01-10T08:00:00", 170.1, -10.5, "XE734", "E1300", 18.5),
             prow("poss1_red_XE735_D", "1954-04-03T07:30:00", 169.6, -10.9, "XE735", "E1030", 18.4, rep=False)]
    ot_ = [mpc_report.obs_time(t_) for t_ in ("1954-05-25T07:46:27.660000", "1954-05-25T07:46:27.400000",
                                               "1954-12-31T23:59:59.600000")]
    check(ot_ == ["1954-05-25T07:46:28Z", "1954-05-25T07:46:27Z", "1955-01-01T00:00:00Z"], "obsTime rounded to the second (%s)" % ot_)
    two_nights = [prow("poss1_red_XE740_G", "1954-12-20T13:40:00", 170.0, -10.0, "XE740", "E1301", 18.0),
                  prow("poss1_blue_XO741_H", "1954-12-21T01:30:00", 170.1, -10.1, "XO741", "O1302", 18.0)]
    kn_, hn_ = mpc_report.select_rows(two_nights)
    check(not kn_ and len(hn_) == 2, "positions 11.8 h apart on two Palomar nights are two single positions, held back")
    # the two positions of a night must agree with each other (robustness review of 27 Nov 2026, star M1)
    off_ = lambda r_, dra_, ddec_: dict(r_, best_dra=dra_, best_ddec=ddec_)  # noqa: E731
    lim_ = 3.0 * math.hypot(0.21, 0.21)
    pk_, ph_ = mpc_report.select_rows([off_(rows_[0], 0.30, -0.10), off_(rows_[1], 0.30 - (lim_ - 0.02), -0.10)])
    pk2_, ph2_ = mpc_report.select_rows([off_(rows_[0], 0.30, -0.10), off_(rows_[1], 0.30 - (lim_ + 0.02), -0.10)])
    pk3_, ph3_ = mpc_report.select_rows([off_(rows_[0], 150.0, 0.0), off_(rows_[1], -150.0, 0.0)])
    pk4_, _ = mpc_report.select_rows([off_(rows_[0], 0.0, 0.0), off_(rows_[1], 0.0, 3.0 * math.hypot(0.16, 0.16) + 0.02)])
    pr_ = lambda r_, e_: dict(r_, pred_ra=r_["best_ra"] - e_ / 3600.0 / math.cos(math.radians(r_["best_dec"])), pred_dec=r_["best_dec"])  # noqa: E731
    pk5_, _ = mpc_report.select_rows([pr_(rows_[0], 0.3), pr_(rows_[1], 0.5)])
    pk6_, ph6_ = mpc_report.select_rows([pr_(rows_[0], 150.0), pr_(rows_[1], -150.0)])
    pk7_, ph7_ = mpc_report.select_rows([rows_[0], dict(rows_[0]), dict(rows_[1], best_ra=None)])
    third_ = prow("poss1_red_XE736_E", "1954-04-03T07:20:00", 169.4785, -10.8033, "XE736", "E1031", 18.3)
    pk8_, ph8_ = mpc_report.select_rows([off_(rows_[0], 0.3, -0.1), off_(rows_[1], 0.3, -0.1), off_(third_, 9.0, -0.1)])
    pk9_, _ = mpc_report.select_rows([off_(rows_[0], 0.3, -0.1), off_(rows_[1], 0.3, -0.1), off_(third_, 0.2, 0.0)])
    # the clock: an object moving east at 40"/h on plates with clocks good to 0.6 min adds 0.4" a plate in RA, none in Dec
    fast_ = lambda r_, dra_, ddec_=0.0: dict(off_(r_, dra_, ddec_), rate_arcsec_h=40.0, rate_ra_arcsec_h=40.0, rate_dec_arcsec_h=0.0,  # noqa: E731
                                             clock_sigma_min=0.6)
    limc_ = 3.0 * math.sqrt(2 * 0.21 ** 2 + 2 * 0.4 ** 2)
    pk10_, _ = mpc_report.select_rows([fast_(rows_[0], 0.0), fast_(rows_[1], limc_ - 0.05)])
    pk11_, _ = mpc_report.select_rows([fast_(rows_[0], 0.0), fast_(rows_[1], limc_ + 0.05)])
    pk12_, _ = mpc_report.select_rows([fast_(rows_[0], 0.0), fast_(rows_[1], 0.0, 3.0 * math.hypot(0.16, 0.16) + 0.05)])
    pk13_, _ = mpc_report.select_rows([dict(fast_(r_, d_), rate_ra_arcsec_h=None) for r_, d_ in ((rows_[0], 0.0), (rows_[1], lim_ + 0.05))])
    dz_ = mpc_report.plate_row(dict(rows_[0], best_dec=-0.0000001), "123456", "")["dec"]
    prd_ = lambda r_, n_: dict(r_, pred_ra=r_["best_ra"], pred_dec=r_["best_dec"] - n_ / 3600.0)  # noqa: E731
    limd_ = 3.0 * math.hypot(0.16, 0.16)
    pk14_, _ = mpc_report.select_rows([prd_(rows_[0], 0.0), prd_(rows_[1], limd_ - 0.02)])
    pk15_, _ = mpc_report.select_rows([prd_(rows_[0], 0.0), prd_(rows_[1], limd_ + 0.02)])
    at0_ = lambda r_, ra_, e_: dict(r_, best_ra=ra_, best_dec=0.0, pred_ra=(ra_ - e_ / 3600.0) % 360.0, pred_dec=0.0)  # noqa: E731
    pk16_, _ = mpc_report.select_rows([at0_(rows_[0], 0.00005, 0.3), at0_(rows_[1], 359.99995, 0.5)])     # the predictions on the other side of 0h
    pk17_, _ = mpc_report.select_rows([at0_(rows_[0], 0.00005, 0.3), at0_(rows_[1], 359.99995, 0.3 + lim_ + 0.05)])
    pk18_, ph18_ = mpc_report.select_rows([rows_[0], dict(rows_[1], best_sig_ra=float("nan"))])
    check(len(pk_) == 2 and not ph_ and not pk2_ and len(ph2_) == 2 and "disagree" in ph2_[0][1] and not pk3_ and len(ph3_) == 2
          and not pk4_ and len(pk5_) == 2 and not pk6_ and len(ph6_) == 2 and not pk7_ and len(ph7_) == 1
          and not pk8_ and len(ph8_) == 3 and len(pk9_) == 3 and limc_ > lim_ + 0.5 and len(pk10_) == 2 and not pk11_ and not pk12_
          and not pk13_ and dz_ == "0.000000" and len(pk14_) == 2 and not pk15_ and len(pk16_) == 2 and not pk17_
          and not pk18_ and len(ph18_) == 2 and "its position error is not a number" in [w_ for _, w_ in ph18_],
          "report: a night whose two positions differ by more than 3 sigma, after the predicted motion, is held back (%s)"
          % (ph2_[0][1][:60] if ph2_ else None))
    fm_ = [mpc_report.plate_row(dict(rows_[0], best_ra=ra_, best_sig_ra=sg_), "123456", "")[k_]
           for ra_, sg_, k_ in ((359.9999996, 0.21, "ra"), (-0.0000001, 0.21, "ra"), (0.0000004, 0.21, "ra"), (169.5, 0.004, "rmsRA"))]
    check(fm_ == ["0.000000", "0.000000", "0.000000", "0.01"], "report: RA is never written as 360.000000 or -0.000000, an error never as 0.00 (%s)" % fm_)
    # the shipped tables are checked before use (robustness review, C2)
    tb_ = []
    for nm_ in sorted(TABLE_SHA256):
        raw_ = open(table_path(nm_), "rb").read()
        cut_p_, crlf_p_ = os.path.join(tmp, "cut_" + nm_), os.path.join(tmp, "crlf_" + nm_)
        cr_p_, bom_p_ = os.path.join(tmp, "cr_" + nm_), os.path.join(tmp, "bom_" + nm_)
        lf_ = raw_.replace(b"\r\n", b"\n")
        open(cut_p_, "wb").write(raw_[:len(raw_) // 2]); open(crlf_p_, "wb").write(lf_.replace(b"\n", b"\r\n"))
        open(cr_p_, "wb").write(lf_.replace(b"\n", b"\r")); open(bom_p_, "wb").write(b"\xef\xbb\xbf" + raw_)
        for what_, p_ in (("cut", cut_p_), ("missing", os.path.join(tmp, "none_" + nm_)), ("crlf", crlf_p_), ("cr", cr_p_), ("bom", bom_p_),
                          ("shipped", None)):
            try:
                checked_table(nm_, p_); tb_.append((what_, "ok"))
            except TableError as e:
                tb_.append((what_, "refused: " + ("missing" if "is missing" in str(e) else "changed")))
    check(tb_ == [("cut", "refused: changed"), ("missing", "refused: missing"), ("crlf", "ok"), ("cr", "ok"), ("bom", "refused: changed"),
                  ("shipped", "ok")] * 3,
          "a shipped table that is cut short or missing is refused; other line ends are not a change (%s)" % tb_[:4])
    try:
        mpc_report.write_report([dict(rows_[0], label="E1@29"), rows_[1]], "123456 (2001 AB12)", S_ok, VERSION,
                                os.path.join(tmp, "report_at.psv")); guard_ = "written"
    except ValueError:
        guard_ = "refused"
    check(guard_ == "refused" and not os.path.exists(os.path.join(tmp, "report_at.psv")),
          "a report that would carry an email-like '@' is not written")
    rp_ = os.path.join(tmp, "report_test.psv")
    w_ = mpc_report.write_report(rows_, "123456 (2001 AB12)", S_ok, VERSION, rp_)
    check(w_["written"] == ["poss1_red_XE733_A", "poss1_blue_XO733_B"] and [p_ for p_, _ in w_["held_back"]] == ["poss1_red_XE734_C"]
          and w_["no_mag"] == ["poss1_blue_XO733_B"],
          "report: a night with two positions is written, a single position held back, a plate not reportable left out")
    head_, back_ = mpc_report.read_psv(rp_)
    txt_ = open(rp_).read()
    want_ = [dict(permID="123456", provID="2001 AB12", mode="PHO", stn="261", obsTime="1954-04-03T06:11:06Z", ra="169.479091",
                  dec="-10.803498", rmsRA="0.21", rmsDec="0.16", mag="18.3", rmsMag="0.3", band="Rc", photCat="Gaia3",
                  rmsTime="30", astCat="Gaia3", remarks="POSS-I E1029 (DSS XE733), 103aE, 45 min"),
             dict(permID="123456", provID="2001 AB12", mode="PHO", stn="261", obsTime="1954-04-03T06:44:12Z", ra="169.478716",
                  dec="-10.803380", rmsRA="0.21", rmsDec="0.16", mag="", rmsMag="", band="", photCat="", rmsTime="60",
                  astCat="Gaia3", remarks="POSS-I O1029 (DSS XO733), 103aO, 12 min")]
    check(back_ == want_, "report read back: the values written (%s)" % [r_ for r_ in back_ if r_ not in want_])
    lines_ = txt_.splitlines()
    check(not any(k_.lower() == "prog" for k_ in (back_[0] if back_ else {})) and "@" not in txt_
          and all(len(l_) <= 100 for l_ in lines_ if l_.startswith("! line"))
          and lines_[:6] == ["# version=2022", "# observatory", "! mpcCode 261", "! name Palomar Mountain-DSS", "# submitter",
                             "! name B. C. Tester"],
          "report: no prog column, no email, comment lines within 100 characters, header blocks in order")
    # what the trail mode uses: any instrumental scale, extra error terms, a blue plate's own clock, rmsCorr, pairs
    rng2 = np.random.default_rng(11)
    cat_ = rng2.uniform(16.0, 20.0, 60); inst_ = 0.85 * cat_ - 25.0 + rng2.normal(0.0, 0.05, 60)
    ca_ = magnitudes.calibrate(inst_, cat_, 0.85 * 18.6 - 25.0); cb_ = magnitudes.calibrate(inst_ + 3.0, cat_, 0.85 * 18.6 - 22.0)
    e_, r_, _ = magnitudes.rms_mag(0.12, dict(noise=0.10, trail=0.05))
    check(ca_ is not None and cb_ is not None and abs(ca_["mag"] - 18.6) < 0.05 and abs(ca_["mag"] - cb_["mag"]) < 1e-9
          and abs(e_ - math.sqrt(0.12 ** 2 + 0.10 ** 2 + 0.05 ** 2)) < 1e-12 and r_ == 0.2
          and np.isnan(magnitudes.rms_mag(0.1, dict(noise=float("nan")))[1]),
          "calibration takes any instrumental scale; rmsMag takes extra terms and is nan if one is missing")
    rt2 = mpc_report.rms_time(dict(region="XO587", clock_sigma_min=0.4, clock_min=0.0, clock_from_partner=False))
    check(rt2 == 30, "rmsTime: a blue plate with a clock of its own gets its own uncertainty (%s s)" % rt2)
    rows_c = [dict(rows_[0], best_rms_corr=0.25), dict(rows_[1]),
              dict(rows_[0], plate="poss1_red_XE736_E", mid="1954-04-04T06:11:06", region="XE736", label="E1031"),
              dict(rows_[0], plate="poss1_red_XE737_F", mid="1954-04-04T07:11:06", region="XE737", label="E1032")]
    rcp_ = os.path.join(tmp, "report_corr.psv")
    w2_ = mpc_report.write_report(rows_c, "123456 (2001 AB12)", S_ok, VERSION, rcp_, require_pair=True)
    _, b2_ = mpc_report.read_psv(rcp_)
    check(w2_["written"] == ["poss1_red_XE733_A", "poss1_blue_XO733_B"]
          and sorted(p_ for p_, _ in w2_["held_back"]) == ["poss1_red_XE736_E", "poss1_red_XE737_F"]
          and len(b2_) == 2 and b2_[0].get("rmsCorr") == "0.250" and b2_[1].get("rmsCorr") == ""
          and w2_["validation"][0] in ("ok", "not installed"),
          "report with pairs required: a night of two red plates held back; rmsCorr written when given (validation %s)"
          % w2_["validation"][0])
    st_, vt_ = w_["validation"]
    if st_ == "not installed":
        log("  note iau-ades not installed: the report's validation against the MPC schema was not tested")
    else:
        bad_ = os.path.join(tmp, "report_prog.psv")
        with open(bad_, "w") as f:
            f.write("\n".join(("prog|" + l_) if l_.startswith("permID") else (("0a  |" + l_) if l_.startswith("123456") else l_)
                              for l_ in lines_) + "\n")
        check(st_ == "ok" and mpc_report.validate(bad_)[0] == "failed",
              "report: passes the MPC submission schema (iau-ades); the same file with a prog column fails (%s)" % vt_[:40])
        pv_ = os.path.join(tmp, "report_band.psv")
        wv_ = mpc_report.write_report([dict(rows_[0], best_rms_mag=0.0), dict(rows_[1], best_band="Bj", best_band_mag=19.0,
                                                                               best_rms_mag=0.3)],
                                      "123456 (2001 AB12)", S_ok, VERSION, pv_)
        check(wv_["path"] is None and not os.path.exists(pv_) and wv_["invalid_path"] and os.path.exists(wv_["invalid_path"])
              and "rmsMag" in wv_["validation"][1],
              "report: a file that fails the schema is kept only as .invalid.psv, with the validator's reason")
    log("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    return ok


# ------------------------------------------------------------------------------------------------- main

def object_subject(obj, years, surveys=None):
    """a subject for --object: '50000', '(50000) Quaoar' or '50000 Quaoar' (numbered), '2026 ED138', '2026ED138' or
    '2040 P-L' (designation), or a name ('Quaoar'). Returns (cfg, output folder name)."""
    s = re.sub(r"\s+", " ", str(obj)).strip()
    mp = re.match(r"^\((.*)\)$", s)
    if mp and _desig(mp.group(1)):  # '(2026 ED138)', as Horizons prints it
        s = mp.group(1).strip()
    des = _desig(s)
    m = re.match(r"^\(?(\d+)\)?(?: ([A-Za-z][A-Za-z' -]*))?$", s)  # a number, then only a name
    if des:  # checked first: '2026 ED138' and '2040 P-L' are designations, not number 2026 or 2040 with a name
        cfg = dict(designation=des, names=[des], horizons_command="DES=%s;" % des)
    elif m:
        names = [m.group(1)] + ([m.group(2)] if m.group(2) else [])
        cfg = dict(designation=" ".join(names), names=names, horizons_command="%s;" % m.group(1))
    elif re.match(r"^[A-Za-z][A-Za-z' -]{1,40}$", s):
        cfg = dict(designation=s, names=[s], horizons_command="%s;" % s)
    else:
        raise ValueError("--object: give a number, a provisional designation or a name (got %r)" % obj)
    y0, y1 = int(years[0]), int(years[1])
    if not (1889 < y0 <= y1 < 2060):
        raise ValueError("--years: two years, first <= last, between 1890 and 2059 (got %s %s)" % (years[0], years[1]))
    cfg.update(years=[y0, y1], box_factor=1.5, min_box_arcsec=60.0, cutout_arcmin=10.0,
               note="made by --object (precovery.py %s)" % VERSION)
    if surveys:
        bad = [v for v in surveys if v not in SURVEYS]
        if bad:
            raise ValueError("--surveys: unknown %s (known: %s)" % (", ".join(bad), ", ".join(SURVEYS)))
        cfg["surveys"] = list(surveys)
    return cfg, safe_name("%s_%d-%d" % (cfg["designation"].replace(" ", "_"), y0, y1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", nargs="?", help="a name in targets/precovery/ (without .json), or a path to a .json file")
    ap.add_argument("--object", metavar="NAME", help="search for this object instead of a subject file: a number "
                    "(50000), a provisional designation (2026 ED138) or a name (Quaoar); needs --years")
    ap.add_argument("--years", nargs=2, type=int, metavar=("FIRST", "LAST"), help="with --object: the years to search")
    ap.add_argument("--surveys", nargs="+", metavar="SURVEY", help="with --object: the DSS surveys to search "
                    "(default: all of %s)" % ", ".join(SURVEYS))
    ap.add_argument("--plan", action="store_true", help="only find the plates")
    ap.add_argument("--fetch", action="store_true", help="only download the cutouts")
    ap.add_argument("--measure", action="store_true", help="only measure the downloaded cutouts")
    ap.add_argument("--self-test", action="store_true", help="run the offline self-test")
    ap.add_argument("--ades", metavar="SETTINGS", help="after measuring, write the report file for the Minor Planet "
                    "Center (ADES PSV) with the reportable positions; SETTINGS is a JSON file with the names for its "
                    "header (see ades_settings.example.json)")
    ap.add_argument("--probe", nargs=2, type=float, metavar=("RA", "DEC"),
                    help="ask every survey which plate covers RA DEC (deg) and print its date; checks the DSS link")
    ap.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")),
                    help="folder that holds targets/ and output/ (default: the folder above tools/)")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    settings = None
    if a.ades:
        if (a.plan or a.fetch) and not a.measure:
            ap.error("--ades goes with --measure or a whole run")
        try:
            settings = mpc_report.read_settings(a.ades)
        except mpc_report.SettingsError as e:
            ap.error(str(e))
    try:
        check_tables()
    except TableError as e:
        sys.exit("STOPPED: %s" % e)
    if a.probe:
        for sv in SURVEYS:
            try:
                hdu = fetch_dss(sv, a.probe[0], a.probe[1], 1.0)
                if hdu is None:
                    log("  %-16s no plate here (the archive says this survey has none)" % sv)
                    continue
                hh = hdu.header
                raw = "  ".join("%s=%r" % (k, hh.get(k)) for k in ("DATE-OBS", "UT", "EXPOSURE", "EPOCH", "PLTLABEL",
                                                                     "REGION", "PLATEID", "BANDPASS", "TELESCOP"))
                log("  %-16s raw: %s" % (sv, raw))
                inf = plate_info(hh)
                log("  %-16s plate %-14s %s  exp %5.1f min  %-28s site %s mpc %s %s" % (
                    sv, inf["plate"], inf["start"].isoformat(), inf["exp_min"], inf["telescope"], inf["site"],
                    inf["mpc"], inf["flag"]))
            except Exception as e:  # noqa
                log("  %-16s error: %s" % (sv, e))
            time.sleep(0.5)
        return
    if a.object:
        if a.subject:
            ap.error("give a subject or --object, not both")
        if not a.years:
            ap.error("--object needs --years FIRST LAST")
        try:
            cfg, name = object_subject(a.object, a.years, a.surveys)
        except ValueError as e:
            ap.error(str(e))
        out = subject_paths(a.root, name)
        if a.plan or not (a.fetch or a.measure):  # what was planned: give this file to rerun it, or edit it
            write_json(os.path.join(out, name + ".json"), cfg)
    else:
        if not a.subject:
            ap.error("give a subject, or --object NAME --years FIRST LAST")
        if a.years or a.surveys:
            ap.error("--years and --surveys go with --object; a subject file sets them itself")
        sf = a.subject if a.subject.endswith(".json") else os.path.join(a.root, "targets", "precovery", a.subject + ".json")
        try:
            cfg = check_subject(json.load(open(sf)))
        except (SubjectError, ValueError, OSError) as e:
            sys.exit("STOPPED: subject file %s: %s" % (sf, e))
        name = os.path.splitext(os.path.basename(sf))[0]
        out = subject_paths(a.root, name)
    log("precovery.py %s  subject %s  -> %s" % (VERSION, cfg["designation"], out))
    every = not (a.plan or a.fetch or a.measure)
    if a.plan or every:
        try:
            step_plan(cfg, out)
        except PlanIncomplete:
            sys.exit(3)
        except SubjectMismatch as e:
            log("STOPPED: %s" % e)
            sys.exit(2)
    try:
        if a.fetch or every:
            step_fetch(cfg, out)
        if a.measure or every:
            step_measure(cfg, out)
            if settings is not None:
                step_report(out, settings)
    except PlanIncomplete as e:
        log("STOPPED: %s" % e)
        sys.exit(3)


if __name__ == "__main__":
    main()
