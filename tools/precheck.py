"""Checks before a target is searched, for the trail mode (the bar for an NEA: "no other known object"; and before each
target, the MPC database for existing 1950s observations and the Sentry and NEOCC risk lists). Reads only the two
POSS-I plates' headers (1' cutouts) and opens no plate image. The headers and predictions are stored in the run folder
in the form trails.py --run reuses.

  python3 precheck.py <designation> <horizons command> <ra> <dec> <out dir>
      -> <out dir>/precheck.json and precheck.txt; exit 0 clear, 2 stop (a reason is given), 1 the check itself failed
  python3 precheck.py --self-test

Known objects: SkyBoT at each plate's mid-exposure, from the plate's site, in a cone holding the search circle and the
trail, with what SkyBoT lists inside that cone only when asked with a wider one (trails.known_objects_wide). For each object other than the target, the closest approach of its own path during the exposure (SkyBoT's
place and rates) to the target's predicted trail. Stop when one could be what is measured: within KNOWN_NEAR of the
trail (plus 3 times its position error where that error is small enough to mean something), and V at most
KNOWN_MAX_V or unknown. A warning when one brighter than KNOWN_MAX_V crosses the search circle, or when one has a
position error too large to place it."""
import datetime as dt, json, math, os, sys, time, urllib.error, urllib.parse, urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import precovery as pc  # noqa: E402
import trails as tr     # noqa: E402
import mpc_report       # noqa: E402  (its object_ids: the number or designation to ask by)

KNOWN_NEAR = tr.KNOWN_NEAR          # arcsec between the two paths
KNOWN_MAX_V = tr.KNOWN_MAX_V        # fainter than this cannot show on a POSS-I plate
KNOWN_MAX_ERR = tr.KNOWN_MAX_ERR    # arcsec: beyond this an object's place says little
EARLY_YEAR = 1960                   # observations before this count as "1950s positions"
MPC_GET_OBS = "https://data.minorplanetcenter.net/api/get-obs"
SENTRY = "https://ssd-api.jpl.nasa.gov/sentry.api?"
NEOCC_RISK = "https://neo.ssa.esa.int/PSDB-portlet/download?file=esa_risk_list"
NEOCC_MIN_ROWS = 1500               # the risk list has about 2,200 rows (Nov 2026); far fewer means a partial or changed answer
SENTRY_NOT_LISTED = ("specified object not found", "specified object removed")   # the API's own words (checked 18 Nov 2026)
SENTRY_REMOVED_AS = "specified object removed as "   # asked by number, Sentry names the designation it was listed under (18 Nov 2026)


def get_text(url, tries=3):
    """a public page outside the measurement's own archives (Sentry, NEOCC), read-only"""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dss-precovery precheck"}), timeout=120) as r:
                return r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return e.read().decode("utf-8", "replace")
            if k == tries - 1:
                raise RuntimeError("%s: %s" % (url, e))
        except Exception as e:  # noqa
            if k == tries - 1:
                raise RuntimeError("%s: %s" % (url, e))
        time.sleep(5 * (k + 1))


def post_json(url, body, tries=3):
    data = json.dumps(body).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="GET")
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:  # noqa
            if k == tries - 1:
                raise RuntimeError("%s: %s" % (url, e))
            time.sleep(5 * (k + 1))


def plate_prediction(survey, cmd, ra, dec, out):
    """header, times and the five predicted points across the exposure, stored as trails.measure() reads them"""
    h0 = tr.plate_header(survey, ra, dec, out)
    info = pc.plate_info(h0)
    t0, exp = info["start"], info["exp_min"]
    ef = os.path.join(out, "%s_eph.json" % survey)
    tag = dict(command=cmd, site=info["site"], start=t0.isoformat(), exp_min=exp)
    eph = None
    if os.path.exists(ef):
        old = json.load(open(ef))
        if isinstance(old, dict) and old.get("for") == tag:
            eph = old["points"]
    if eph is None:
        eph = [pc.horizons_at(cmd, info["site"], pc.jd_from_datetime(t0 + dt.timedelta(minutes=f * exp))) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        json.dump({"for": tag, "points": eph}, open(ef, "w"))
    return info, eph


def known_on_plate(info, eph):
    """known objects near the predicted trail of one plate"""
    mid = eph[2]
    radius = max(tr.SEARCH_MIN_ARCSEC, tr.SEARCH_FACTOR * mid["smaa"])
    cd = math.cos(math.radians(mid["dec"]))
    pts = [tr.step_arcsec(e, mid, cd) for e in eph]
    half = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) / 2.0
    kn = tr.known_objects_wide(info["site"], pc.jd_from_datetime(info["mid"]), mid["ra"], mid["dec"], radius + half + 300.0)
    keys = pc.name_keys([mid.get("target", "")])
    rows, target_seen = [], False
    for k in kn:
        if pc._is_target(k, keys):
            target_seen = True
            continue
        # closest approach of the object's path to the target's path (both sampled across the exposure)
        dists = []
        for i, (x, y) in enumerate(pts):
            dtt = (i / 4.0 - 0.5) * info["exp_min"] / 60.0     # hours from mid-exposure
            vx, vy = k.get("dra", float("nan")), k.get("ddec", float("nan"))
            ox = k["xi"] + (vx * dtt if np.isfinite(vx) else 0.0); oy = k["eta"] + (vy * dtt if np.isfinite(vy) else 0.0)
            dists.append(math.hypot(ox - x, oy - y))
        dist = min(dists + [pc._trail_distance(x, y, k, info["exp_min"]) for x, y in pts])
        err = k.get("err") if isinstance(k.get("err"), (int, float)) and np.isfinite(k.get("err")) else float("nan")
        v = k.get("V") if isinstance(k.get("V"), (int, float)) and np.isfinite(k.get("V")) else None
        placed = np.isfinite(err) and err <= KNOWN_MAX_ERR
        # within KNOWN_NEAR of the trail plus 3 times its error, the error counted up to KNOWN_MAX_ERR (an unknown error
        # counts as that much), so a larger error never shrinks the reach (audit 4, m2)
        near = dist <= KNOWN_NEAR + 3 * (min(err, KNOWN_MAX_ERR) if np.isfinite(err) else KNOWN_MAX_ERR)
        bright = v is None or v <= KNOWN_MAX_V
        reach = 3 * err if np.isfinite(err) else 3 * KNOWN_MAX_ERR       # an unknown error counts as a large one
        if near and bright:
            verdict = "stop: could be what is measured"
        elif bright and not placed and dist <= radius + half + reach:
            verdict = "stop: position too uncertain to rule out"        # stop when unsure (audit 4, m2); was a warning
        elif bright and dist <= radius + half:
            verdict = "warn: crosses the search circle"
        else:
            continue
        rows.append(dict(name=k.get("label") or k.get("name"), V=v, err_arcsec=None if not np.isfinite(err) else round(err, 1),
                         closest_arcsec=round(dist, 1), rate=[k.get("dra"), k.get("ddec")], cls=k.get("cls"), verdict=verdict))
    return dict(search_radius_arcsec=round(radius, 1), trail_arcsec=round(2 * half, 1), skybot_found_target=target_seen,
                skybot_entries=len(kn), skybot_wide_only=sum(1 for k in kn if k.get("skybot_wide_only")), objects=rows)


def early_observations(desig):
    """the MPC's observations of the object before EARLY_YEAR: [(date, station)]"""
    d = post_json(MPC_GET_OBS, {"desigs": [desig], "output_format": ["OBS80"]})
    rec = d[0] if isinstance(d, list) and d else d
    if not isinstance(rec, dict) or "error" in rec or not isinstance(rec.get("OBS80"), str):
        raise RuntimeError("MPC: unexpected answer (%s)" % str(d)[:120])
    text = rec["OBS80"]
    out, parsed = [], 0
    for line in text.splitlines():
        if len(line) < 80 or line[14] in ("s", "v", "r"):      # second lines of satellite, roving and radar observations
            continue
        if line[14] == "R":     # radar, which has its own layout and began in the 1960s, so it is never early (dev5 check)
            continue
        try:
            y = int(line[15:19]); float(line[23:32]); int(line[20:22])
        except ValueError:
            # a line of 80 columns that is not an observation: an error text or a changed layout (follow-up check, finding 1)
            raise RuntimeError("MPC: a line that is not an 80-column observation: %r" % line[:60])
        if not line[77:80].strip():
            raise RuntimeError("MPC: an observation without a station code: %r" % line[:60])
        parsed += 1
        if y < EARLY_YEAR:
            out.append((line[15:32].strip(), line[77:80]))
    if parsed == 0:
        # every known NEA has observations: none means a failed or changed answer, not "no early ones" (audit 4, M2)
        raise RuntimeError("MPC: no observations returned for %s" % desig)
    return out, parsed


def sentry_listed(desig, names=()):
    """names: the object's number, name and designations. "removed as <designation>" counts as not listed only when the
    designation is one of them"""
    d = json.loads(get_text(SENTRY + urllib.parse.urlencode({"des": desig})))
    if "error" in d:
        err = str(d["error"]).strip()
        if err.lower() in SENTRY_NOT_LISTED:     # only the API's own words count as "not listed" (audit 4, M2)
            return False, err
        if err.lower().startswith(SENTRY_REMOVED_AS):
            was = err[len(SENTRY_REMOVED_AS):].strip()
            own = set(str(n).replace(" ", "").upper() for n in [desig] + list(names) if str(n).strip())
            if was and was.replace(" ", "").upper() in own:
                return False, err
            raise RuntimeError("Sentry: %s, which is not one of the object's names (%s)" % (err, ", ".join(sorted(own))))
        raise RuntimeError("Sentry: %s" % d["error"])
    if "summary" not in d or "data" not in d:
        raise RuntimeError("Sentry: unexpected answer (%s)" % str(d)[:120])
    return True, "listed (%s)" % d["summary"].get("ps_max", "")


def neocc_listed(names):
    """names: the object's number, name and designations; the list's first column holds a designation, or a number and
    a designation ('443104               2013XK22')"""
    text = get_text(NEOCC_RISK)
    if "Num/des" not in text:
        raise RuntimeError("NEOCC risk list: unexpected answer")
    keys = set(str(n).replace(" ", "").upper() for n in names if str(n).strip())
    rows = [line for line in text.splitlines() if "|" in line]
    if len(rows) < NEOCC_MIN_ROWS:      # a header with few or no rows is a partial or changed answer (audit 4, M2)
        raise RuntimeError("NEOCC risk list: %d rows, fewer than %d" % (len(rows), NEOCC_MIN_ROWS))
    listed = []
    for line in rows:
        field = line.split("|")[0].strip()
        if any(tok.replace(" ", "").upper() in keys for tok in [field] + [x for x in field.split("  ") if x.strip()]):
            listed.append(field)
    return bool(listed), listed


def object_aliases(names):
    """'2062 Aten (1976 AA)' -> '2062', 'Aten', '1976 AA', with the strings themselves; not single words of a designation"""
    import re as _re
    aliases = set(n for n in names if n)
    for n in names:
        for m in _re.findall(r"\(([^)]*)\)", str(n)):
            aliases.add(m)
        rest = _re.sub(r"\([^)]*\)", " ", str(n)).strip()
        mm = _re.match(r"^(\d+)\s+(.+)$", rest)
        if mm and not _re.match(r"^(1[89]|20)\d\d\s+[A-Z]", rest):
            aliases.update([mm.group(1), mm.group(2)])
        elif rest:
            aliases.add(rest)
    return aliases


def run(desig, cmd, ra, dec, out):
    pc.check_tables()   # the plate dates and clocks come from the shipped tables: missing or changed, nothing is run
    os.makedirs(out, exist_ok=True)
    res = dict(designation=desig, horizons_command=cmd, tool_version=pc.VERSION, rules=pc.RULES, checked_utc=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds"), plates={},
               stop=[], warn=[], failed=[])
    names = [desig]
    for sv in ("poss1_red", "poss1_blue"):
        try:
            info, eph = plate_prediction(sv, cmd, ra, dec, out)
            k = known_on_plate(info, eph)
            res["plates"][sv] = dict(plate=info["plate"], mid=info["mid"].isoformat(timespec="seconds"), V=eph[2]["V"], **k)
            names.append(eph[2].get("target", ""))
            for o in k["objects"]:
                (res["stop"] if o["verdict"].startswith("stop") else res["warn"]).append("%s: %s, %s (V %s, closest %s\", error %s\")" % (
                    sv, o["name"], o["verdict"][6:] if o["verdict"].startswith("stop") else o["verdict"][6:], o["V"], o["closest_arcsec"], o["err_arcsec"]))
            if not k["skybot_found_target"]:   # the known-object list cannot be trusted to have set the target aside (audit 4, M2)
                res["failed"].append("%s: SkyBoT does not list the target itself in the cone" % sv)
        except Exception as e:  # noqa
            res["failed"].append("%s known objects: %s" % (sv, str(e)[:200]))
    # the designation must name the object the Horizons command finds, or the MPC, Sentry and NEOCC are asked about
    # another object than the one measured (audit 4, M3)
    targets = sorted(set(n for n in names[1:] if n))
    try:
        pc.require_target_names(desig, cmd, targets)
    except Exception as e:  # noqa
        res["failed"].append("names: %s" % str(e)[:200])
    # the MPC and Sentry are asked by the object's number, or its designation, as Horizons names it (follow-up check,
    # finding 6: a bare name may not be resolved, and "not found" would then read as not listed)
    qid = desig
    if len(targets) == 1:
        perm_, prov_, _ = mpc_report.object_ids(targets[0])
        qid = perm_ if perm_ and perm_.isdigit() else (prov_ or desig)
    res["asked_as"] = qid
    try:
        early, n = early_observations(qid)
        res["mpc_observations"] = n
        res["mpc_before_%d" % EARLY_YEAR] = early
        if early:
            res["stop"].append("the MPC already has %d observation(s) before %d: %s" % (len(early), EARLY_YEAR, ", ".join("%s %s" % e for e in early[:6])))
    except Exception as e:  # noqa
        res["failed"].append("MPC observations: %s" % str(e)[:200])
    aliases = object_aliases(names)
    try:
        on, txt = sentry_listed(qid, aliases)
        res["sentry"] = txt
        if on:
            res["stop"].append("on JPL's Sentry list: decide before any search")
    except Exception as e:  # noqa
        res["failed"].append("Sentry: %s" % str(e)[:200])
    try:
        on, listed = neocc_listed(aliases)
        res["neocc"] = listed
        if on:
            res["stop"].append("on ESA's NEOCC risk list (%s): decide before any search" % ", ".join(listed))
    except Exception as e:  # noqa
        res["failed"].append("NEOCC: %s" % str(e)[:200])
    res["verdict"] = "stop" if res["stop"] else ("failed" if res["failed"] else "clear")
    with open(os.path.join(out, "precheck.json"), "w") as f:
        json.dump(pc.json_clean(res), f, indent=1)
    lines = ["%s: %s (tool %s, %s UTC)" % (desig, res["verdict"].upper(), pc.VERSION, res["checked_utc"])]
    lines += ["  stop: " + s for s in res["stop"]] + ["  warning: " + s for s in res["warn"]] + ["  check failed: " + s for s in res["failed"]]
    lines.append("  asked as %s: MPC %s observation(s), %d before %d; Sentry: %s; NEOCC: %s" % (
        res.get("asked_as"), res.get("mpc_observations", "?"), len(res.get("mpc_before_%d" % EARLY_YEAR) or []), EARLY_YEAR,
        res.get("sentry", "no answer"), ", ".join(res["neocc"]) if res.get("neocc") else ("not listed" if "neocc" in res else "no answer")))
    for sv, p in res["plates"].items():
        lines.append("  %s %s mid %s: search circle %s\", trail %s\", %d known object(s) listed (SkyBoT: %d in the cone, %d of them only in the wide answer)" % (
            sv, p["plate"], p["mid"], p["search_radius_arcsec"], p["trail_arcsec"], len(p["objects"]), p["skybot_entries"], p["skybot_wide_only"]))
    open(os.path.join(out, "precheck.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def self_test():
    """the known-object rule on a synthetic plate: an object on the trail, one crossing the search circle, one too faint,
    one too uncertain to place, one far away"""
    mid = dict(ra=150.0, dec=10.0, dra=100.0, ddec=0.0, V=17.0, smaa=1.0, target="99999 Testobj (1999 XX1)")
    eph = [dict(mid, ra=150.0 + (f - 0.5) * 50.0 / 60.0 * 100.0 / 3600.0 / math.cos(math.radians(10.0))) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    info = dict(site="675", mid=dt.datetime(1955, 1, 1, 8, 0), exp_min=50.0)

    asked = []

    def fake(site, jd, ra, dec, radius):
        asked.append(radius)
        k = lambda name, xi, eta, V, err, dra=20.0, ddec=5.0, num="": dict(num=num, name=name, label=name, xi=xi, eta=eta, V=V, err=err, cls="MB", dra=dra, ddec=ddec)  # noqa: E731
        own = [k("Testobj", 0.0, 0.0, 17.0, 0.1, 100.0, 0.0, num="99999"), k("on the trail", 30.0, 8.0, 18.0, 1.0), k("in the circle", 10.0, 45.0, 19.0, 1.0),
               k("too faint", 5.0, 3.0, 22.5, 1.0), k("uncertain", -20.0, 400.0, 18.0, 5000.0), k("error unknown", 50.0, -300.0, 18.0, float("nan")), k("far", 0.0, 400.0, 15.0, 1.0)]
        if radius < tr.SKYBOT_WIDE_ARCSEC:
            return own
        # SkyBoT's wide answer (dev6, dev7): one object only it lists on the trail, one 30" off the trail that is within
        # reach only with the wide answer's least error (15" + 3 x 12"), and one outside the cone
        return own + [k("wide, on the trail", -10.0, 2.0, 18.0, 1.0), k("wide, 30\" off", 0.0, 32.0, 18.0, 1.0, 0.0, 0.0), k("wide, outside", 0.0, -900.0, 15.0, 1.0)]
    saved = pc.known_objects
    try:
        pc.known_objects = fake
        got = {o["name"]: o["verdict"][:4] for o in known_on_plate(info, eph)["objects"]}
    finally:
        pc.known_objects = saved
    # an object too uncertain to rule out stops (audit 4, m2), and an unknown error counts as a large one
    want = {"on the trail": "stop", "in the circle": "warn", "uncertain": "stop", "error unknown": "stop", "wide, on the trail": "stop", "wide, 30\" off": "stop"}
    results = []

    def check(cond, what):
        results.append(bool(cond))
        print("  %s %s" % ("ok  " if cond else "FAIL", what))
    check(got == want and len(asked) == 2 and asked[1] == tr.SKYBOT_WIDE_ARCSEC > asked[0], "known objects: %s (SkyBoT asked with cones of %s)" % (got, asked))

    # every empty, partial or unexpected answer is a failed check, never "no early positions" or "not listed" (audit 4, M2)
    g = globals()
    saved_post, saved_get = g["post_json"], g["get_text"]
    obs = "     K82T00A  C1954 09 03.38056 23 59 23.33 -09 09 09.9          17.9 V      675\n" \
          "     K82T00A  C1982 10 13.10000 01 00 00.00 +01 00 00.0          15.0 V      675\n"

    def raises(f, *args_):
        try:
            f(*args_); return False
        except Exception:  # noqa
            return True
    try:
        mpc_bad = [{}, [], [{"OBS80": ""}], [{"OBS80": None}], {"error": "server"}, [{"ADES": "x"}], [{"OBS80": "short line\n"}],
                   [{"OBS80": "The requested object could not be found in the database; please check the designation given.\n"}],
                   [{"OBS80": obs + "     K82T00A  C1954 09 03.38056 23 59 23.33 -09 09 09.9          17.9 V         \n"}]]
        n_bad = 0
        for ans in mpc_bad:
            g["post_json"] = lambda url, payload, a_=ans: a_
            n_bad += raises(early_observations, "4197")
        g["post_json"] = lambda url, payload: [{"OBS80": obs}]
        early, n = early_observations("4197")
        check(n_bad == len(mpc_bad) and len(early) == 1 and early[0][1] == "675",
              "MPC: %d of %d empty or odd answers fail; a real answer gives the 1954 position (%s)" % (n_bad, len(mpc_bad), early))
        # radar lines (an "R" line in its own layout and its "r" second line) are passed over, not read as odd
        radar = ("     K82T00A  R2001 07 05 12:34:56 R  12345678.90123   0.20 2380         253 JPLRS\n"
                 "     K82T00A  r2001 07 05 12:34:56 C             0.250                     253 JPLRS\n")
        radar = "".join(l_.ljust(80) + "\n" for l_ in radar.splitlines())
        g["post_json"] = lambda url, payload: [{"OBS80": obs + radar}]
        early_r, n_r = early_observations("4197")
        check(early_r == early and n_r == n, "MPC: an answer with radar lines reads as without them (%s, %d)" % (early_r, n_r))
        sn = {}
        own_names = object_aliases(["4197", "4197 Morpheus (1982 TA)"])
        for key, ans in (("not found", {"error": "specified object not found"}), ("removed", {"error": "specified object removed", "removed": "2021"}),
                         ("removed as its own", {"error": "specified object removed as 1982 TA", "removed": "2012-02-21 08:53:52"}),
                         ("removed as another", {"error": "specified object removed as 2012 DN", "removed": "2012-02-21 08:53:52"}),
                         ("removed as nothing", {"error": "specified object removed as ", "removed": "2012"}),
                         ("removed as 1982 T", {"error": "specified object removed as 1982 T", "removed": "2012"}),
                         ("removed as 1982 TA1", {"error": "specified object removed as 1982 TA1", "removed": "2012"}),
                         ("removed as 419", {"error": "specified object removed as 419", "removed": "2012"}),
                         ("other error", {"error": "invalid designation: not found in the database"}), ("no summary", {"data": []}),
                         ("listed", {"summary": {"ps_max": "-2.1"}, "data": [{}]})):
            g["get_text"] = lambda url, a_=ans: json.dumps(a_)
            try:
                sn[key] = sentry_listed("4197", own_names)[0]
            except Exception:  # noqa
                sn[key] = "failed"
        check(sn == {"not found": False, "removed": False, "removed as its own": False, "removed as another": "failed", "removed as nothing": "failed",
                     "removed as 1982 T": "failed", "removed as 1982 TA1": "failed", "removed as 419": "failed",
                     "other error": "failed", "no summary": "failed", "listed": True},
              "Sentry: only its own 'not found', 'removed' and 'removed as' one of the object's names count as not listed (%s)" % sn)
        head = "Last Update: 2026-11-17\nNum/des.           Name       |   m  |\n"
        nc = {}
        for key, txt in (("header only", head), ("no header", "<html>error</html>"),
                         ("full, not listed", head + "".join("2008JL%d                       |   30 |\n" % i for i in range(2000))),
                         ("full, listed", head + "".join("2008JL%d                       |   30 |\n" % i for i in range(1999)) + "443104               2013XK22   |   12 |\n")):
            g["get_text"] = lambda url, t_=txt: t_
            try:
                nc[key] = neocc_listed(["2013 XK22", "443104"])[0]
            except Exception:  # noqa
                nc[key] = "failed"
        check(nc == {"header only": "failed", "no header": "failed", "full, not listed": False, "full, listed": True},
              "NEOCC: a list of fewer than %d rows fails; the full list is read (%s)" % (NEOCC_MIN_ROWS, nc))
    finally:
        g["post_json"], g["get_text"] = saved_post, saved_get
    # the designation must name the object the Horizons command finds (audit 4, M3)
    nm = []
    for d_, t_ in (("4197", ["4197 Morpheus (1982 TA)", "4197 Morpheus (1982 TA)"]), ("4197", ["8013 Gordonmoore (1990 KK)"]),
                   ("4197", ["", ""]), ("4197", ["4197 Morpheus (1982 TA)", "8013 Gordonmoore (1990 KK)"])):
        nm.append(not raises(pc.require_target_names, d_, "x;", t_))
    check(nm == [True, False, False, False], "names: the designation must be the Horizons target's, which must be given and agree (%s)" % nm)
    ok = all(results)
    print("PRECHECK SELF-TEST %s" % ("PASSED" if ok else "FAILED"))
    return ok


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--self-test"]:
        sys.exit(0 if self_test() else 1)
    if len(a) == 5:
        try:
            r = run(a[0], a[1], float(a[2]), float(a[3]), a[4])
        except pc.TableError as e:
            sys.exit("STOPPED: %s" % e)
        sys.exit(2 if r["verdict"] == "stop" else (1 if r["verdict"] == "failed" else 0))
    print(__doc__)
    sys.exit(1)   # a usage error is not "clear" (0)
