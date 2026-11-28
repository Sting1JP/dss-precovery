"""trail_report.py - the MPC report (ADES PSV) for a trail-mode result, written by the star mode's writer
(mpc_report.py, 1.2.0's, with 1.3.0's pair rule and number formats). Only a night with a reportable red and blue pair
is written (require_pair).

usage: python3 tools/trail_report.py <run folder> <settings.json> <out.psv> [--sample]
       python3 tools/trail_report.py --self-test

A report is written only when the run folder holds a precheck.json (tools/precheck.py) with the verdict "clear", for
the same designation and Horizons command as the run, made by this version of the tool. With --sample, for a file to
show the format (an object the MPC already holds, which precheck stops), that requirement is waived, and the output
file's name must contain "sample".

The trail mode's results are mapped to the writer's keys: the mid-exposure position (ra, dec) and its errors without
the plate clock (rms_ra, rms_dec, rms_corr), the trail magnitude (band, band_mag, rms_mag), and the plate's clock
(clock_sigma_min, clock_min, clock_source, clock_from_partner from plate_info). The comment lines describe the trail
method; the writer's own lines describe star images and are not used."""
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mpc_report  # noqa: E402
import precovery as pc  # noqa: E402

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def plate_rows(folder):
    """the writer's rows for the plates of one run folder, with each plate's header read again for its clock. The
    results must come from this version of the tool, and each plate's mid-exposure must be the one plate_info gives
    now; otherwise nothing is written."""
    from astropy.io import fits
    res = json.load(open(os.path.join(folder, "results.json")))
    if res.get("tool_version") != pc.VERSION:
        raise ValueError("results.json was made by %s, not by this tool (%s): measure again" % (res.get("tool_version"), pc.VERSION))
    if res.get("rules") != pc.RULES:
        raise ValueError("results.json was made under other reporting rules (%s; this tool: %s): measure again" % (res.get("rules"), pc.RULES))
    rows = []
    for sv, p in res["plates"].items():
        h = fits.getheader(os.path.join(folder, "%s_header.fits" % sv))
        info = pc.plate_info(h)
        if p.get("status") == "ok" and str(p.get("mid"))[:19] != info["mid"].isoformat()[:19]:
            raise ValueError("%s: mid-exposure %s in results.json, %s from the header now" % (sv, p.get("mid"), info["mid"].isoformat()))
        region = str(p.get("plate", ""))[:5]
        rows.append(dict(status=p.get("status"), reportable=p.get("reportable") is True, plate=p.get("plate"), label=p.get("label"),
                         region=region, emulsion="103aE" if region.startswith("XE") else "103aO", exp_min=p.get("exp_min"),
                         mid=str(p.get("mid")), mpc=info["mpc"], best_ra=p.get("ra"), best_dec=p.get("dec"),
                         best_sig_ra=p.get("rms_ra"), best_sig_dec=p.get("rms_dec"), best_rms_corr=p.get("rms_corr"),
                         best_band=p.get("band"), best_band_mag=p.get("band_mag"), best_rms_mag=p.get("rms_mag"),
                         clock_sigma_min=info.get("clock_sigma_min"), clock_min=info.get("clock_min"),
                         clock_source=info.get("clock_source"), clock_from_partner=info.get("clock_from_partner"),
                         date_source=p.get("time_note", "")))
    return res, rows


def night_text(rows):
    """'1954 Sep 2/3': the local (Pacific) night of the plates"""
    t = dt.datetime.fromisoformat(rows[0]["mid"][:19]) - dt.timedelta(hours=8)
    if t.hour < 12:
        t -= dt.timedelta(days=1)
    n = t + dt.timedelta(days=1)
    if n.month == t.month:
        return "%d %s %d/%d" % (t.year, MONTHS[t.month - 1], t.day, n.day)
    if n.year == t.year:
        return "%d %s %d/%s %d" % (t.year, MONTHS[t.month - 1], t.day, MONTHS[n.month - 1], n.day)
    return "%d %s %d/%d %s %d" % (t.year, MONTHS[t.month - 1], t.day, n.year, MONTHS[n.month - 1], n.day)


def trail_comments(rows, display):
    """the method lines for a trail pair (each 93 characters or fewer before wrapping)"""
    labels = " and ".join(r["label"] for r in rows)
    regions = " and ".join(r["region"] for r in rows)
    text = ["Precovery of %s on POSS-I plates %s, night of %s." % (display, labels, night_text(rows)),
            "Measured on Digitized Sky Survey scans (STScI), DSS plates %s." % regions,
            "Trailed images: each trail fitted as the stars' profile drawn along the predicted motion, jointly with "
            "nearby stars; the position is the trail's mid-exposure point.",
            "Each plate refit to Gaia DR3 stars propagated to the plate epoch with proper motions."]
    text += pc.poss1_time_lines(rows)   # the date's sources, and each plate's clock and rounding
    corr = any(isinstance(r.get("best_rms_corr"), (int, float)) for r in rows)
    text.append("rmsRA (RA*cos Dec)%s from the plate solution, artificial trails placed on the plate and the trail's "
                "path; rmsTime from the plate clock." % (", rmsDec and rmsCorr" if corr else " and rmsDec"))
    with_mag = [r for r in rows if mpc_report.row_has_mag(r)]
    if with_mag:
        bands = " and ".join("%s (%s)" % ("Cousins R" if r["region"].startswith("XE") else "Johnson B", r["label"]) for r in with_mag)
        text.append("mag: the trail's ridge calibrated as a star's fitted peak (on isolated Gaia DR3 stars of similar "
                    "peak on the same plate), plus the light the trail spreads along its length; G and BP-RP converted "
                    "to %s (Gaia DR3 documentation); no color term." % bands)
    out = []
    for t in text:
        out += mpc_report._wrap(t)
    return out


class PrecheckMissing(ValueError):
    pass


SAMPLE_LINE = "SAMPLE to show the format; not for submission."


def sample_comments(comments):
    """a sample says so in its own text, in its first comment line (follow-up check, finding 5)"""
    return [SAMPLE_LINE] + list(comments) if comments is not None else None


def require_precheck(folder, res):
    """a "clear" precheck.json for the run's designation and Horizons command, from this version (audit 4, M3)"""
    pf = os.path.join(folder, "precheck.json")
    if not os.path.exists(pf):
        raise PrecheckMissing("no precheck.json in %s: run tools/precheck.py first" % folder)
    pr = json.load(open(pf))
    why = [w for w, bad in (("its verdict is %r, not 'clear'" % pr.get("verdict"), pr.get("verdict") != "clear"),
                            ("it is for %r, the run for %r" % (pr.get("designation"), res.get("designation")), pr.get("designation") != res.get("designation")),
                            ("its Horizons command is %r, the run's %r" % (pr.get("horizons_command"), res.get("horizons_command")),
                             pr.get("horizons_command") != res.get("horizons_command")),
                            ("it was made by %s, this is %s" % (pr.get("tool_version"), pc.VERSION), pr.get("tool_version") != pc.VERSION),
                            ("it was made under other reporting rules (%s; this tool: %s)" % (pr.get("rules"), pc.RULES),
                             pr.get("rules") != pc.RULES)) if bad]
    for sv, p in res.get("plates", {}).items():     # the same plates and mid-exposures (follow-up check, finding 4)
        q = (pr.get("plates") or {}).get(sv) or {}
        if q.get("plate") != p.get("plate") or str(q.get("mid"))[:19] != str(p.get("mid"))[:19]:
            why.append("its %s plate is %s at %s, the run's %s at %s" % (sv, q.get("plate"), str(q.get("mid"))[:19], p.get("plate"), str(p.get("mid"))[:19]))
    if why:
        raise PrecheckMissing("precheck.json does not allow a report: " + "; ".join(why))


def write(folder, settings_path, out_path, sample=False):
    if sample and "sample" not in os.path.basename(out_path).lower():
        raise PrecheckMissing("with --sample the output file's name must contain 'sample'")
    res, rows = plate_rows(folder)
    if not sample:
        require_precheck(folder, res)
    name = res["plates"]["poss1_red"].get("target") or res["plates"]["poss1_blue"].get("target") or res["designation"]
    perm, prov, display = mpc_report.object_ids(name)
    keep, _ = mpc_report.select_rows(rows, require_pair=True)
    comments = trail_comments(keep, display) if keep else None
    if sample:
        comments = sample_comments(comments)
    settings = mpc_report.read_settings(settings_path)
    return mpc_report.write_report(rows, name, settings, pc.VERSION, out_path, require_pair=True, comments=comments)


def self_test():
    """the report gate (offline): a precheck allows a report only for the run's object, command, version and plates;
    a sample needs 'sample' in the file's name and says so in its first comment line (dev5 check, minor)"""
    import tempfile
    results = []

    def check(cond, what):
        results.append(bool(cond))
        print("  %s %s" % ("ok  " if cond else "FAIL", what))
    res = dict(designation="4197", horizons_command="4197;",
               plates=dict(poss1_red=dict(plate="XE001_ABCD", mid="1954-09-03T09:00:12.000"),
                           poss1_blue=dict(plate="XO001_EFGH", mid="1954-09-03T09:40:00.000")))
    good = dict(verdict="clear", designation="4197", horizons_command="4197;", tool_version=pc.VERSION, rules=pc.RULES,
                plates={sv: dict(plate=p["plate"], mid=p["mid"]) for sv, p in res["plates"].items()})

    def other_plate(d, sv, key, val):
        d = json.loads(json.dumps(d)); d["plates"][sv][key] = val; return d
    cases = [("its verdict", dict(good, verdict="stop")), ("it is for", dict(good, designation="8013")),
             ("its Horizons command", dict(good, horizons_command="8013;")), ("it was made by", dict(good, tool_version="1.3.0.dev9")),
             ("it was made under other reporting rules", {k_: v_ for k_, v_ in good.items() if k_ != "rules"}),
             ("it was made under other reporting rules", dict(good, rules="2026-11-21")),
             ("its poss1_red plate", other_plate(good, "poss1_red", "plate", "XE002_ABCD")),
             ("its poss1_blue plate", other_plate(good, "poss1_blue", "mid", "1954-09-04T09:40:00.000"))]
    with tempfile.TemporaryDirectory() as td:
        pf = os.path.join(td, "precheck.json")
        missing = False
        try:
            require_precheck(td, res)
        except PrecheckMissing as e:
            missing = "no precheck.json" in str(e)
        json.dump(good, open(pf, "w"))
        try:
            require_precheck(td, res); passed = True
        except PrecheckMissing:
            passed = False
        refused = []
        for word, pr in cases:
            json.dump(pr, open(pf, "w"))
            try:
                require_precheck(td, res); refused.append(False)
            except PrecheckMissing as e:
                refused.append(word in str(e))
        rf = os.path.join(td, "results.json"); said = []
        for word, rj in (("was made by 1.3.0.dev9", dict(tool_version="1.3.0.dev9", rules=pc.RULES, plates={})),
                         ("under other reporting rules (None", dict(tool_version=pc.VERSION, plates={})),
                         ("under other reporting rules (2026-11-21", dict(tool_version=pc.VERSION, rules="2026-11-21", plates={}))):
            json.dump(rj, open(rf, "w"))
            try:
                plate_rows(td); said.append(False)
            except ValueError as e:
                said.append(word in str(e) and "measure again" in str(e))
        json.dump(dict(tool_version=pc.VERSION, rules=pc.RULES, plates={}), open(rf, "w"))
        check(all(said) and len(said) == 3 and plate_rows(td)[1] == [],
              "results of another build or of other reporting rules are refused, this tool's are read (%s)" % said)
        os.remove(rf)
        # the command line: a refusal is a plain line and exit 1, not a traceback
        import subprocess
        cl_ = []
        for what_, rj_ in (("other rules", dict(tool_version=pc.VERSION, rules="2026-11-21", plates={})), ("no results.json", None)):
            d_ = os.path.join(td, "cl_" + what_.replace(" ", "_")); os.makedirs(d_)
            if rj_ is not None:
                json.dump(rj_, open(os.path.join(d_, "results.json"), "w"))
            p_ = subprocess.run([sys.executable, os.path.abspath(__file__), d_, os.path.join(td, "settings.json"), os.path.join(d_, "r.psv")],
                                capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            cl_.append((p_.returncode, p_.stdout.startswith("no report: "), "Traceback" in p_.stderr))
        check(cl_ == [(1, True, False)] * 2, "the command line refuses with \"no report: ...\" and exit 1, not a traceback (%s)" % cl_)
        check(missing and passed and all(refused), "the report gate: no precheck, the run's own precheck, and %d of %d other "
              "prechecks refused for the right reason" % (sum(refused), len(cases)))
        named = False
        try:
            write(td, os.path.join(td, "settings.json"), os.path.join(td, "report.psv"), sample=True)
        except PrecheckMissing as e:
            named = "must contain 'sample'" in str(e)
    sc = sample_comments(["first line"])
    check(named and sc == [SAMPLE_LINE, "first line"] and sample_comments(None) is None,
          "a sample: the file's name must say so, and so does its first comment line")
    ok = all(results)
    print("TRAIL REPORT SELF-TEST %s (%d checks)" % ("PASSED" if ok else "FAILED", len(results)))
    return ok


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        sys.exit(0 if self_test() else 1)
    args = [a for a in sys.argv[1:] if a != "--sample"]
    if len(args) != 3:
        print(__doc__); sys.exit(2)
    try:
        r = write(*args, sample="--sample" in sys.argv[1:])
    except PrecheckMissing as e:
        print("no report: %s" % e); sys.exit(1)
    except (ValueError, pc.TableError, OSError) as e:   # another build or other rules, a changed plate time, a damaged table, a missing file
        print("no report: %s" % e); sys.exit(1)
    print(json.dumps(r, indent=1, default=str))
    sys.exit(0 if r.get("path") else 1)
