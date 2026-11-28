# dss-precovery

This tool looks for a known Solar System object on old photographic plates and measures where it was. It works on the Digitized Sky Survey (DSS) scans of the 1950s Palomar plates (POSS-I) and of the later UK Schmidt plates. It has two modes:

- the star mode, for slow-moving objects such as trans-Neptunian objects, whose images look like stars;
- the trail mode (from version 1.3.0), for near-Earth asteroids, whose images on the POSS-I plates are trails. It is described in its own section below.

In the star mode, for each object it:

- finds the plates that were taken while the object was on them (the DSS serves one plate per survey at each position, so where plates overlap, only that one is searched);
- refits each plate's astrometry to Gaia DR3 stars, moved to the date of the plate;
- searches the area where JPL Horizons predicts the object, given its uncertainty;
- rejects stars, plate flaws, known asteroids and comets, and anything that also shows on plates from other dates (POSS-II plates included);
- fits close neighbors together with the candidate, and writes the positions, their errors and a picture of each plate;
- on POSS-I plates, measures each candidate's magnitude (Cousins R on red plates, Johnson B on blue ones), calibrated on Gaia DR3 stars;
- on request, writes the report file for the Minor Planet Center (ADES PSV) with the positions marked reportable.

The star mode is `tools/precovery.py`, with `tools/magnitudes.py` and `tools/mpc_report.py` beside it. The trail mode is `tools/trails.py`, with `tools/trailfit.py`, `tools/precheck.py` and `tools/trail_report.py`.

## Install

You need Python 3.9 or newer.

```
python3 -m pip install -r requirements.txt
```

To have the report file checked against the Minor Planet Center's schema, also install the IAU's ADES tools (optional):

```
python3 -m pip install iau-ades
```

Tested with Python 3.9 (numpy 1.26.4, scipy 1.13.1, astropy 6.0.1, Pillow 11.3.0) and Python 3.13 (numpy 2.5.3, scipy 1.18.1, astropy 8.0.2, Pillow 12.3.0), with iau-ades 0.1.3.

## Use

To check the install, run the self-test. It uses synthetic plates and needs no internet:

```
python3 tools/precovery.py --self-test
```

The trail mode has its own: `python3 tools/trails.py --self-test` (about 15 minutes), `python3 tools/trailfit.py --self-test`, `python3 tools/precheck.py --self-test` and `python3 tools/trail_report.py --self-test`.

Then run a search, for example Quaoar on the 1950s Palomar plates:

```
python3 tools/precovery.py quaoar_1954
```

This reads `targets/precovery/quaoar_1954.json` and writes everything to `output/precovery/quaoar_1954/`. The measurements are in `results.csv` and `results.json`, with a picture of each plate in `pictures/`. A search takes from a few minutes to an hour, mostly waiting for the archives. You can also run the steps one at a time with `--plan`, `--fetch` and `--measure`.

If the DSS archive or JPL Horizons fails while plates are being found or downloaded, the tool stops and says so, rather than carry on with plates missing; run the same command again later (downloads are kept). It also stops if the object JPL Horizons finds does not go by the names in the subject. A plate whose Gaia or SkyBoT query fails is not measured, or not marked reportable, and `results.csv` says why.

To search for any other object, give its number, provisional designation or name, and the years:

```
python3 tools/precovery.py --object 50000 --years 1950 1958
python3 tools/precovery.py --object "2026 ED138" --years 1950 1958 --surveys poss1_red poss1_blue
```

Without `--surveys`, every DSS survey is searched. The search box is 1.5 times the 3-sigma uncertainty plus 3", and at least 60" (see the keys below). The results go to `output/precovery/<object>_<first year>-<last year>/`, with the settings in a file of the same name, for example `2026_ED138_1950-1958.json`. To run it again, give that file instead of a subject name.

The tool needs access to archive.stsci.edu (DSS), ssd.jpl.nasa.gov (JPL Horizons), gea.esac.esa.int (Gaia) and ssp.imcce.fr (SkyBoT). When ESA's Gaia archive does not answer with the table, as during its maintenance, the same query goes to the copy of Gaia DR3 at gaia.ari.uni-heidelberg.de (Astronomisches Rechen-Institut, Heidelberg), which is then asked first until it fails in turn, and `results.json` says under `gaia_answers` how many catalogs each server gave in that run (catalogs that the run folder already holds from an earlier run are used again and not counted). An answer with a row of too few fields (one cut short) or an error line is not used; a CSV answer has no end mark, so one cut exactly at the end of a row, or inside its last field, can't be told from a whole one. Each catalog fetched is put in Gaia source order, so both servers give the same one. The trail mode's `precheck.py` also needs data.minorplanetcenter.net, ssd-api.jpl.nasa.gov (Sentry) and neo.ssa.esa.int (NEOCC). The star mode stops if less than 2 GB of disk space is free. The three tables in `targets/precovery/` are checked against the ones this version ships; a table that is missing, cut short or changed stops the run.

For more control, copy a subject file in `targets/precovery/` (or the file written by `--object`) and edit it:

| Key | What it sets |
|---|---|
| `designation` | the object's name in the outputs |
| `names` | the object's number, name or designation, for finding it in SkyBoT's list of known objects; each must be one that JPL Horizons gives for the object (the tool stops otherwise), and the tool adds the others Horizons gives |
| `horizons_command` | the JPL Horizons command: `50000;` for a numbered object, `DES=<designation>;` for an unnumbered one |
| `years` | the first and last year to search |
| `surveys` | the DSS surveys: `poss1_red`, `poss1_blue`, `phase2_gsc1`, `poss2ukstu_red`, `poss2ukstu_blue`, `poss2ukstu_ir`, `quickv` |
| `survey_years` | optional, the first and last year for each survey |
| `comparison_surveys` | optional, the surveys whose other-date plates are used to reject fixed sources (default: all of them) |
| `box_factor`, `min_box_arcsec` | the half-width of the search box in RA and in Dec: `box_factor` times the 3-sigma uncertainty plus 3", but at least `min_box_arcsec` |
| `cutout_arcmin` | the smallest cutout to download |

A subject file with a setting the tool does not know (a misspelled one, for example) or with a `box_factor` under 1 is refused.

## Reading the results

For each plate, `result` says whether there is one candidate within 3 sigma of the prediction, several, or none. A position is marked `reportable` only on POSS-I plates, and only when:

- there is exactly one candidate within 3 sigma;
- the plate's date and clock are established: the date from Hill's table, checked against the Palomar log row of the exposure (tied by field center, start and exposure; a blue plate by its field, its plate number and a start within 3 hours of the red plate's), or from that log row alone; and the header's hour angle agrees with the start. A plate in Hill's table that no log row confirms is not reportable, unless Hill timed it from asteroid trails on it and a log row of its field has its plate number and its exposure: then only the start differs from the log's, and Hill's plate time from the trails is the check. A header without an hour angle is not reportable, and neither is one whose EPOCH disagrees with its DATE-OBS, whose plate number differs from the date table's, or whose exposure is under 10 min (red) or 5 min (blue), which may be a slipped decimal;
- a plate from another date in the plate's own band (red for a red plate, blue for a blue one, read from the header's emulsion, or for a POSS-I plate without one from its field) shows the candidate absent (a plate that could not test its place, because the place is off its cutout or blank there, the plate is too shallow, or a neighbor stands there, does not count; a plate of another band does not either, since a very red or very blue fixed source reads "absent" on a plate of the other color), and no plate of another date, in any band, shows a source beside the candidate's place (about 1.5-3" away);
- the whole search box was on the cutout, and it is not smaller than 3 sigma of the candidate, and the cutout has no blank area (padding or a dead patch);
- the known-object check worked, and found nothing that could be confused with the candidate (below);
- the plate solution uses 25 stars or more, and was not made with the crowded-field rule (see the trail mode).

Positions on later plates are never marked reportable. Plates of other dates are used only to look for fixed sources, which needs arcseconds, not tenths, and are not held to the 25-star rule. Each plate's `flag` says why it is not reportable.

A source beside the candidate's place is caught only out to about 3". A source that a plate of another date shows 1.5-6" from the place, at least half as bright as the candidate would be there, and that the POSS-I plate does not show, is listed in `near_sources` (and the first three named in `best_note`) for a check by hand. It does not hold the plate back. It is how a fixed source that moved more than 3" between the 1950s and the later plates without a Gaia proper motion (about 90 mas/yr or more) would show; the tool cannot rule one out by itself.

## Magnitudes

On POSS-I plates each candidate gets a magnitude: Cousins R (ADES band `Rc`) on the red plates, Johnson B (`Bj`) on the blue ones. Other plates get none.

- The instrumental magnitude is -2.5 log10 of the fitted peak of a Gaussian with the stars' width, from the same fit as the position (the joint fit when a neighbor blends with the image).
- The calibration stars are Gaia DR3 stars matched within 1.5", with a proper motion and a BP-RP color, and with no other Gaia source (of any brightness) or detection within 10".
- Their R and B magnitudes come from Gaia G and BP-RP, with the relations of the Gaia DR3 documentation (below). Stars outside a relation's color range are not used.
- The calibration is a straight line, catalog magnitude against instrumental magnitude, fitted to the stars within 1 mag of the candidate. There is no color term.
- The uncertainty combines the calibration's scatter, the candidate's own noise (from fitted peaks at empty places of the plate) and, for a blended image, half the change between the joint and the one-source fit. In the report file it is rounded up to 0.1 mag.
- There is no magnitude when fewer than 8 calibration stars lie within 1 mag of the candidate, or when the object moved more than half a star width (FWHM) during the exposure: a peak fitted to a trailed image comes out too faint. `results.json` gives the reason (`mag_note`). The trail mode measures trails differently (below).

`results.csv` gives them as `best_band`, `best_band_mag` and `best_rms_mag`; `results.json` also has the calibration's details for every candidate. The older `best_mag` is a rough Gaia G-scale estimate, kept for the known-object check.

## The report file for the Minor Planet Center

With `--ades SETTINGS.json`, the tool writes `report_<subject>.psv` in the output folder after measuring, for example:

```
python3 tools/precovery.py quaoar_1954 --ades my_settings.json
```

- The run exits 0 whether or not a report is written; the log says which: "-> report_...psv", "-> no report: ...", or "-> REPORT FAILED VALIDATION ... do not submit it" followed by the validator's text.
- The settings file gives the names for the file's header: the submitter, the measurers and the telescope. Copy `ades_settings.example.json` and fill it in. The tool refuses a settings file that still has the example's placeholder name, an email address, a `prog` key, or line breaks or `|` in a name.
- Only positions marked reportable go in, and only on nights (Palomar local time) with at least two of them, normally the red and blue plates of one night. A single position is held back and listed. A night whose positions disagree with each other by more than 3 times their combined errors (with each plate's clock uncertainty times the object's rate along RA or Dec), after the predicted motion is taken out, is held back whole.
- Each row gives the mid-exposure time, the position and its errors, the magnitude and band, the clock's uncertainty as `rmsTime`, Gaia DR3 as the astrometric and photometric catalog, mode `PHO`, and the plate in the remarks.
- The start is read as hours and hundredths. Each plate keeps its own clock: a red plate with Hill's per-plate correction takes it on the start as written; a red plate without one takes his survey median on the start rounded to the whole minute; a blue plate takes its written start rounded to the whole minute, with no correction (from version 1.3.0; before, it took its red partner's). `rmsTime` is the clock's uncertainty rounded up to 10 s: Hill's per-plate value, 0.6 min with the survey median, or 0.4 min on a blue plate. `rmsRA` and `rmsDec` leave the clock out.
- The file has no `prog` field: the Minor Planet Center applies program codes itself.
- If iau-ades is installed, the file is converted to XML and checked against the Minor Planet Center's submission schema. A file that fails is kept only as `report_<subject>.invalid.psv`, with the validator's reason printed. Measuring again removes an old report.

The tool sends nothing. Read the file before you submit it.

The known-object check asks SkyBoT for the asteroids and comets around the search box at the time of the plate, as seen from the plate's observatory (SkyBoT covers 1889 to 2060). It sets the target aside by its number, name or designation, then compares each source with each other object's path during the exposure:

- An asteroid whose position is known to 5" or better (or whose error SkyBoT doesn't give) rejects the sources within 10" of its path, or within 3 times its position error if that is larger. One predicted to be more than 2 magnitudes fainter than the source only adds a note.
- An asteroid whose position is uncertain by 5" to 200" rejects nothing. The sources within 3 times its error get a note, unless it is predicted to be more than 2 magnitudes fainter than them.
- An asteroid uncertain by more than 200" could be anywhere and is only listed.
- A comet rejects nothing, because comet positions and magnitudes this far back are not reliable: the sources within 60" of its path, or 3 times its error if that is larger, get a note.

The plate is not marked reportable if the candidate could be a known object whose place is too uncertain to rule it out (a comet, or an asteroid uncertain by 5" to 200"), if a source within 3 sigma of the prediction was rejected as a known object, or if SkyBoT does not list the target under its names but lists another object that fits the prediction in position and brightness (it may be the target under another name; it rejects nothing). `results.json` lists the objects (`known_objects`), and SkyBoT's position of the target itself (`skybot_target`), from SkyBoT's own orbit, to compare with the prediction.

## The trail mode: near-Earth asteroids

A near-Earth asteroid moves tens of arcseconds or more during a POSS-I exposure, so its image is a trail. The trail mode measures it on the red and blue POSS-I plates of one night, for example (4197) Morpheus in 1954:

```
python3 tools/precheck.py 4197 "4197;" 359.8475 -9.1530 output/trails/4197
python3 tools/trails.py --run 4197 "4197;" 359.8475 -9.1530 output/trails/4197
python3 tools/trails.py --score output/trails/4197
python3 tools/trail_report.py output/trails/4197 my_settings.json output/trails/4197/report.psv
```

For (4197) itself the precheck stops, because the MPC already holds positions of it from 1954; the lines show the order of the steps. Use a new folder for each object and night: a folder that holds the plates of another place (more than 3.5 degrees from the plate's center, east-west or north-south; for a plate centered beyond Dec 84.5, more than about 5 degrees in any direction) is refused.

The place given is roughly where the object was that night; it is used to find the plates. `precheck.py` reads only the two plates' headers and stops (exit 2, with the reason) if another known object could be what is measured or is too uncertain in position to rule out, if the MPC already holds positions of the object from before 1960, or if it is on JPL's Sentry list or ESA's NEOCC risk list (Sentry's answer that the object was "removed as" one of its own designations counts as not listed). For each plate, the precheck and `--run` ask SkyBoT twice, with the check's own cone and with one of 1 degree, and use the objects inside the cone from both answers: in small cones SkyBoT leaves out some near-Earth objects that it lists in wider ones. Even so, its list is not complete for near-Earth objects. It fails (exit 1) when it cannot tell: a service gives no answer, an empty one or one it does not recognize, SkyBoT does not list the target itself, or the designation is not a name of the object the Horizons command finds. `--run` measures both plates (with the same name check, and a check that the two plates are of one night), `--score` applies the test criteria and says whether the pair is reportable (exit 0: yes; 3: passes, not reportable; 1: fails), and `trail_report.py` writes the report file, only for a reportable red and blue pair, and only when the run folder holds a precheck with the verdict "clear" for the same designation and command, from the same version. The precheck must also be for the run's own plates and mid-exposures. With `--sample`, for a file that only shows the format, the precheck is not required, the file's name must contain "sample", and its first comment line says it is a sample.

- **Times:** as in the star mode (above): the start as hours and hundredths; a red plate with Hill's own clock, or the survey median on the rounded start; a blue plate's written start rounded to the whole minute, with no correction.
- **Fit:** each trail is fitted as the stars' profile drawn along the predicted motion, jointly with nearby catalog stars. Saturated stars and their halos are left out of the search and of every fit. The position is the trail's middle at mid-exposure.
- **Errors:** from artificial trails placed around the object on the same plate, and turned around any saturated or bright star beside the trail. `rmsRA`, `rmsDec` and `rmsCorr` leave the clock out; `rmsTime` carries it.
- **Tests:** the trail is found (S/N 4 or more, fit error at most 3.0" along and 1.0" across the motion); it lies within 3 sigma of JPL's place; its length, direction, width and brightness fit the prediction; plates of other dates show no fixed source at its place; and the red and blue positions agree with the motion between them.
- **Reportable:** only as a pair, and only when a red or blue plate of another date, deep enough to tell, tests at least 0.8 of the trail's place (pixels under catalog stars do not count as tested); no saturated star's halo lies within 4 star sigmas of the trail; neither end lies in a halo or off the cutout; the error from any star beside the trail could be estimated; the fit settled; the plate solution uses 25 stars or more (in both modes); a red or blue plate of another date can show a source on the trail as faint as the trail's ridge; the predicted path is close to straight (its mid-exposure place within 0.5" of the chord's middle); no other known object near the trail could be what was measured, and the known-object check worked; the trail is not blended with a fixed source seen on other dates; the names and the night check out (above); every plate of another date that the archive holds could be read and solved (a failed download is a reason: run it again; so is a plate that could not be solved, or only with the crowded-field rule); and the plate's date and clock are established as in the star mode. Each plate's `not_reportable_because` and `flag` give the reasons. `results.json` and `precheck.json` carry the date of the reporting rules they were made under (`rules`): the report is written only from files made under this tool's rules, and `--score` never calls a result made under other reporting rules reportable (exit 3). Measure a folder from an earlier build again.
- **Crowded fields:** near the galactic plane some Gaia source lies within 6" of nearly every star, so the usual rule (a reference star has no other Gaia source within 6") leaves too few stars. Then, and only then, a plate is solved counting as blends only neighbours brighter than the star's G + 2.5. A plate solved this way is never reportable and is not used as a plate of another date. Dense fields are also slow: hours per plate.
- **Faint trails:** for a trail whose peak is under S/N 8, the search is run again at 20 places 120-300" away, and the plate is not reportable if any of them has a peak as high within the trail's 3-sigma box, if fewer than 10 of the places fit on the cutout, or if the control could not run. Twenty places catch only gross cases: in a test at about 40,000 places with no asteroid, 11 faint noise peaks passed every check of a single plate. Before a pair with a peak under S/N 8 is reported, run the whole chain at 1,000 places or more on its own plates, with the field's real plates of other dates.
- **Magnitudes:** the scans record photographic density, not light, so the trail's fitted ridge is calibrated as a star's fitted peak is (the star mode's calibration), and the light the trail spreads along its length is added: m = m(ridge) + 2.5 log10(2 pi sigma^2 x the ridge of a trail of unit light). On 30 already-observed near-Earth asteroids (28 red and 30 blue plates) this showed no trend with trail length on red plates (-0.03 mag per doubling) and a small one on blue plates (+0.07); the magnitudes read about 0.25 mag brighter than predicted from JPL's V and typical asteroid colors, with a scatter of 0.2 mag, and are not corrected. A check on 158 plates found that neither the calibration's lack of a color term (worth at most 0.04 mag at an asteroid's color) nor trail length nor the objects' brightness accounts for this, so it more likely lies in the predictions. A faint trail with fewer than 8 calibration stars of similar peak gets no magnitude.

The trail mode was tested on nine near-Earth asteroids that already have 1950s positions in the MPC's database: six chosen in advance (used while the code was corrected) and three in a blind test, every position of those three within 2.2 sigma of JPL's. Against 17 of the MPC's 18 positions from the same plates, the median difference, without sign, is 1.4" along the motion and 0.6" across. Those test records are not part of this package.

Known limits of the trail mode:

- SkyBoT's list is not complete for near-Earth objects (above), and the precheck cannot rule out an object it does not list.
- The DSS serves one plate at each position, so a target whose planned plate is not the one served there is not measured.
- The crowded-field rule has not been tested on a known answer, and its accuracy has not been measured.
- Plates of other dates are not held to the 25-star rule, in either mode (above).
- Near S/N 4 the artificial trails use the fitted brightness, which noise pushes up, so the errors of the faintest trails that pass are somewhat too small.
- A flaw on one POSS-I plate at a trail's end is caught only when it is about as bright as the trail's ridge.
- rmsMag covers the calibration scatter, the trail's own noise and any blend. It has no term for the 0.2-0.25 mag offset from JPL's predictions (above), whose cause is not established.
- `trailfit.py`'s own `measure_plate`, kept from development, reuses its stored catalogs whatever the cutout's size; `trails.py` removes them when it fetches a cutout again.
- Plates of other dates are fetched 10' square, and the test needs the trail's whole shape inside them, so a trail longer than about 9' (on a 50-minute plate, faster than about 700"/h) is never reportable; the message then says too little of the trail was tested.
- Plates of other dates are stored in the run folder around the first candidate's place. A candidate set aside for one more than about 5' away, or another object run in the same folder, is then refused as not tested there; use a new folder.

## Known-answer tests

`known_answers/` gives the pass criteria and the results of three tests on objects whose old positions are well known: Quaoar on POSS-I plates, and Quaoar and Eris on UK Schmidt plates. To rerun one:

```
python3 tools/precovery.py eris_ukst
python3 tools/eval_known.py output/precovery/eris_ukst --ukst
```

## Files

- `tools/precovery.py`: the tool.
- `tools/magnitudes.py`: the magnitudes on POSS-I plates.
- `tools/mpc_report.py`: the report file for the Minor Planet Center.
- `tools/eval_known.py`: scores a known-answer run.
- `tools/trails.py`, `tools/trailfit.py`: the trail mode and its trail fit.
- `tools/precheck.py`: the checks before a trail-mode target is searched.
- `tools/trail_report.py`: the report file for a trail-mode pair.
- `ades_settings.example.json`: an example settings file for the report.
- `targets/precovery/quaoar_1954.json`, `quaoar_ukst.json`, `eris_ukst.json`: the subjects of the known-answer tests.
- `targets/precovery/poss1_red_dates_hill2026.csv`, `poss1_red_times_hill2026.csv`: D. Hill's POSS-I plate dates and clock corrections.
- `targets/precovery/palomar_log_vi25_hill2026.csv`: Palomar's observing log of the POSS-I plates, as in D. Hill's repository.
- `known_answers/`: the known-answer criteria and results.
- `requirements.txt`, `LICENSE`, `LICENSE-TABLES.md`, `CITATION.cff`, `.zenodo.json`, `SHA256SUMS`.

## Credits

The POSS-I plate dates and clock corrections, and the table of Palomar's observing log, are from D. Hill, "POSS Transients Re-examined" (2026), doi:10.5281/zenodo.23549537, https://github.com/donalhill/poss-transients, CC BY 4.0. Hill derived the dates and clocks from Palomar's observing log and from asteroid trails on the plates; his table of the log comes from VizieR catalogue VI/25. This research has made use of the VizieR catalogue access tool, CDS, Strasbourg, France.

The trail mode's checks before a target use the Minor Planet Center's observations (https://data.minorplanetcenter.net), JPL's Sentry impact monitoring (https://cneos.jpl.nasa.gov/sentry/) and ESA's NEO Coordination Centre risk list (https://neo.ssa.esa.int).

The Digitized Sky Surveys were produced at the Space Telescope Science Institute under U.S. Government grant NAG W-2166. The images of these surveys are based on photographic data obtained using the Oschin Schmidt Telescope on Palomar Mountain and the UK Schmidt Telescope. The plates were processed into the present compressed digital form with the permission of these institutions. The National Geographic Society - Palomar Observatory Sky Atlas (POSS-I) was made by the California Institute of Technology with grants from the National Geographic Society. The Second Palomar Observatory Sky Survey (POSS-II) was made by the California Institute of Technology with funds from the National Science Foundation, the National Geographic Society, the Sloan Foundation, the Samuel Oschin Foundation, and the Eastman Kodak Corporation. The Oschin Schmidt Telescope is operated by the California Institute of Technology and Palomar Observatory. The UK Schmidt Telescope was operated by the Royal Observatory Edinburgh, with funding from the UK Science and Engineering Research Council (later the UK Particle Physics and Astronomy Research Council), until 1988 June, and thereafter by the Anglo-Australian Observatory. The blue plates of the southern Sky Atlas and its Equatorial Extension (together known as the SERC-J), as well as the Equatorial Red (ER), and the Second Epoch [red] Survey (SES) were all taken with the UK Schmidt. Supplemental funding for sky-survey work at the ST ScI is provided by the European Southern Observatory. No DSS images are included here.

The conversions from Gaia G and BP-RP to Cousins R and Johnson B are those of the Gaia DR3 documentation, section 5.5.1, "Photometric relationships with other photometric systems" (J. M. Carrasco and M. Bellazzini), Table 5.9: https://gea.esac.esa.int/archive/documentation/GDR3/Data_processing/chap_cu5pho/cu5pho_sec_photSystem/cu5pho_ssec_photRelations.html

The report file follows the IAU's Astrometry Data Exchange Standard (ADES); the optional check uses the IAU's ADES tools (https://github.com/IAU-ADES/ADES-Master).

This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement. Gaia DR3: Gaia Collaboration, Vallenari et al. 2023, A&A 674, A1; doi:10.5270/esa-qa4lep3. When ESA's archive does not answer, the tool uses the copy of Gaia DR3 served by the Astronomisches Rechen-Institut, Zentrum für Astronomie der Universität Heidelberg (https://gaia.ari.uni-heidelberg.de).

The predicted positions and their uncertainties come from JPL's Horizons system (https://ssd.jpl.nasa.gov/horizons/; Giorgini et al. 1996, BAAS 28, 1158).

The known-object check uses SkyBoT, designed and developed by IMCCE, now LTE (Observatoire de Paris / CNRS): this research has made use of LTE SkyBoT VO tool (Berthier et al. 2006, ASPC 351, 367).

## Changes

- 1.3.0 (checks added after a robustness review; they only hold results back): a star-mode position is reportable only when a plate of another date in its own band shows the candidate absent and no plate of another date shows a source beside it (a source up to 6" away on a later plate only is noted for a check by hand), and when the search box holds 3 sigma of it, the cutout has no blank area and the errors from artificial stars could be measured; a comet near the candidate holds it back however uncertain its place; the report holds back a night whose two positions disagree; subject files with unknown settings are refused; Hill's tables and the Palomar log are checked against the ones shipped; in the trail mode a plate of another date that could not be downloaded or solved is a reason not to report, a run folder that holds another place's plates is refused, and trails across RA 0h are handled; results and prechecks carry the date of the reporting rules, and the trail report is written only from files made under this tool's rules.
- 1.3.0: the trail mode for near-Earth asteroids on POSS-I red and blue pairs (`trails.py`, `trailfit.py`, `precheck.py`, `trail_report.py`), with trail magnitudes; each POSS-I plate keeps its own clock, so a blue plate's written start is used with no correction (`rmsTime` 30 s instead of 60 s), and a red plate without Hill's value starts at the whole minute (up to 24 s from 1.2.0); plates are tied to their Palomar log row by field center and time, and fields outside Hill's table are dated from the log (or not reportable); new flags for plates whose time or date does not check out, including a plate in Hill's table that no log row confirms (unless Hill timed it from asteroid trails and only its start differs from the log's) and a header without an hour angle; a 1 s wait between archive requests; plates near the galactic plane solved by a crowded-field rule (never reportable); a null control for faint trails; pixels under catalog stars on plates of other dates no longer count as tested; plate solutions from fewer than 25 stars are not reportable, in both modes; the precheck passes over radar lines in the MPC's answer; `trail_report.py --self-test`; when ESA's Gaia archive does not answer with the table, the same query goes to ARI Heidelberg's copy of Gaia DR3, which gave the same stars on the plates checked; Gaia answers with a broken row are not used, and each catalog is put in source order.
- 1.2.0: magnitudes on POSS-I plates (Cousins R, Johnson B) calibrated on Gaia DR3; the report file for the Minor Planet Center (ADES PSV) with `--ades`.
- 1.1.0: the known-object check uses SkyBoT, which covers the dates of the plates, so positions can now be marked reportable (and only on plates with exactly one candidate); `--object` runs a search by object name; an error page from the DSS archive now stops the run instead of reading as "no plate here"; `results.json` writes missing numbers as null.
- 1.0.0: first release.

## License

The code is under the MIT License (`LICENSE`). Hill's three tables are under CC BY 4.0 (`LICENSE-TABLES.md`).

## How to cite

Stinga, S. I. 2026, dss-precovery (version 1.3.0), Zenodo, doi:10.5281/zenodo.24623030

All versions: doi:10.5281/zenodo.23805408

If you use the POSS-I dates or clock corrections, please also cite Hill (2026).

Stefano Ivan Stinga, Independent researcher (ORCID 0009-0005-3860-3944), stefano@stinga.jp
