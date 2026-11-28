# Known-answer tests

Each test runs the tool on an object whose old positions are already well known from its JPL orbit. `tools/eval_known.py` then scores the run against these criteria:

1. At least one plate with the object on it is found.
2. Where the object is in clear sky (no Gaia star within 5"), it is the only candidate within 3 sigma, or else the top candidate.
3. Measured minus predicted is within 3 sigma in each coordinate (the tool's and JPL's errors combined), and within 2" in total.
4. Timing: on plates where half the exposure moves the object by more than twice the error, the tool's reading of the header time (start or middle of the exposure) fits better than the other reading.
5. Plates taken the same night agree with the predicted motion within 2".

The scorer also prints how many other candidates are in the search box (C6), and the rms and largest value of the residuals divided by their errors (C7).

## Results with version 1.3.0

| Test | Plates with the object | Result |
|---|---|---|
| Quaoar on POSS-I plates, 1950-1958 (`quaoar_1954`) | 4: red and blue, 1954 May 25 and 1956 May 8 | PASS; 0.22-0.82" from JPL's position |
| Quaoar on UK Schmidt plates, 1975-2000 (`quaoar_ukst`) | 2: 1982 Jul 17, 1994 Apr 20 | PASS; 0.05-0.55"; mid-exposure time confirmed on 1 plate |
| Eris on UK Schmidt plates, 1976-2000 (`eris_ukst`) | 2: 1982 Sep 19, 1989 Sep 29 | PASS; 0.20-0.25"; mid-exposure time confirmed on both |

Run on 28 Nov 2026 on macOS with Python 3.9.6, numpy 1.26.4, scipy 1.13.1, astropy 6.0.1 and Pillow 11.3.0, as the runs of version 1.2.0. ESA's Gaia archive was closed that week for Gaia DR4, so every Gaia catalog came from ARI Heidelberg's copy of Gaia DR3 (`gaia_answers` in each `results.json`). On the POSS-I plates the mid-exposure times follow version 1.3.0's clock rule: the blue plates now take their written start with no correction (+36 s on 1954 May 25, +60 s on 1956 May 8) and the red plates the survey median on the start rounded to the whole minute (-12 s on both). The positions, their errors and the magnitudes are the same as with version 1.2.0, and all four positions stay reportable. The checks added after the robustness review change no result here; on the 1994 infrared plate the run now also notes that no plate of another date in the infrared could show the place empty. On the UK Schmidt plates the results are the same as with version 1.2.0. The POSS-I results also give magnitudes (Rc on the red plates, Bj on the blue ones); they are not scored.

Each folder here holds one run: `plan.json`, `results.json`, `results.csv` and the scorer's output, `score.txt`. The DSS images are not included. The four POSS-I positions of Quaoar are marked reportable; UK Schmidt positions never are.

The known-object check (SkyBoT) found the target within 0.7" of JPL's position on every plate but the 1994 infrared one, where SkyBoT answered the comet query with an error ("Bad request"), as in the runs of version 1.2.0. UK Schmidt positions are never reportable, so this changes no result. On the 1954 blue plate it rejected one faint source 29" from Quaoar as the asteroid (409671) 2005 YY236, 6.7" from SkyBoT's path for it during the exposure; that is why C6 on that plate is one lower than with version 1.0.0.

JPL's orbits for Quaoar and Eris include old measurements that may come from the same scans, so an error shared with those measurements would not show in these tests.

## Rerun

```
python3 tools/precovery.py quaoar_1954
python3 tools/eval_known.py output/precovery/quaoar_1954

python3 tools/precovery.py quaoar_ukst
python3 tools/eval_known.py output/precovery/quaoar_ukst --ukst

python3 tools/precovery.py eris_ukst
python3 tools/eval_known.py output/precovery/eris_ukst --ukst
```

To score the runs in this folder again without downloading anything, point the scorer at them, for example `python3 tools/eval_known.py known_answers/eris_ukst --ukst`.
