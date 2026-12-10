# Orbital Forecast Benchmark

This project compares SGP4 forecasts with later catalog estimates for 347 COSMOS 2251 debris objects. A separate simulated optical-tracking experiment tests whether fitting an earlier pass improves the prediction for a later pass.

When an older orbit estimate is propagated forward, how far does it disagree with a later catalog estimate for the same object, and how does that disagreement change with forecast age?

The answer in this repository is a disagreement between two general-perturbation element sets. It is not absolute position accuracy, not a confidence interval, and not a reentry prediction. Developed by Anthony Ricevuto. This is not a certified flight system.

## One measured replay

COSMOS 2251 DEB, NORAD catalog **33757**, international designator 1993-036E. CelesTrak’s SATCAT record for this number has object type `DEB` (retrieved 2026-12-06 from `https://celestrak.org/satcat/records.php?CATNR=33757&FORMAT=JSON`).

The older element set is the one in the Internet Archive capture `20090420124455` of CelesTrak’s public `cosmos-2251-debris.txt`. Its epoch is **2009-04-19T21:23:22.303968Z**. The later element set is from capture `20091106132431`, epoch **2009-11-04T20:15:02.458944Z**. SGP4 (WGS-72, TEME, kilometers) propagates the older set to that later epoch. The later set is evaluated at the same instant.

| Quantity | Measured value |
| --- | --- |
| Forecast age | 198.95254809 days |
| Position disagreement | 45.41779482630483 km |
| Radial | -0.019701696251673752 km |
| Along-track | 45.10930375318215 km |
| Cross-track | -5.2845447893488435 km |

The disagreement vector is the propagated older position minus the later catalog position. Radial, along-track, and cross-track are the projections of that vector onto a basis built from the later state: radial `r/|r|`, cross-track `(r × v)/|r × v|`, along-track `cross × radial`. The negative radial component means the propagated April estimate is slightly closer to Earth’s center than the November catalog state. The positive along-track component means it lies ahead of that state along the along-track axis. Almost all of the 45.4 km is along-track. The norm of the three components matches the total separation.

The dashboard rounds this example to 198.9525 days and 45.418 km. The table above is the unrounded result in `benchmarks/catalog_disagreement_results.json`.

## Cohort benchmark

The cohort is every COSMOS 2251 debris object that has one distinct element epoch in each of 11 Internet Archive captures from 2009-04-20 through 2015-09-27. That is **347** objects and **3817** element sets. Objects that left the public file before the last capture are not included.

Pairing rule, fixed before the disagreements were computed: within each catalog number, drop duplicate lines and same-epoch copies, sort by epoch, and pair only consecutive epochs. Forecast age is the exact epoch difference. Bin edges are the right-open day boundaries 0, 1, 7, 14, 30, 90, 180, and 365. Empty bins stay in the table. The 90th percentile uses NumPy’s linear percentile. The median is NumPy’s median.

Of 3470 consecutive pairs, **3469** propagated. Catalog **34730**, from 2014-04-01 to 2015-09-25, returned SGP4 error code 6 (`mrt < 1`, the satellite has decayed). That pair is counted as a failure and is not in the percentiles.

![Disagreement versus forecast age](benchmarks/disagreement_vs_age.png)

The plot uses log10 of forecast age in days on the horizontal axis and log10 of position disagreement in kilometers on the vertical axis. Points form vertical stripes because each stripe is one archive gap, shared by the cohort, not a random draw of that age.

| Forecast-age bin | Objects | Pairs | Median km | 90th percentile km | Median radial km | Median along-track km | Median cross-track km |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [0, 1) | 95 | 95 | 0.235 | 0.823 | 0.011 | 0.042 | -0.037 |
| [1, 7) | 259 | 271 | 0.521 | 2.573 | 0.019 | 0.172 | -0.093 |
| [7, 14) | 328 | 328 | 15.590 | 43.677 | -0.034 | 15.520 | -0.811 |
| [14, 30) | 0 | 0 | empty | empty | empty | empty | empty |
| [30, 90) | 347 | 347 | 442.635 | 1519.300 | -14.402 | 399.667 | -4.899 |
| [90, 180) | 0 | 0 | empty | empty | empty | empty | empty |
| [180, 365) | 347 | 1735 | 4189.232 | 13183.207 | -1222.667 | -1540.727 | -10.077 |
| [365, inf) | 347 | 693 | 9618.565 | 14045.797 | -6583.306 | 401.062 | 1.989 |

Across the bins that contain pairs, the median separation is about 0.23 km under one day, about 16 km at the 7–14 day archive gap, and thousands of kilometers once the gap exceeds half a year. Signed along-track medians change sign between bins, so the growth is in the total separation, not in a single signed component. These medians describe the selected archive gaps. They are not a fitted error-growth law.

## Reproduce

The commands below use the committed fixture. They do not download element sets.

PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests -q -m "not live"
python benchmarks/run_catalog_disagreement.py
python benchmarks/run_benchmark.py
python main.py
```

Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q -m "not live"
python benchmarks/run_catalog_disagreement.py
python benchmarks/run_benchmark.py
python main.py
```

Open http://localhost:5000 . Choose an object and a historical forecast, then use **Reveal later estimate**. The page loads the plot from the result file. The reveal button propagates the selected pair from the local fixture.

`python benchmarks/run_catalog_disagreement.py` rewrites `benchmarks/catalog_disagreement_results.json` and `benchmarks/disagreement_vs_age.png`. `python benchmarks/run_benchmark.py` only times the separate six-object close-approach fixture.

## Data provenance

Source file: `http://celestrak.com/NORAD/elements/cosmos-2251-debris.txt`, as captured by the Internet Archive. Raw captures use `https://web.archive.org/web/<timestamp>id_/http://celestrak.com/NORAD/elements/cosmos-2251-debris.txt`.

| Capture timestamp | Role in the age ladder |
| --- | --- |
| 20090420124455 | earliest selected file |
| 20091106132431 | next archived file |
| 20100129062202 | day-scale gap with the following capture |
| 20100130091417 | day-scale gap with the previous capture |
| 20100820232529 | multi-month gap |
| 20110520101719 | week-scale gap with the following capture |
| 20110528045422 | week-scale gap with the previous capture |
| 20120208154304 | multi-month gap |
| 20130127000448 | multi-month gap |
| 20140402210105 | multi-month gap |
| 20150927140810 | last selected file |

The captures were retrieved on 2026-12-06. SHA-256 sums and byte lengths of those downloads are in the provenance line of `benchmarks/cosmos2251_deb_elements.jsonl`. The committed fixture is the excerpt used for the replay. Re-running the benchmark does not contact CelesTrak or the Internet Archive.

Inclusion rule: keep names containing `DEB`, and keep a catalog number only when it appears once in every capture with a distinct epoch. Catalog 22675, named `COSMOS 2251` in these files, is excluded. CelesTrak’s `gp-first.php?CATNR=33757` returns an earlier element set (epoch day 09048, retrieved 2026-12-06). That set was not inserted into the cohort, so the benchmark stays on one archive series.

CelesTrak’s usage policy limits repeated downloads from its own site. These lines were taken from Internet Archive copies of a file CelesTrak had already published. The fixture is a small excerpt for offline reproduction. The lines are general perturbation elements, not telemetry.

## Other behavior that remains available

`POST /api/analyze/single` still propagates one element set and returns a heuristic altitude band. `overall_reentry_risk` is null. `POST /api/screen/conjunction` and `GET /api/demo/screening` still screen geometric miss distance. A distance under the threshold is a screening priority, not a collision probability. Coarse samples can miss a peak between timestamps. `POST /api/snapshots` stores caller-supplied text and does not download anything. `POST /api/analyze/catalog` still fetches CelesTrak and returns HTTP 503 when that source is unreachable.

The deployed Flask app, including Azure App Service, serves `app/templates/dashboard.html` at `/` and recomputes the selected pair from the fixture. GitHub Pages serves the static `docs/index.html`. On that static page, Reveal shows the committed measurement for the selected forecast when `/api/catalog-replay/reveal` is not available. Changing the selected object clears the previous result.

SGP4 configuration is checked against Vallado, Crawford, Hujsak, and Kelso, AIAA 2006-6753, file `tcppver.out` shipped with Python `sgp4`. Satellite 00005 at the element epoch matches the published TEME position to 1e-4 km and velocity to 1e-6 km/s. That check does not validate SGP4 against independent observations.

## Legacy reentry experiment

The previous decay model trained on `HybridOrbitDecayPredictor._generate_training_data`: 5000 samples, `np.random.seed(42)`, Earth radius 6371 km, and `max(0.001, rate)`. Re-running that generator produces **5000** samples, **1** unique target, and a fraction **1.0** on the 0.001 km/day floor. The largest unfloored rate in that draw is about `3.50e-8` km/day, so the floor removes all variation. Those labels cannot support a reentry date. The generator remains in `app/models/experimental_decay.py` for the diagnostic and is not called by the replay or by ordinary analysis.

## Separate experiment: simulated optical tracking

This section is not part of the catalog disagreement benchmark. Every azimuth and elevation is simulated. The station is the FAA airport reference point for Long Beach Airport (Daugherty Field), identifier LGB: 33-49-04.5470N, 118-09-06.8060W, elevation 60.4 ft. AirNav’s reprint of FAA data effective 26 November 2026 gives those values. The horizontal position is estimated and the elevation is surveyed. Height in the code is `60.4 * 0.3048 / 1000` km.

The truth trajectory is SGP4 of the archived COSMOS 2251 DEB 33757 element set from capture `20090420124455`. The estimator and the no-update baseline both start from a copy whose inclination is 0.08 degrees larger and whose mean anomaly is 0.25 degrees larger. Observations are truth azimuth and elevation plus independent normal noise with standard deviation 0.05 degrees and seed 33757. A sample is kept when the truth elevation is at least 10 degrees, the Sun is below -6 degrees at the station, and the satellite is outside a cylindrical Earth shadow. Times are UTC. TEME is rotated to ECEF by IAU 1982 GMST, without polar motion or the equation of the equinoxes.

The single-pass regression fits only the first visible pass: 13 simulated observations from 2009-04-20T10:56:22Z through 2009-04-20T11:02:22Z. The next visible pass is held out: 15 simulated observations from 2009-04-20T12:36:52Z through 2009-04-20T12:43:52Z. The held-out angular residual uses the great-circle angle between look directions, so an azimuth step across north is a small angle. Re-running that case reproduces a held-out RMS of 0.8262179710382455 degrees before the update and 0.06047828071239199 degrees after it.

| Method | Held-out observations | RMS angular residual |
| --- | ---: | ---: |
| No-update baseline | 15 | 0.826218 deg |
| Update from the first pass | 15 | 0.060478 deg |

On this one simulated pair the update reduced the residual. The gap is about 1.5 hours. That pair does not answer how often an update helps across other passes. Orange in the regression plot is the baseline and teal is the update.

![Simulated held-out angular residuals](experiments/optical_residuals.png)

### Multi-pass question

Across different simulated observing passes and forecast gaps, how often does an orbit update fitted on one pass improve the prediction for a later pass?

The rules are fixed in `experiments/optical_benchmark_config.json` and use the same station, visibility rule, noise, angle metric, and estimator as the single-pass case. Twelve catalog numbers are taken at a fixed stride from the sorted fixture. Each object uses its earliest archived element set. Visible passes are sampled every 30 seconds for 6 days. A pair is the next pass, plus the earliest later pass at least 2 days after the fit and the earliest later pass at least 4 days after the fit. Gap is the evaluation-pass start minus the fitting-pass end. Each pair is repeated with seeds 33757, 10007, and 20011. The same imperfect initial orbit is given to the baseline and the update. The fit sees only the earlier pass. Both predictions are scored on the same held-out pass. Paired change is updated RMS minus baseline RMS, in degrees. Negative means the update reduced the held-out residual. Repeat trials are reduced with `numpy.median` before pairs are counted.

The run produced 12 objects, 149 distinct pass pairs, and 447 trials. No selected object lacked a pair. No fit failed. All 149 pairs improved, and all 447 trials improved. The median paired change is -0.7850460801778967 degrees. Trial baseline RMS spanned 0.568565 to 1.357477 degrees. Trial updated RMS spanned 0.042921 to 0.314398 degrees. No bin was empty.

| Forecast gap | Pairs | Objects | Improved | Worsened | Median paired change |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0, 0.25) day | 26 | 10 | 26 | 0 | -0.743726 deg |
| [0.25, 1.5) day | 51 | 12 | 51 | 0 | -0.862231 deg |
| [1.5, 3) day | 52 | 11 | 52 | 0 | -0.759725 deg |
| [3, inf) day | 20 | 11 | 20 | 0 | -0.682853 deg |

The figure plots one point per pair: median baseline RMS horizontally and median updated RMS vertically, in degrees, with equal scales. The diagonal is equal performance. Every point is below that line. Color is the forecast-gap bin. These residuals are simulated degrees. They are not the catalog disagreement in kilometers.

![Simulated optical update versus the no-update baseline](experiments/optical_benchmark_rms.png)

```powershell
python -m experiments.optical_benchmark
```

`python -m experiments.optical_benchmark --from-trials` rebuilds the summary and figure from `experiments/optical_benchmark_trials.csv` without fitting again. `python -m experiments.optical_tracking` still runs the 13-and-15 observation regression.

## Limitations

- Both sides of the comparison are catalog element sets. Disagreement with a later catalog estimate is not an error against an independent reference.
- Bins are the gaps between 11 chosen archive dates. Several bins are empty because those dates do not contain those epoch separations.
- The cohort keeps pieces that still had a distinct element set in the September 2015 capture. Pieces that disappeared earlier are absent.
- UTC is converted to a Julian date. UT1-UTC, polar motion, and a geodetic altitude are not applied.
- One pair, catalog 34730, is omitted from the percentiles because SGP4 reported decay.
- The altitude heuristic and the close-approach screener are separate from this benchmark and are not probabilities.
- The optical benchmark simulates angles from the same SGP4 element set it treats as truth, then adds 0.05 degree noise. The initial error is only +0.08 degree inclination and +0.25 degree mean anomaly, and the fit corrects only three angles. Within the 6-day window every pair improved, so this run does not show a forecast gap where the update hurts. It is not a measurement of catalog disagreement in kilometers.
