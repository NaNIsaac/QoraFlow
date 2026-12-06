# Synthetic pump-probe scan

A known laser response is written into synthetic PAL-XFEL run files and reduced by QoraFlow's own
scripts. This shows what the reduction recovers on a scan whose answer is known. No measured data
is needed.

```bash
PYTHONPATH=src uv run python examples/synthetic_pump_probe/run.py   # prints injected vs measured, writes result.json
uv run pytest -q tests/test_example_synthetic_pump_probe.py
```

Checked with Python 3.13 (QoraFlow does not install on 3.14 yet, QoraFlow#25).

## What it does

1. **Sample.** One Gaussian Bragg peak (sigma 3 px, 30 photons in the centre pixel, 9.8 keV
   photons) on a 96 x 128 detector, with a dark pedestal, Poisson noise and QBPM fluctuations
   (sigma 15 %). The generator is `examples/readme_figure.py`.
2. **Pump.** Shots alternate laser on and off. For delay t > 0 the laser-on peak loses
   `0.25 (1 - exp(-t / 1.5 ps))` of its intensity and moves `1.5 (1 - exp(-t / 3 ps))` px along x.
   Delays -1, 0, 2, 6 and 10 ps, two files per delay, 800 shots per file.
3. **Reduction.** `scripts/make_dark.py` and `scripts/integrating_main.py` run unchanged on the files
   (dark subtraction, QBPM normalization, laser on/off split, averaging per delay). Then
   `DataAnalyzer.analyze_by_roi` measures ROI mean intensity and centre of mass on the ROI
   (y 25-65, x 45-85 px) that `auto_roi` picks for this scan, as in the README figure. It is fixed in
   `run.py` so that the example runs without a Qt binding.

## Result at seed 0

| delay (ps) | on/off ratio, injected | measured | x shift (px), injected | measured |
|---|---|---|---|---|
| -1 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0 | 1.000 | 0.987 | 0.000 | 0.014 |
| 2 | 0.816 | 0.798 | 0.730 | 0.689 |
| 6 | 0.755 | 0.739 | 1.297 | 1.241 |
| 10 | 0.750 | 0.743 | 1.446 | 1.366 |

1 px is 2.87e-4 1/Angstrom at the config geometry (sdd 1.3 m, 75 um pixels, 9.8 keV).

**The x shift reads about 4 % low** ([QoraFlow#28](https://github.com/NaNIsaac/QoraFlow/issues/28)).
At seeds 1, 2 and 3 the measured/injected shift ratio was 0.945 to 0.98 at every delay, so it is
systematic, not noise. The centre of mass is taken on the raw ROI, which after dark subtraction
still holds a flat background (about 0.175 per pixel at the ROI edge here); a flat background pulls
the centre of mass toward the ROI centre. Subtracting the median of the ROI edge first
(`analyze_by_roi(roi, background="edge")`, here `run(background="edge")` in `run.py`) gives 0.729,
1.312 and 1.442 px at 2, 6 and 10 ps, the injected shift within noise; `background="plane"` gives
0.740, 1.312 and 1.438 px. The on/off ratio scatters by up to 0.03
between seeds with no consistent sign.

## What the test checks

`expected.json` holds two sets of numbers:

- **`truth`**: the injected response with a tolerance for each quantity: on/off ratio ± 0.04,
  x shift ± 0.05 px, y shift and laser-off drift ± 0.05 px, laser-off intensity ± 0.03. The
  tolerances come from the scatter between seeds. The x shift is a strict xfail tied to #28, so a
  fix turns it into a failure that prompts updating this page. A test also checks that these
  values are the ones the generator injects.
- **`regression`**: today's values at seed 0 (ratio ± 0.005, shift ± 0.02 px and the pixel-to-q
  factor), so any change in the reduction shows up.

It also checks that the response starts only after time zero.

## Limitations

- Synthetic data. One peak, a shift along x only, no change of peak width, no detector gain
  mapping or JUNGFRAU gain switching, and a QBPM that is exactly proportional to the incident flux.
- The synthetic files carry identical timestamps in every dataset, so the example does not test how
  PalXFELLoader pairs frames with QBPM and pump state (QoraFlow#19).
- One seed in the regression snapshot, five delays.
