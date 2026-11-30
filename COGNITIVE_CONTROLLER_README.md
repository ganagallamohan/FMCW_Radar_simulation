# Cognitive controller – first implementation increment

This increment adds a bounded, rule-based cognitive controller in `cognitive/controller.py`.

## Current behavior
- Uses processing metrics supplied by the caller: detection count, confirmed/tentative tracks, rejected detections, mean CFAR SNR, estimated false-alarm ratio and missed tracks.
- Selects SEARCH/WEAK_TARGET_SEARCH/TRACK/CLUTTER_REJECTION operating modes.
- Proposes bounded changes to bandwidth, CFAR probability of false alarm, simulated clutter power and simulation SNR.
- Recomputes dependent FMCW quantities when a bandwidth decision is applied to `RadarParameters`.
- Stores metrics and decisions in a history list for later plotting/reporting.

## Run the acceptance test
From the project root:

```bash
python -m simulator.cognitive.test_controller
```

The test feeds three deterministic metric scenarios into the controller and checks that decisions remain within configured bounds. It is a unit/acceptance test of the controller logic, **not yet an end-to-end radar experiment**.

## Remaining integration work
1. Connect real per-frame CFAR/cluster/track metrics from `multi_target_test.py` to `CognitiveRadarController.update()`.
2. Apply the returned settings before generating the *next* frame, not midway through a frame.
3. Recompute the range axis after bandwidth changes and pass the selected Pfa/SNR/clutter settings to the corresponding processing and environment functions.
4. Run controlled baseline-versus-adaptive tests across weak-target, high-clutter and nominal scenarios; report Pd, false-alarm rate, range/velocity error, track continuity and processing time.
5. Implement a received-channel-data angle estimator and validate it without simulator position being passed into the estimator.

The current controller is deliberately a transparent rule-based baseline, not a trained AI model. The current environment SNR/clutter controls are simulation controls, not physical RF power-control hardware.


## Verified integration run (nominal scene)
A full 20-frame run of `multi_target_test.py` completed successfully after integration.
The saved artifacts are in `results/`:
- `3d_multi_target_tracking.png`
- `cognitive_parameter_adaptation.png`
- `cognitive_decisions.csv`
- `cognitive_decisions.json`
- `adaptive_multi_target_run.txt`

For this nominal 15 dB SNR / 0.01 clutter run, all 20 frames produced 8 valid detections and all 8 tracks were confirmed from frame 4 onward. The controller correctly remained in TRACK mode and retained nominal settings because the measured CFAR SNR and track state were healthy. This demonstrates closed-loop metric-to-controller integration, but not yet improved performance over a fixed-parameter baseline.

The 3D angle measurements in the tracking path are calculated from the per-channel received-signal RD cube. The synthetic MIMO frame generator uses simulated target geometry to create physically structured channel signals; the angle estimator itself receives only the channel snapshot. `run_mimo_angle_test()` is retained separately as an ideal-array sanity check.

Important interpretation: `estimated_false_alarm_ratio` currently uses rejected detections divided by all clustered detections as a clutter-pressure proxy. It is not a statistically measured false-alarm probability. Also, SNR and clutter are simulation-environment controls, not hardware transmitter power controls.

## Three-scenario stress test

Run from the project root:

```powershell
python -m py_compile .\cognitive_stress_test.py
python .\cognitive_stress_test.py
```

This script runs the existing single-channel FMCW signal-processing chain for
nominal, low-input-SNR, and high-clutter settings and writes measured detection
statistics to `results/cognitive_stress_test.csv` and `.json`. It then exercises
the three controller branches using explicit controller test stimuli. In the
weak-target and high-clutter cases, the branch-triggering metrics are deliberate
test inputs; they are not inferred false-alarm statistics or proof that the
actual scene classifier independently recognized those conditions. The script
prints this distinction in its output. A further experiment is needed to tune
the signal/clutter model and derive branch triggers entirely from measured
radar/tracker outcomes.
