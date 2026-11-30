MEASURED-METRIC COGNITIVE ADAPTATION TEST

Run from the extracted project root:
  python -m py_compile .\measured_cognitive_adaptation.py
  python .\measured_cognitive_adaptation.py

This experiment runs six frames in each of three environments. It does not
inject artificial controller metrics. The controller sees only radar-side
measurements: valid/rejected detections, CFAR SNR, and tracker state.
Ground-truth drone positions are not passed to the controller.

Outputs:
  results\measured_cognitive_adaptation.csv
  results\measured_cognitive_adaptation.json

Important interpretation:
- Rejection pressure is a proxy based on detection-quality rejections, not a
  statistical false-alarm probability.
- Environmental clutter is held fixed per scenario. The controller's
  clutter_power value is not treated as a physical clutter-cancellation
  actuator.
- The supplied synthetic eight-drone scene may remain detectable even at
  low input SNR or elevated clutter. If all measured modes remain TRACK,
  this is a valid finding: the chosen measurements did not cross the
  controller's weak/clutter thresholds. Do not claim those modes were
  triggered by measured conditions.
- The test is six frames per scenario to keep runtime manageable. It is an
  integration/diagnostic experiment, not a statistically conclusive study.
