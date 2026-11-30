"""Measured-metric closed-loop cognitive FMCW experiment.

No synthetic controller metrics are injected. The controller receives only
radar-side detection/quality/tracker metrics. Ground truth is not passed to it.
Environmental clutter is held by the experiment scenario; the controller's
clutter_power field is logged as a simulation setting, not treated as a
physical clutter-cancellation actuator.
"""
from __future__ import annotations
import csv, json, os
import numpy as np

from radar.parameters import RadarParameters
from radar.environment import apply_environment
from simulator.swarm import create_default_swarm
from simulator.cognitive.controller import CognitiveRadarController, RadarMetrics
from dsp.tracker import MultiTargetTracker
from dsp.measurement_validation import validate_detections
from multi_target_test import (
    generate_multi_target_mimo_frame, process_mimo_frame, detect_targets,
    detections_to_measurements, NUM_ROWS, NUM_COLUMNS,
)

SCENARIOS = [
    # Input stress is fixed per experiment. Only controller decisions can
    # alter waveform bandwidth, CFAR Pfa, and the simulated receiver SNR offset.
    {"name": "NORMAL", "input_snr_db": 15.0, "environment_clutter": 0.01, "seed": 7100},
    {"name": "WEAK_SIGNAL", "input_snr_db": -8.0, "environment_clutter": 0.01, "seed": 7200},
    {"name": "HIGH_CLUTTER", "input_snr_db": 15.0, "environment_clutter": 0.50, "seed": 7300},
]


def run_scenario(scenario, frames=6):
    params = RadarParameters()
    drones = create_default_swarm()
    tracker = MultiTargetTracker(
        position_gate=7.0, velocity_gate=4.0,
        max_tentative_misses=1, max_confirmed_misses=4,
        confirmation_hits=4, dt=0.1,
    )
    controller = CognitiveRadarController(
        nominal_bandwidth_hz=params.bandwidth,
        nominal_pfa=1e-5,
        nominal_clutter_power=0.01,
        nominal_snr_db=15.0,
    )
    active_pfa = controller.pfa
    active_snr_offset = 0.0
    rows = []

    for frame in range(frames):
        if frame:
            for drone in drones:
                drone.update(0.1)

        # Environmental SNR/clutter are experiment conditions. The controller
        # can adjust the simulated receiver SNR offset, but cannot remove
        # physical environmental clutter merely by changing a software number.
        effective_snr = scenario["input_snr_db"] + active_snr_offset
        clean = generate_multi_target_mimo_frame(
            params, drones, NUM_ROWS, NUM_COLUMNS
        )
        received = apply_environment(
            clean,
            snr_db=effective_snr,
            clutter_power=scenario["environment_clutter"],
            seed=scenario["seed"] + frame,
        )
        rd_cube = process_mimo_frame(received, params)
        rd_map = rd_cube[:, :, 0]
        detections, mask, threshold, *_ = detect_targets(
            rd_map, params, pfa=active_pfa
        )
        valid, rejected = validate_detections(detections, minimum_quality=0.35)
        measurements = detections_to_measurements(valid, rd_cube, params)
        tracks = tracker.update(measurements)
        confirmed = tracker.get_confirmed_tracks()
        tentative = tracker.get_tentative_tracks()

        snrs = [float(d.get("cfar_snr_db", 0.0)) for d in valid]
        mean_snr = float(np.mean(snrs)) if snrs else 0.0
        rejected_count = len(rejected)
        # This is a quality-rejection pressure proxy, NOT a measured false
        # alarm probability. No ground-truth target association is used here.
        rejection_pressure = rejected_count / max(1, len(valid) + rejected_count)
        missed_confirmed = sum(1 for t in tracker.tracks if t.confirmed and t.misses > 0)

        metrics = RadarMetrics(
            detections=len(valid),
            confirmed_tracks=len(confirmed),
            tentative_tracks=len(tentative),
            rejected_detections=rejected_count,
            mean_cfar_snr_db=mean_snr,
            estimated_false_alarm_ratio=rejection_pressure,
            missed_track_count=missed_confirmed,
            environment_snr_db=effective_snr,
        )
        decision = controller.update(metrics)
        controller.apply_to_parameters(params, decision)

        # Next frame's SNR offset is the difference from nominal. Keep the
        # scenario's environmental clutter fixed; it is not a control actuator.
        active_pfa = decision.pfa
        active_snr_offset = decision.snr_db - 15.0

        row = {
            "scenario": scenario["name"], "frame": frame + 1,
            "input_snr_db": scenario["input_snr_db"],
            "effective_snr_db": effective_snr,
            "environment_clutter_power": scenario["environment_clutter"],
            "cfar_detection_cells": int(np.sum(mask)),
            "clusters": len(detections), "valid_detections": len(valid),
            "rejected_detections": rejected_count,
            "rejection_pressure_proxy": rejection_pressure,
            "mean_cfar_snr_db": mean_snr,
            "confirmed_tracks": len(confirmed),
            "tentative_tracks": len(tentative),
            "missed_confirmed_tracks": missed_confirmed,
            "controller_mode": decision.mode,
            "next_bandwidth_mhz": decision.bandwidth_hz / 1e6,
            "next_range_resolution_m": params.range_resolution,
            "next_pfa": decision.pfa,
            "next_simulated_snr_db": decision.snr_db,
            "controller_clutter_setting_not_applied": decision.clutter_power,
            "controller_reason": decision.reason,
        }
        rows.append(row)
        print(
            f"{scenario['name']:12s} frame={frame+1:02d} "
            f"clusters={len(detections):2d} valid={len(valid):2d} "
            f"reject={rejected_count:2d} meanCFAR={mean_snr:6.2f}dB "
            f"confirmed={len(confirmed):2d} mode={decision.mode:20s} "
            f"nextBW={decision.bandwidth_hz/1e6:6.1f}MHz "
            f"nextPfa={decision.pfa:.1e} nextSNR={decision.snr_db:.1f}dB"
        )
    return rows


def main():
    os.makedirs("results", exist_ok=True)
    all_rows = []
    print("MEASURED-METRIC COGNITIVE FMCW ADAPTATION")
    print("No manually injected controller metrics; ground truth excluded from controller.")
    print("Rejection pressure is a quality-rejection proxy, not a statistical Pfa estimate.\n")
    for scenario in SCENARIOS:
        print(f"\nSCENARIO {scenario['name']}: input SNR={scenario['input_snr_db']} dB, "
              f"environment clutter={scenario['environment_clutter']}")
        all_rows.extend(run_scenario(scenario))

    csv_path = os.path.join("results", "measured_cognitive_adaptation.csv")
    json_path = os.path.join("results", "measured_cognitive_adaptation.json")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader(); writer.writerows(all_rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    print("\nSCENARIO MODE SUMMARY")
    for scenario in SCENARIOS:
        subset = [r for r in all_rows if r["scenario"] == scenario["name"]]
        modes = sorted(set(r["controller_mode"] for r in subset))
        print(f"{scenario['name']:12s}: modes={', '.join(modes)}; "
              f"frames={len(subset)}; mean valid detections="
              f"{np.mean([r['valid_detections'] for r in subset]):.2f}")
    print(f"\nSaved {csv_path} and {json_path}")
    print("Interpretation: if a mode is not triggered, report that measured metrics did not meet its threshold.")

if __name__ == "__main__":
    main()
