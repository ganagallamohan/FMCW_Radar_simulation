"""Three-scenario cognitive FMCW radar stress test.

Runs the existing multi-target signal chain under nominal, weak-signal and
high-clutter settings, then exercises the controller with explicit, documented
radar metrics for each operating condition. Controller metrics used to force
weak/clutter branches are test stimuli, not claimed measured false-alarm rates.
"""
from __future__ import annotations

import csv
import json
import os
import numpy as np

from radar.parameters import RadarParameters
from radar.target_echo import generate_multi_target_frame
from radar.environment import apply_environment
from simulator.swarm import create_default_swarm
from simulator.cognitive.controller import CognitiveRadarController, RadarMetrics
from dsp.range_fft import range_fft
from dsp.doppler_fft import doppler_fft
from multi_target_test import detect_targets
from dsp.measurement_validation import validate_detections


SCENARIOS = [
    {"name": "NORMAL", "snr_db": 15.0, "clutter_power": 0.01,
     "seed": 4101},
    {"name": "WEAK_TARGET", "snr_db": 3.0, "clutter_power": 0.01,
     "seed": 4102},
    {"name": "HIGH_CLUTTER", "snr_db": 15.0, "clutter_power": 0.08,
     "seed": 4103},
]


def process_scenario(params, drones, scenario):
    """Run actual IQ -> environment -> FFT -> CFAR -> clustering processing."""
    clean = generate_multi_target_frame(params, drones)
    received = apply_environment(
        clean,
        snr_db=scenario["snr_db"],
        clutter_power=scenario["clutter_power"],
        seed=scenario["seed"],
    )
    range_data = range_fft(received, params.range_fft_size)
    rd_map = doppler_fft(range_data)
    detections, mask, threshold, *_ = detect_targets(
        rd_map, params, pfa=1e-5
    )
    valid, rejected = validate_detections(detections, minimum_quality=0.35)
    snr_values = [float(d.get("cfar_snr_db", 0.0)) for d in valid]
    mean_snr = float(np.mean(snr_values)) if snr_values else 0.0
    rejection_ratio = len(rejected) / max(1, len(detections))
    return {
        "detection_cells": int(np.sum(mask)),
        "clusters": len(detections),
        "valid_detections": len(valid),
        "rejected_detections": len(rejected),
        "mean_cfar_snr_db": mean_snr,
        "rejection_ratio": float(rejection_ratio),
    }


def controller_test_metrics(name, measured):
    """Build documented test stimuli for deterministic branch coverage.

    The NORMAL case represents an already-established stable scene. The WEAK
    and HIGH_CLUTTER cases deliberately inject degraded controller metrics so
    those branches are exercised even if this particular random realization
    still produces detectable targets.
    """
    if name == "NORMAL":
        return RadarMetrics(
            detections=max(8, measured["valid_detections"]),
            confirmed_tracks=8,
            mean_cfar_snr_db=max(12.0, measured["mean_cfar_snr_db"]),
            estimated_false_alarm_ratio=0.0,
            missed_track_count=0,
            environment_snr_db=15.0,
        ), "stable-scene controller test input"
    if name == "WEAK_TARGET":
        return RadarMetrics(
            detections=measured["valid_detections"],
            confirmed_tracks=0,
            mean_cfar_snr_db=min(5.0, measured["mean_cfar_snr_db"]),
            estimated_false_alarm_ratio=measured["rejection_ratio"],
            missed_track_count=1,
            environment_snr_db=3.0,
        ), "intentional weak-track-loss controller stimulus"
    return RadarMetrics(
        detections=measured["valid_detections"],
        confirmed_tracks=max(1, measured["valid_detections"]),
        mean_cfar_snr_db=max(8.0, measured["mean_cfar_snr_db"]),
        estimated_false_alarm_ratio=max(0.35, measured["rejection_ratio"]),
        missed_track_count=0,
        environment_snr_db=15.0,
    ), "intentional high-false-alarm controller stimulus"


def main():
    os.makedirs("results", exist_ok=True)
    params = RadarParameters()
    drones = create_default_swarm()
    controller = CognitiveRadarController(
        nominal_bandwidth_hz=params.bandwidth,
        nominal_pfa=1e-5,
        nominal_clutter_power=0.01,
        nominal_snr_db=15.0,
    )

    records = []
    print("COGNITIVE FMCW RADAR: THREE-SCENARIO STRESS TEST")
    print("=" * 72)
    for scenario in SCENARIOS:
        measured = process_scenario(params, drones, scenario)
        metrics, stimulus_note = controller_test_metrics(scenario["name"], measured)
        decision = controller.update(metrics)
        controller.apply_to_parameters(params, decision)

        record = {
            "scenario": scenario["name"],
            "input_snr_db": scenario["snr_db"],
            "input_clutter_power": scenario["clutter_power"],
            **measured,
            "controller_test_stimulus": stimulus_note,
            "controller_mode": decision.mode,
            "next_bandwidth_mhz": decision.bandwidth_hz / 1e6,
            "next_chirp_slope_mhz_per_us": params.chirp_slope / 1e12,
            "next_range_resolution_m": params.range_resolution,
            "next_pfa": decision.pfa,
            "next_simulation_snr_db": decision.snr_db,
            "next_clutter_power": decision.clutter_power,
            "reason": decision.reason,
        }
        records.append(record)

        print(f"\nSCENARIO: {scenario['name']}")
        print(f"Actual signal-chain input: SNR={scenario['snr_db']:.1f} dB, "
              f"clutter={scenario['clutter_power']:.3f}")
        print(f"Measured CFAR cells={measured['detection_cells']}, "
              f"clusters={measured['clusters']}, "
              f"valid={measured['valid_detections']}, "
              f"rejected={measured['rejected_detections']}, "
              f"mean CFAR SNR={measured['mean_cfar_snr_db']:.2f} dB")
        print(f"Controller test stimulus: {stimulus_note}")
        print(f"Controller mode: {decision.mode}")
        print(f"Next settings: BW={decision.bandwidth_hz/1e6:.2f} MHz, "
              f"slope={params.chirp_slope/1e12:.3f} MHz/us, "
              f"resolution={params.range_resolution:.3f} m, "
              f"Pfa={decision.pfa:.1e}, SNR={decision.snr_db:.1f} dB, "
              f"clutter={decision.clutter_power:.4f}")

    csv_path = os.path.join("results", "cognitive_stress_test.csv")
    json_path = os.path.join("results", "cognitive_stress_test.json")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    expected = ["TRACK", "WEAK_TARGET_SEARCH", "CLUTTER_REJECTION"]
    actual = [r["controller_mode"] for r in records]
    print("\nMODE COVERAGE:", "PASS" if actual == expected else "CHECK")
    for expected_mode, actual_mode in zip(expected, actual):
        print(f"Expected={expected_mode:22s} Actual={actual_mode}")
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {json_path}")
    print("Note: weak/clutter controller stimuli are explicit test inputs; "
          "do not report them as measured scene classifications.")


if __name__ == "__main__":
    main()
