"""Experimental measured-metric cognitive FMCW test.

Baseline project files are not modified. Ground truth is used only for the
offline evaluation counters, never for controller inputs.
"""
import csv
import json
import os
import numpy as np
import matplotlib.pyplot as plt

from radar.parameters import RadarParameters
from radar.experimental.target_echo_v2 import generate_multi_target_mimo_frame_v2
from radar.experimental.environment_v2 import apply_environment_v2
from simulator.swarm import create_default_swarm
from simulator.cognitive.controller import CognitiveRadarController, RadarMetrics
from dsp.tracker import MultiTargetTracker
from dsp.measurement_validation import validate_detections
from multi_target_test import (
    process_mimo_frame,
    detect_targets,
    detections_to_measurements,
    NUM_ROWS,
    NUM_COLUMNS,
    associate_detections,
)

SCENARIOS = [
    {"name": "NORMAL", "snr_db": 15.0, "clutter": 0.01, "seed": 8100},
    {"name": "WEAK_SIGNAL", "snr_db": -3.0, "clutter": 0.01, "seed": 8200},
    {"name": "HIGH_CLUTTER", "snr_db": 15.0, "clutter": 0.20, "seed": 8300},
]


def target_free_cfar_pressure(detection_mask, rd_map, range_axis, velocity_axis):
    """Radar-only clutter pressure proxy from near-zero-Doppler detections.

    This is not a statistically calibrated false-alarm probability. It uses
    the CFAR mask and excludes the central zero-Doppler strip from the target
    detection count only for this diagnostic proxy.
    """
    if detection_mask.size == 0:
        return 0.0
    zero_bin = int(np.argmin(np.abs(velocity_axis)))
    half_width = max(1, detection_mask.shape[0] // 64)
    rows = np.arange(detection_mask.shape[0])
    near_zero = np.abs(rows - zero_bin) <= half_width
    total = int(np.sum(detection_mask))
    near_zero_count = int(np.sum(detection_mask[near_zero, :]))
    return near_zero_count / max(1, total)


def run_scenario(scenario, frames=8):
    params = RadarParameters()
    drones = create_default_swarm()
    tracker = MultiTargetTracker(
        position_gate=7.0,
        velocity_gate=4.0,
        max_tentative_misses=1,
        max_confirmed_misses=4,
        confirmation_hits=4,
        dt=0.1,
    )
    controller = CognitiveRadarController(
        nominal_bandwidth_hz=params.bandwidth,
        nominal_pfa=1e-5,
        nominal_clutter_power=0.01,
        nominal_snr_db=15.0,
    )

    active_pfa = controller.pfa
    active_snr_db = controller.snr_db
    rows = []

    for frame_no in range(frames):
        if frame_no:
            for drone in drones:
                drone.update(0.1)

        clean = generate_multi_target_mimo_frame_v2(
            params, drones, NUM_ROWS, NUM_COLUMNS
        )
        received = apply_environment_v2(
            clean,
            params,
            snr_db=active_snr_db + (scenario["snr_db"] - 15.0),
            clutter_power=scenario["clutter"],
            seed=scenario["seed"] + frame_no,
            num_rows=NUM_ROWS,
            num_columns=NUM_COLUMNS,
        )

        rd_cube = process_mimo_frame(received, params)
        rd_map = rd_cube[:, :, 0]
        detections, mask, threshold, limited_map, range_axis, velocity_axis = (
            detect_targets(rd_map, params, pfa=active_pfa)
        )
        valid, rejected = validate_detections(
            detections, minimum_quality=0.35
        )
        measurements = detections_to_measurements(valid, rd_cube, params)
        tracks = tracker.update(measurements)

        confirmed = tracker.get_confirmed_tracks()
        tentative = tracker.get_tentative_tracks()
        snrs = [
            float(d.get("cfar_snr_db", 0.0))
            for d in valid
        ]
        mean_snr = float(np.mean(snrs)) if snrs else 0.0
        near_zero_pressure = target_free_cfar_pressure(
            mask, limited_map, range_axis, velocity_axis
        )
        missed = sum(
            1 for track in tracker.tracks
            if track.confirmed and track.misses > 0
        )

        # Controller sees only radar-derived metrics. The near-zero-Doppler
        # pressure is a diagnostic proxy, not a calibrated false-alarm rate.
        metrics = RadarMetrics(
            detections=len(valid),
            confirmed_tracks=len(confirmed),
            tentative_tracks=len(tentative),
            rejected_detections=len(rejected),
            mean_cfar_snr_db=mean_snr,
            estimated_false_alarm_ratio=near_zero_pressure,
            missed_track_count=missed,
            environment_snr_db=active_snr_db,
        )
        decision = controller.update(metrics)
        controller.apply_to_parameters(params, decision)
        active_pfa = decision.pfa
        active_snr_db = decision.snr_db

        # Offline evaluation: match detections against the known simulated
        # drone list. These values are deliberately not fed to the controller.
        matches = associate_detections(drones, valid)
        row = {
            "scenario": scenario["name"],
            "frame": frame_no + 1,
            "scenario_snr_db": scenario["snr_db"],
            "scenario_clutter_power": scenario["clutter"],
            "cfar_cells": int(np.sum(mask)),
            "clusters": len(detections),
            "valid_detections": len(valid),
            "rejected_detections": len(rejected),
            "near_zero_doppler_pressure_proxy": near_zero_pressure,
            "mean_detected_cfar_snr_db": mean_snr,
            "confirmed_tracks": len(confirmed),
            "tentative_tracks": len(tentative),
            "missed_confirmed_tracks": missed,
            "offline_matched_targets": len(matches),
            "offline_target_count": len(drones),
            "controller_mode": decision.mode,
            "next_bandwidth_mhz": decision.bandwidth_hz / 1e6,
            "next_range_resolution_m": params.range_resolution,
            "next_pfa": decision.pfa,
            "next_simulated_snr_setting_db": decision.snr_db,
            "controller_clutter_setting_not_applied": decision.clutter_power,
            "controller_reason": decision.reason,
        }
        rows.append(row)
        print(
            f"{scenario['name']:12s} frame={frame_no + 1:02d} "
            f"clusters={len(detections):2d} valid={len(valid):2d} "
            f"matched={len(matches):2d}/{len(drones)} "
            f"near0={near_zero_pressure:.3f} meanCFAR={mean_snr:6.2f}dB "
            f"mode={decision.mode:20s} "
            f"BW={decision.bandwidth_hz/1e6:6.1f}MHz "
            f"Pfa={decision.pfa:.1e}"
        )

    return rows


def save_outputs(all_rows):
    os.makedirs("results", exist_ok=True)
    csv_path = os.path.join("results", "experimental_cognitive_adaptation_v2.csv")
    json_path = os.path.join("results", "experimental_cognitive_adaptation_v2.json")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)

    names = [r["scenario"] for r in all_rows]
    frames = [r["frame"] for r in all_rows]
    modes = [r["controller_mode"] for r in all_rows]

    fig, ax = plt.subplots(figsize=(11, 5))
    for name in sorted(set(names)):
        subset = [r for r in all_rows if r["scenario"] == name]
        ax.plot(
            [r["frame"] for r in subset],
            [r["next_bandwidth_mhz"] for r in subset],
            marker="o",
            label=name,
        )
    ax.set_xlabel("Frame")
    ax.set_ylabel("Next-frame bandwidth (MHz)")
    ax.set_title("Experimental Cognitive FMCW Bandwidth Adaptation")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join("results", "experimental_cognitive_bandwidth_v2.png"),
        dpi=180,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    for name in sorted(set(names)):
        subset = [r for r in all_rows if r["scenario"] == name]
        ax.plot(
            [r["frame"] for r in subset],
            [r["valid_detections"] for r in subset],
            marker="o",
            label=name,
        )
    ax.set_xlabel("Frame")
    ax.set_ylabel("Valid detections")
    ax.set_title("Valid Detections Across Environmental Scenarios")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        os.path.join("results", "experimental_cognitive_detections_v2.png"),
        dpi=180,
    )
    plt.close(fig)

    print(f"\nSaved:\n  {csv_path}\n  {json_path}")
    print("  results/experimental_cognitive_bandwidth_v2.png")
    print("  results/experimental_cognitive_detections_v2.png")


def main():
    all_rows = []
    print("=" * 88)
    print("EXPERIMENTAL COGNITIVE FMCW RADAR V2")
    print("Separate signal/environment model; baseline files are unchanged.")
    print("Controller inputs are radar-side metrics only.")
    print("Near-zero-Doppler pressure is a proxy, not calibrated Pfa.")
    print("=" * 88)

    for scenario in SCENARIOS:
        print(
            f"\nSCENARIO {scenario['name']}: "
            f"SNR setting={scenario['snr_db']} dB, "
            f"clutter power={scenario['clutter']}"
        )
        all_rows.extend(run_scenario(scenario))

    save_outputs(all_rows)

    print("\nMODE SUMMARY")
    for scenario in SCENARIOS:
        subset = [r for r in all_rows if r["scenario"] == scenario["name"]]
        modes = sorted(set(r["controller_mode"] for r in subset))
        mean_matches = np.mean([
            r["offline_matched_targets"] for r in subset
        ])
        print(
            f"{scenario['name']:12s}: modes={modes}; "
            f"mean offline matched={mean_matches:.2f}/8"
        )


if __name__ == "__main__":
    main()
