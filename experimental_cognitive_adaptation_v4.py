"""FMCW Cognitive Radar V4.1: fixed vs adaptive CFAR.

The V4.1 controller uses radar-side confirmed-track misses and a range-wise
central-Doppler P90 indicator. Ground-truth matching is strictly offline.
Target positions are static during each eight-frame scenario; this is a
detection/track-observability experiment, not a moving-target benchmark.
"""
import csv
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from radar.parameters import RadarParameters
from radar.experimental.target_echo_v2 import generate_multi_target_mimo_frame_v2
from radar.experimental.environment_v2 import apply_environment_v2
from radar.experimental.radar_metrics_v4 import (
    estimate_clutter_metrics, summarize_detections
)
from simulator.swarm import create_default_swarm
from simulator.cognitive.experimental_controller_v4 import (
    ExperimentalCognitiveControllerV4, RadarMetricsV4
)
from dsp.tracker import MultiTargetTracker
from multi_target_test import (
    process_mimo_frame, detect_targets, validate_detections,
    associate_detections, detections_to_measurements
)

NUM_ROWS = 4
NUM_COLUMNS = 8
FRAMES = 8

SCENARIOS = [
    {"name": "NORMAL", "snr_db": 15.0, "clutter": 0.01, "seed": 4100},
    {"name": "WEAK_M3", "snr_db": -3.0, "clutter": 0.01, "seed": 4200},
    {"name": "WEAK_M8", "snr_db": -8.0, "clutter": 0.01, "seed": 4300},
    {"name": "WEAK_M15", "snr_db": -15.0, "clutter": 0.01, "seed": 4400},
    {"name": "MODERATE_CLUTTER", "snr_db": 15.0, "clutter": 0.10, "seed": 4500},
    {"name": "HIGH_CLUTTER", "snr_db": 15.0, "clutter": 0.20, "seed": 4600},
    {"name": "EXTREME_CLUTTER", "snr_db": 15.0, "clutter": 0.40, "seed": 4700},
]


def run_pass(scenario, adaptive):
    params = RadarParameters()
    drones = create_default_swarm()
    tracker = MultiTargetTracker(position_gate=7.0, velocity_gate=4.0)
    controller = ExperimentalCognitiveControllerV4(
        nominal_pfa=1e-5, clutter_threshold_db=10.0
    )
    active_pfa = 1e-5
    rows = []

    for frame_idx in range(FRAMES):
        pfa_used = active_pfa if adaptive else 1e-5
        clean = generate_multi_target_mimo_frame_v2(
            params, drones, num_rows=NUM_ROWS, num_columns=NUM_COLUMNS
        )
        received = apply_environment_v2(
            clean, params,
            snr_db=scenario["snr_db"],
            clutter_power=scenario["clutter"],
            seed=scenario["seed"] + frame_idx,
            num_rows=NUM_ROWS,
            num_columns=NUM_COLUMNS,
        )

        rd_cube = process_mimo_frame(received, params)
        rd_map = rd_cube[:, :, 0]
        detections, mask, threshold, limited_map, range_axis, velocity_axis = (
            detect_targets(rd_map, params, pfa=pfa_used)
        )
        valid, rejected = validate_detections(detections, minimum_quality=0.35)

        # Radar-only tracker: no drone truth is passed to this block.
        measurements = detections_to_measurements(valid, rd_cube, params)
        tracker.update(measurements)
        confirmed = tracker.get_confirmed_tracks()
        missed = sum(
            1 for track in tracker.tracks
            if track.confirmed and track.misses > 0
        )

        clutter = estimate_clutter_metrics(limited_map, velocity_axis)
        stats = summarize_detections(valid, mask)
        metrics = RadarMetricsV4(
            detections=stats["detection_count"],
            confirmed_tracks=len(confirmed),
            missed_track_count=missed,
            cfar_cell_count=stats["cfar_cell_count"],
            mean_peak_to_threshold_db=stats["mean_peak_to_threshold_db"],
            clutter_ratio_p75_db=clutter["clutter_ratio_p75_db"],
            clutter_ratio_p90_db=clutter["clutter_ratio_p90_db"],
            background_power=clutter["background_power"],
        )

        if adaptive:
            decision = controller.update(metrics)
            active_pfa = decision.pfa
            mode = decision.mode
            next_pfa = decision.pfa
            reason = decision.reason
        else:
            mode = "FIXED"
            next_pfa = 1e-5
            reason = "Fixed baseline; no cognitive adaptation."

        # Offline-only evaluation; this result never enters controller input.
        matches = associate_detections(drones, valid)
        unmatched = max(0, len(valid) - len(matches))
        missed_targets = max(0, len(drones) - len(matches))
        range_errors = [m[2] for m in matches]
        velocity_errors = [m[3] for m in matches]

        row = {
            "scenario": scenario["name"],
            "pass": "ADAPTIVE" if adaptive else "FIXED",
            "frame": frame_idx + 1,
            "input_snr_db": scenario["snr_db"],
            "scenario_clutter_power": scenario["clutter"],
            "pfa_used": pfa_used,
            "cfar_cells": stats["cfar_cell_count"],
            "valid_detections": len(valid),
            "rejected_detections": len(rejected),
            "confirmed_tracks": len(confirmed),
            "missed_confirmed_tracks": missed,
            "offline_matched_targets": len(matches),
            "offline_missed_targets": missed_targets,
            "offline_unmatched_detections": unmatched,
            "detection_probability": len(matches) / max(1, len(drones)),
            "mean_range_error_m": float(np.mean(range_errors)) if range_errors else "",
            "mean_velocity_error_mps": float(np.mean(velocity_errors)) if velocity_errors else "",
            "clutter_ratio_p75_db": clutter["clutter_ratio_p75_db"],
            "clutter_ratio_p90_db": clutter["clutter_ratio_p90_db"],
            "estimated_background_power": clutter["background_power"],
            "mean_peak_to_threshold_db": stats["mean_peak_to_threshold_db"],
            "controller_mode": mode,
            "next_pfa": next_pfa,
            "controller_reason": reason,
        }
        rows.append(row)
        print(
            f"{scenario['name']:18s} {'ADAPTIVE' if adaptive else 'FIXED':8s} "
            f"frame={frame_idx+1:02d} det={len(valid):2d} "
            f"tracks={len(confirmed):2d} missed_tracks={missed:2d} "
            f"GTmiss={missed_targets:2d} unmatched={unmatched:2d} "
            f"P90={clutter['clutter_ratio_p90_db']:5.2f}dB "
            f"mode={mode:20s} Pfa={next_pfa:.1e}"
        )
    return rows


def save_outputs(rows):
    os.makedirs("results", exist_ok=True)
    csv_path = "results/experimental_cognitive_adaptation_v4_1.csv"
    json_path = "results/experimental_cognitive_adaptation_v4_1.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    plots = [
        ("offline_missed_targets", "Missed targets / frame", "experimental_v4_1_missed_targets.png"),
        ("offline_unmatched_detections", "Unmatched detections / frame", "experimental_v4_1_unmatched.png"),
        ("detection_probability", "Detection probability", "experimental_v4_1_detection_probability.png"),
        ("clutter_ratio_p90_db", "Clutter P90 indicator (dB)", "experimental_v4_1_clutter_p90.png"),
    ]
    for metric, ylabel, filename in plots:
        fixed, adaptive = [], []
        for name in scenarios:
            for mode, destination in (("FIXED", fixed), ("ADAPTIVE", adaptive)):
                subset = [r for r in rows if r["scenario"] == name and r["pass"] == mode]
                destination.append(float(np.mean([float(r[metric]) for r in subset])))
        x = np.arange(len(scenarios))
        width = 0.38
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - width / 2, fixed, width, label="Fixed")
        ax.bar(x + width / 2, adaptive, width, label="Adaptive")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title("V4.1 Fixed vs Adaptive: " + ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig("results/" + filename, dpi=160)
        plt.close(fig)

    print("\nSaved V4.1 CSV, JSON and four comparison graphs in results/.")
    print("\nSUMMARY")
    for name in scenarios:
        for mode in ("FIXED", "ADAPTIVE"):
            subset = [r for r in rows if r["scenario"] == name and r["pass"] == mode]
            print(
                f"{name:18s} {mode:8s} "
                f"Pd={np.mean([r['detection_probability'] for r in subset]):.3f} "
                f"GTmiss={np.mean([r['offline_missed_targets'] for r in subset]):.2f} "
                f"unmatched={np.mean([r['offline_unmatched_detections'] for r in subset]):.2f} "
                f"P90={np.mean([r['clutter_ratio_p90_db'] for r in subset]):.2f}dB "
                f"modes={sorted(set(r['controller_mode'] for r in subset))} "
                f"Pfa={sorted(set(r['next_pfa'] for r in subset))}"
            )


def main():
    print("=" * 100)
    print("EXPERIMENTAL COGNITIVE FMCW RADAR V4.1")
    print("Radar-side tracker misses + range-wise clutter P90 drive adaptation.")
    print("Ground-truth association is offline evaluation only.")
    print("Fixed bandwidth; adaptive CFAR Pfa.")
    print("=" * 100)
    all_rows = []
    for scenario in SCENARIOS:
        print(
            f"\nSCENARIO {scenario['name']}: "
            f"SNR={scenario['snr_db']} dB, clutter={scenario['clutter']}"
        )
        all_rows.extend(run_pass(scenario, adaptive=False))
        all_rows.extend(run_pass(scenario, adaptive=True))
    save_outputs(all_rows)


if __name__ == "__main__":
    main()
