"""FMCW cognitive radar V4.2: fixed, V4.1 and V4.2 comparison.

Uses the same scenario seeds for all four arms. Ground-truth matching is
strictly offline evaluation and is never passed into either controller.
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
from radar.experimental.radar_metrics_v4 import estimate_clutter_metrics, summarize_detections
from simulator.swarm import create_default_swarm
from simulator.cognitive.experimental_controller_v4 import (
    ExperimentalCognitiveControllerV4, RadarMetricsV4
)
from simulator.cognitive.experimental_controller_v4_2 import (
    ExperimentalCognitiveControllerV42, RadarMetricsV42
)
from dsp.tracker import MultiTargetTracker
from dsp.range_doppler import create_velocity_axis
from multi_target_test import (
    process_mimo_frame, detect_targets, validate_detections,
    associate_detections, detections_to_measurements
)

NUM_ROWS = 4
NUM_COLUMNS = 8
FRAMES = 12
# Conservative stationary-clutter notch. Targets below this speed may be attenuated.
ZERO_DOPPLER_NOTCH_MPS = 0.5
SCENARIOS = [
    {"name": "NORMAL", "snr_db": 15.0, "clutter": 0.01, "seed": 4100},
    {"name": "WEAK_M3", "snr_db": -3.0, "clutter": 0.01, "seed": 4200},
    {"name": "WEAK_M8", "snr_db": -8.0, "clutter": 0.01, "seed": 4300},
    {"name": "WEAK_M15", "snr_db": -15.0, "clutter": 0.01, "seed": 4400},
    {"name": "MODERATE_CLUTTER", "snr_db": 15.0, "clutter": 0.10, "seed": 4500},
    {"name": "HIGH_CLUTTER", "snr_db": 15.0, "clutter": 0.20, "seed": 4600},
    {"name": "EXTREME_CLUTTER", "snr_db": 15.0, "clutter": 0.40, "seed": 4700},
]


def suppress_near_zero_doppler(rd_map, velocity_axis, notch_mps=ZERO_DOPPLER_NOTCH_MPS):
    """Suppress only the near-DC Doppler bins; return filtered map and bin count.

    This is a simple experimental MTI-style notch, not a calibrated clutter canceller.
    It can attenuate genuinely slow targets inside the notch.
    """
    filtered = np.array(rd_map, copy=True)
    velocity_axis = np.asarray(velocity_axis)
    notch = np.abs(velocity_axis) <= float(notch_mps)
    filtered[notch, :] = 0
    return filtered, int(np.count_nonzero(notch))


def make_metrics(valid, mask, limited_map, velocity_axis, confirmed, missed):
    clutter = estimate_clutter_metrics(limited_map, velocity_axis)
    stats = summarize_detections(valid, mask)
    return clutter, stats


def run_pass(scenario, arm):
    params = RadarParameters()
    drones = create_default_swarm()
    tracker = MultiTargetTracker(position_gate=7.0, velocity_gate=4.0)
    c41 = ExperimentalCognitiveControllerV4(nominal_pfa=1e-5, clutter_threshold_db=10.0)
    c42 = ExperimentalCognitiveControllerV42(nominal_pfa=1e-5, clutter_threshold_db=10.0,
                                              weak_quality_threshold_db=17.0, evidence_frames=2)
    active_pfa = 1e-5
    rows = []

    for frame_idx in range(FRAMES):
        pfa_used = active_pfa if arm != "FIXED" else 1e-5
        clean = generate_multi_target_mimo_frame_v2(
            params, drones, num_rows=NUM_ROWS, num_columns=NUM_COLUMNS
        )
        received = apply_environment_v2(
            clean, params, snr_db=scenario["snr_db"],
            clutter_power=scenario["clutter"],
            seed=scenario["seed"] + frame_idx,
            num_rows=NUM_ROWS, num_columns=NUM_COLUMNS,
        )
        rd_cube = process_mimo_frame(received, params)
        rd_map = rd_cube[:, :, 0]
        # Keep raw RD data for clutter estimation; apply notch only in V4.3 detection arm.
        velocity_axis_full = create_velocity_axis(params)
        detection_map = rd_map
        notch_bins = 0
        if arm == "V4.3":
            detection_map, notch_bins = suppress_near_zero_doppler(rd_map, velocity_axis_full)
        detections, mask, threshold, limited_map, range_axis, velocity_axis = detect_targets(
            detection_map, params, pfa=pfa_used
        )
        valid, rejected = validate_detections(detections, minimum_quality=0.35)
        measurements = detections_to_measurements(valid, rd_cube, params)
        tracker.update(measurements)
        confirmed = tracker.get_confirmed_tracks()
        missed = sum(1 for tr in tracker.tracks if tr.confirmed and tr.misses > 0)
        clutter, stats = make_metrics(valid, mask, limited_map, velocity_axis, confirmed, missed)

        if arm == "V4.1":
            metric = RadarMetricsV4(
                detections=stats["detection_count"], confirmed_tracks=len(confirmed),
                missed_track_count=missed, cfar_cell_count=stats["cfar_cell_count"],
                mean_peak_to_threshold_db=stats["mean_peak_to_threshold_db"],
                clutter_ratio_p75_db=clutter["clutter_ratio_p75_db"],
                clutter_ratio_p90_db=clutter["clutter_ratio_p90_db"],
                background_power=clutter["background_power"],
            )
            decision = c41.update(metric)
        elif arm in ("V4.2", "V4.3"):
            metric = RadarMetricsV42(
                detections=stats["detection_count"], confirmed_tracks=len(confirmed),
                missed_track_count=missed, cfar_cell_count=stats["cfar_cell_count"],
                mean_peak_to_threshold_db=stats["mean_peak_to_threshold_db"],
                clutter_ratio_p90_db=clutter["clutter_ratio_p90_db"],
                background_power=clutter["background_power"],
            )
            decision = c42.update(metric)

        if arm == "FIXED":
            mode, next_pfa, reason = "FIXED", 1e-5, "Fixed CFAR baseline."
        else:
            mode, next_pfa, reason = decision.mode, decision.pfa, decision.reason
            active_pfa = decision.pfa

        # Offline-only scoring. Neither controller receives these values.
        matches = associate_detections(drones, valid)
        unmatched = max(0, len(valid) - len(matches))
        missed_targets = max(0, len(drones) - len(matches))
        row = {
            "scenario": scenario["name"], "arm": arm, "frame": frame_idx + 1,
            "input_snr_db": scenario["snr_db"], "scenario_clutter_power": scenario["clutter"],
            "pfa_used": pfa_used, "next_pfa": next_pfa,
            "cfar_cells": stats["cfar_cell_count"], "valid_detections": len(valid),
            "rejected_detections": len(rejected), "confirmed_tracks": len(confirmed),
            "doppler_notch_bins": notch_bins,
            "missed_confirmed_tracks": missed, "offline_matched_targets": len(matches),
            "offline_missed_targets": missed_targets,
            "offline_unmatched_detections": unmatched,
            "detection_probability": len(matches) / max(1, len(drones)),
            "mean_peak_to_threshold_db": stats["mean_peak_to_threshold_db"],
            "clutter_ratio_p90_db": clutter["clutter_ratio_p90_db"],
            "controller_mode": mode, "controller_reason": reason,
        }
        rows.append(row)
        print(f"{scenario['name']:18s} {arm:8s} frame={frame_idx+1:02d} "
              f"det={len(valid):2d} Pd={row['detection_probability']:.3f} "
              f"miss={missed_targets:2d} extra={unmatched:2d} "
              f"peakQ={stats['mean_peak_to_threshold_db']:5.2f}dB "
              f"P90={clutter['clutter_ratio_p90_db']:5.2f}dB "
              f"mode={mode:20s} Pfa={next_pfa:.1e}")
    return rows


def save_outputs(rows):
    os.makedirs("results", exist_ok=True)
    stem = "results/experimental_cognitive_adaptation_v4_3"
    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(stem + ".json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    scenarios = [s["name"] for s in SCENARIOS]
    metrics = [
        ("detection_probability", "Detection probability"),
        ("offline_missed_targets", "Missed targets / frame"),
        ("offline_unmatched_detections", "Unmatched detections / frame"),
        ("valid_detections", "Valid detections / frame"),
    ]
    arms = ["FIXED", "V4.1", "V4.2", "V4.3"]
    for metric, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(13, 5))
        x = np.arange(len(scenarios))
        width = 0.25
        for i, arm in enumerate(arms):
            vals = []
            for name in scenarios:
                sub = [r[metric] for r in rows if r["scenario"] == name and r["arm"] == arm]
                vals.append(float(np.mean(sub)))
            ax.bar(x + (i - 1) * width, vals, width, label=arm)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title("Fixed vs V4.1 vs V4.2 vs V4.3: " + ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(stem + "_" + metric + ".png", dpi=160)
        plt.close(fig)

    print("\nV4.2 experiment saved: CSV, JSON and four comparison graphs.")
    print("SUMMARY (means across frames)")
    for name in scenarios:
        for arm in arms:
            sub = [r for r in rows if r["scenario"] == name and r["arm"] == arm]
            print(f"{name:18s} {arm:5s} Pd={np.mean([r['detection_probability'] for r in sub]):.3f} "
                  f"miss={np.mean([r['offline_missed_targets'] for r in sub]):.2f} "
                  f"extra={np.mean([r['offline_unmatched_detections'] for r in sub]):.2f} "
                  f"modes={sorted(set(r['controller_mode'] for r in sub))} "
                  f"Pfa={sorted(set(round(r['next_pfa'], 12) for r in sub))}")


def main():
    print("=" * 100)
    print("EXPERIMENTAL COGNITIVE FMCW RADAR V4.3")
    print("Four-arm comparison: fixed CFAR, V4.1, V4.2, V4.3")
    print(f"V4.3 near-zero Doppler notch: +/-{ZERO_DOPPLER_NOTCH_MPS:.2f} m/s")
    print("Radar-only control; ground truth used only for offline evaluation.")
    print("=" * 100)
    rows = []
    for scenario in SCENARIOS:
        print(f"\nSCENARIO {scenario['name']}: SNR={scenario['snr_db']} dB, clutter={scenario['clutter']}")
        for arm in ("FIXED", "V4.1", "V4.2", "V4.3"):
            rows.extend(run_pass(scenario, arm))
    save_outputs(rows)


if __name__ == "__main__":
    main()
