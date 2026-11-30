"""V3 experimental cognitive FMCW run with improved radar-side clutter metric.

Does not modify baseline modules. The controller receives only radar-derived
metrics. Ground truth is used only after each frame for offline scoring.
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
from simulator.cognitive.experimental_controller_v3 import (
    CognitiveRadarControllerV3, RadarMetricsV3
)
from dsp.tracker import MultiTargetTracker
from dsp.measurement_validation import validate_detections
from multi_target_test import (
    process_mimo_frame, detect_targets, detections_to_measurements,
    associate_detections, NUM_ROWS, NUM_COLUMNS,
)


SCENARIOS = [
    {"name": "NORMAL", "snr_db": 15.0, "clutter": 0.01, "seed": 9100},
    {"name": "WEAK_SIGNAL", "snr_db": -3.0, "clutter": 0.01, "seed": 9200},
    {"name": "HIGH_CLUTTER", "snr_db": 15.0, "clutter": 0.20, "seed": 9300},
]


def estimate_clutter_to_background_db(rd_map, velocity_axis, zero_half_width=2):
    """Estimate robust central-Doppler power relative to off-center background.

    Median powers reduce sensitivity to a small number of moving target peaks.
    This is a model-specific clutter indicator, not a calibrated false-alarm rate.
    """
    power = np.abs(np.asarray(rd_map)) ** 2
    if power.ndim != 2 or power.size == 0:
        return 0.0

    zero_idx = int(np.argmin(np.abs(velocity_axis)))
    rows = np.arange(power.shape[0])
    central_mask = np.abs(rows - zero_idx) <= zero_half_width
    outer_mask = ~central_mask

    if not np.any(outer_mask):
        return 0.0

    central_samples = power[central_mask, :].ravel()
    background_samples = power[outer_mask, :].ravel()

    central_level = float(np.median(central_samples))
    background_level = float(np.median(background_samples))
    ratio = central_level / max(background_level, 1e-20)
    return float(10.0 * np.log10(max(ratio, 1e-20)))


def run_scenario(scenario, frames=8):
    params = RadarParameters()
    drones = create_default_swarm()
    tracker = MultiTargetTracker(
        position_gate=7.0, velocity_gate=4.0,
        max_tentative_misses=1, max_confirmed_misses=4,
        confirmation_hits=4, dt=0.1,
    )
    controller = CognitiveRadarControllerV3(
        nominal_bandwidth_hz=params.bandwidth,
        nominal_pfa=1e-5,
        nominal_clutter_power=0.01,
        nominal_snr_db=15.0,
        clutter_threshold_db=8.0,
        weak_snr_threshold_db=8.0,
    )

    active_pfa = controller.pfa
    active_snr_setting = controller.snr_db
    rows = []

    for frame_idx in range(frames):
        if frame_idx:
            for drone in drones:
                drone.update(0.1)

        clean = generate_multi_target_mimo_frame_v2(
            params, drones, NUM_ROWS, NUM_COLUMNS
        )
        effective_snr = active_snr_setting + (scenario["snr_db"] - 15.0)
        received = apply_environment_v2(
            clean, params,
            snr_db=effective_snr,
            clutter_power=scenario["clutter"],
            seed=scenario["seed"] + frame_idx,
            num_rows=NUM_ROWS, num_columns=NUM_COLUMNS,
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
        snrs = [float(d.get("cfar_snr_db", 0.0)) for d in valid]
        mean_snr = float(np.mean(snrs)) if snrs else 0.0
        clutter_db = estimate_clutter_to_background_db(
            limited_map, velocity_axis
        )
        missed = sum(
            1 for t in tracker.tracks if t.confirmed and t.misses > 0
        )

        metrics = RadarMetricsV3(
            detections=len(valid),
            confirmed_tracks=len(confirmed),
            tentative_tracks=len(tentative),
            rejected_detections=len(rejected),
            mean_cfar_snr_db=mean_snr,
            missed_track_count=missed,
            environment_snr_db=effective_snr,
            clutter_to_background_db=clutter_db,
            detection_rate_vs_tracks=(
                len(valid) / max(1, len(confirmed))
            ),
        )
        decision = controller.update(metrics)
        controller.apply_to_parameters(params, decision)
        active_pfa = decision.pfa
        active_snr_setting = decision.snr_db

        # Offline ground-truth scoring only; never sent to controller.
        matches = associate_detections(drones, valid)
        row = {
            "scenario": scenario["name"],
            "frame": frame_idx + 1,
            "scenario_snr_db": scenario["snr_db"],
            "scenario_clutter_power": scenario["clutter"],
            "cfar_cells": int(np.sum(mask)),
            "clusters": len(detections),
            "valid_detections": len(valid),
            "rejected_detections": len(rejected),
            "mean_detected_cfar_snr_db": mean_snr,
            "clutter_to_background_db": clutter_db,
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
            f"{scenario['name']:12s} frame={frame_idx+1:02d} "
            f"valid={len(valid):2d} matched={len(matches)}/8 "
            f"CFAR_SNR={mean_snr:6.2f}dB "
            f"clutter_metric={clutter_db:6.2f}dB "
            f"mode={decision.mode:20s} "
            f"BW={decision.bandwidth_hz/1e6:6.1f}MHz "
            f"Pfa={decision.pfa:.1e}"
        )

    return rows


def save_results(rows):
    os.makedirs("results", exist_ok=True)
    csv_path = "results/experimental_cognitive_adaptation_v3.csv"
    json_path = "results/experimental_cognitive_adaptation_v3.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    for metric, ylabel, title, filename in [
        ("next_bandwidth_mhz", "Bandwidth (MHz)",
         "V3 Adaptive Bandwidth", "experimental_v3_bandwidth.png"),
        ("clutter_to_background_db", "Clutter indicator (dB)",
         "V3 Radar-Side Clutter Indicator", "experimental_v3_clutter_metric.png"),
        ("valid_detections", "Valid detections",
         "V3 Valid Detections", "experimental_v3_detections.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5))
        for name in sorted({r["scenario"] for r in rows}):
            subset = [r for r in rows if r["scenario"] == name]
            ax.plot(
                [r["frame"] for r in subset],
                [r[metric] for r in subset],
                marker="o", label=name,
            )
        ax.set_xlabel("Frame")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig("results/" + filename, dpi=180)
        plt.close(fig)

    print("\nSaved V3 CSV, JSON and three graphs in results/.")


def main():
    all_rows = []
    print("=" * 88)
    print("EXPERIMENTAL COGNITIVE FMCW RADAR V3")
    print("Baseline files remain unchanged.")
    print("Controller uses radar-side metrics only; truth is offline evaluation only.")
    print("Clutter metric is an empirical indicator, not a calibrated false-alarm rate.")
    print("=" * 88)

    for scenario in SCENARIOS:
        print(
            f"\nSCENARIO {scenario['name']}: "
            f"SNR={scenario['snr_db']} dB, clutter={scenario['clutter']}"
        )
        all_rows.extend(run_scenario(scenario))

    save_results(all_rows)

    print("\nMODE SUMMARY")
    for scenario in SCENARIOS:
        subset = [r for r in all_rows if r["scenario"] == scenario["name"]]
        modes = sorted({r["controller_mode"] for r in subset})
        avg_match = np.mean([r["offline_matched_targets"] for r in subset])
        avg_clutter = np.mean([r["clutter_to_background_db"] for r in subset])
        print(
            f"{scenario['name']:12s}: modes={modes}; "
            f"mean matched={avg_match:.2f}/8; "
            f"mean clutter indicator={avg_clutter:.2f} dB"
        )


if __name__ == "__main__":
    main()
