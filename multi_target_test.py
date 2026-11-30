import copy
import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# IMPORTS
# ============================================================

from radar.parameters import RadarParameters

from radar.target_echo import (
    generate_multi_target_frame,
    generate_multi_target_mimo_frame,
)

from radar.environment import apply_environment

from radar.mimo import (
    generate_mimo_snapshot,
    estimate_angles,
    spherical_to_cartesian,
)

from simulator.swarm import create_default_swarm
from simulator.cognitive.controller import CognitiveRadarController, RadarMetrics

from dsp.range_fft import range_fft
from dsp.doppler_fft import doppler_fft

from dsp.range_doppler import (
    create_range_axis,
    create_velocity_axis,
)
from dsp.tracking_evaluation import (
    evaluate_tracking_frame,
    print_tracking_evaluation,
)
from dsp.cfar import ca_cfar_2d

from dsp.target_detection import cluster_cfar_detections

from dsp.measurement_validation import validate_detections

from dsp.tracker import MultiTargetTracker


# ============================================================
# MIMO CONFIGURATION
# ============================================================

NUM_ROWS = 4
NUM_COLUMNS = 8
NUM_CHANNELS = NUM_ROWS * NUM_COLUMNS


# ============================================================
# SINGLE-CHANNEL RANGE-DOPPLER PROCESSING
# ============================================================

def process_single_channel(received_signal, params):
    """Process one IQ frame and return range data and RD map."""

    range_data = range_fft(
        received_signal,
        params.range_fft_size,
    )

    rd_map = doppler_fft(range_data)

    return range_data, rd_map


# ============================================================
# MIMO RANGE-DOPPLER PROCESSING
# ============================================================

def process_mimo_frame(received_frame, params):
    """
    Process every virtual-array channel.

    Input:
        (chirps, samples, channels)

    Output:
        (doppler_bins, range_bins, channels)
    """

    expected_shape = (
        params.doppler_fft_size,
        params.samples_per_chirp,
        NUM_CHANNELS,
    )

    if received_frame.ndim != 3:
        raise ValueError(
            "Expected a 3D MIMO frame with shape "
            "(chirps, samples, channels). "
            f"Received {received_frame.shape}."
        )

    if received_frame.shape != expected_shape:
        raise ValueError(
            f"Expected MIMO frame shape {expected_shape}, "
            f"received {received_frame.shape}."
        )

    rd_cube = np.zeros(
        (
            params.doppler_fft_size,
            params.range_fft_size,
            NUM_CHANNELS,
        ),
        dtype=np.complex128,
    )

    for channel in range(NUM_CHANNELS):
        channel_signal = received_frame[:, :, channel]

        range_data = range_fft(
            channel_signal,
            params.range_fft_size,
        )

        rd_cube[:, :, channel] = doppler_fft(range_data)

    return rd_cube


# ============================================================
# CFAR DETECTION
# ============================================================

def detect_targets(rd_map, params, pfa=1e-5):
    """Run 2D CA-CFAR and cluster detections."""

    range_axis = create_range_axis(params)
    velocity_axis = create_velocity_axis(params)

    valid_range = range_axis <= params.max_range

    limited_rd_map = rd_map[:, valid_range]
    limited_range_axis = range_axis[valid_range]

    detection_mask, threshold = ca_cfar_2d(
        limited_rd_map,
        training_doppler=4,
        training_range=8,
        guard_doppler=2,
        guard_range=2,
        pfa=pfa,
    )

    detections = cluster_cfar_detections(
        detection_mask,
        limited_rd_map,
        threshold,
        limited_range_axis,
        velocity_axis,
        min_cells=3,
        min_cfar_snr_db=6.0,
    )

    return (
        detections,
        detection_mask,
        threshold,
        limited_rd_map,
        limited_range_axis,
        velocity_axis,
    )


# ============================================================
# DETECTIONS -> 3D RADAR MEASUREMENTS
# ============================================================

def detections_to_measurements(detections, rd_cube, params):
    """
    Convert range-Doppler detections into XYZ measurements.

    Ground-truth drone positions are not used here.
    """

    measurements = []
    wavelength = params.c / params.fc

    for detection in detections:
        doppler_index = int(detection["doppler_index"])
        range_index = int(detection["range_index"])

        # Extract the complex response across all array channels.
        snapshot = rd_cube[
            doppler_index,
            range_index,
            :,
        ]

        snapshot = snapshot.reshape(
            NUM_ROWS,
            NUM_COLUMNS,
        )

        azimuth, elevation, _ = estimate_angles(
            snapshot,
            wavelength,
            num_angle_fft=128,
        )

        detected_range = float(detection["peak_range"])
        detected_velocity = float(detection["peak_velocity"])

        x, y, z = spherical_to_cartesian(
            detected_range,
            azimuth,
            elevation,
        )

        measurements.append({
            "range": detected_range,
            "velocity": detected_velocity,
            "azimuth": azimuth,
            "elevation": elevation,
            "x": x,
            "y": y,
            "z": z,
            "quality_score": float(
                detection.get("quality_score", 0.0)
            ),
            "cfar_snr_db": float(
                detection.get("cfar_snr_db", 0.0)
            ),
            "cluster_id": detection["cluster_id"],
            "doppler_index": doppler_index,
            "range_index": range_index,
        })

    return measurements


# ============================================================
# PRINT RADAR MEASUREMENTS
# ============================================================

def print_measurements(measurements, frame_number=None):
    if frame_number is not None:
        print(f"\nFRAME {frame_number}")

    print("\nRADAR 3D MEASUREMENTS")
    print("-" * 120)

    if not measurements:
        print("No valid measurements.")
        return

    for i, measurement in enumerate(measurements, start=1):
        print(
            f"M{i:02d} | "
            f"R={measurement['range']:7.2f} m | "
            f"V={measurement['velocity']:7.2f} m/s | "
            f"Az={measurement['azimuth']:7.2f} deg | "
            f"El={measurement['elevation']:7.2f} deg | "
            f"XYZ=("
            f"{measurement['x']:7.2f}, "
            f"{measurement['y']:7.2f}, "
            f"{measurement['z']:7.2f}) | "
            f"Q={measurement['quality_score']:.2f} | "
            f"SNR={measurement['cfar_snr_db']:6.2f} dB"
        )


# ============================================================
# GROUND-TRUTH ASSOCIATION FOR EVALUATION ONLY
# ============================================================

def associate_detections(
    drones,
    detections,
    max_range_error=5.0,
    max_velocity_error=3.0,
):
    """
    Match detections to simulated drones for offline evaluation.

    This function is not used by the radar-only tracker.
    """

    matches = []
    used_detections = set()

    for drone in drones:
        best_match = None
        best_cost = np.inf

        for index, detection in enumerate(detections):
            if index in used_detections:
                continue

            range_error = abs(
                float(detection["range"]) - drone.range
            )

            velocity_error = abs(
                float(detection["velocity"])
                - drone.radial_velocity
            )

            if range_error > max_range_error:
                continue

            if velocity_error > max_velocity_error:
                continue

            cost = range_error + velocity_error

            if cost < best_cost:
                best_cost = cost
                best_match = (
                    index,
                    detection,
                    range_error,
                    velocity_error,
                )

        if best_match is not None:
            index, detection, range_error, velocity_error = best_match

            used_detections.add(index)

            matches.append((
                drone,
                detection,
                range_error,
                velocity_error,
            ))

    return matches


# ============================================================
# GROUND-TRUTH VALIDATION
# ============================================================

def validate_against_ground_truth(drones, detections):
    matches = associate_detections(drones, detections)

    print("\n" + "-" * 40)
    print("GROUND TRUTH VS RADAR")
    print("-" * 40)
    print(f"Matched targets: {len(matches)} / {len(drones)}")

    for drone, detection, range_error, velocity_error in matches:
        print(
            f"\n{drone.drone_id} | "
            f"Radar Range={detection['range']:.2f} m | "
            f"True Range={drone.range:.2f} m | "
            f"Range Error={range_error:.3f} m | "
            f"Radar Velocity={detection['velocity']:.2f} m/s | "
            f"True Velocity={drone.radial_velocity:.2f} m/s | "
            f"Velocity Error={velocity_error:.3f} m/s"
        )

    return matches


# ============================================================
# IDEAL MIMO ANGLE VALIDATION
# ============================================================

def run_mimo_angle_test(drones, params):
    print("\n" + "=" * 80)
    print("IDEAL MIMO ANGLE VALIDATION")
    print("=" * 80)

    wavelength = params.c / params.fc
    azimuth_errors = []
    elevation_errors = []

    for i, drone in enumerate(drones):
        snapshot = generate_mimo_snapshot(
            drone.position,
            wavelength,
            num_rows=NUM_ROWS,
            num_columns=NUM_COLUMNS,
            noise_power=0.01,
            seed=100 + i,
        )

        estimated_azimuth, estimated_elevation, _ = estimate_angles(
            snapshot,
            wavelength,
            num_angle_fft=256,
        )

        azimuth_error = abs(estimated_azimuth - drone.azimuth)
        elevation_error = abs(estimated_elevation - drone.elevation)

        azimuth_errors.append(azimuth_error)
        elevation_errors.append(elevation_error)

        print(
            f"{drone.drone_id} | "
            f"True Az={drone.azimuth:7.2f} deg | "
            f"Est Az={estimated_azimuth:7.2f} deg | "
            f"Az Error={azimuth_error:6.3f} deg | "
            f"True El={drone.elevation:7.2f} deg | "
            f"Est El={estimated_elevation:7.2f} deg | "
            f"El Error={elevation_error:6.3f} deg"
        )

    if azimuth_errors:
        print(
            f"\nMean Azimuth Error = "
            f"{np.mean(azimuth_errors):.3f} deg"
        )
        print(
            f"Maximum Azimuth Error = "
            f"{np.max(azimuth_errors):.3f} deg"
        )
        print(
            f"Mean Elevation Error = "
            f"{np.mean(elevation_errors):.3f} deg"
        )
        print(
            f"Maximum Elevation Error = "
            f"{np.max(elevation_errors):.3f} deg"
        )


# ============================================================
# 3D TRACKING VISUALIZATION
# ============================================================

def plot_tracking(drones_history, tracks_history):
    fig = plt.figure(figsize=(13, 8))
    ax = fig.add_subplot(111, projection="3d")

    # --------------------------------------------------------
    # True drone trajectories (evaluation reference)
    # --------------------------------------------------------

    if drones_history:
        number_of_drones = len(drones_history[0])

        for drone_index in range(number_of_drones):
            positions = np.array([
                frame[drone_index]
                for frame in drones_history
            ])

            ax.plot(
                positions[:, 0],
                positions[:, 1],
                positions[:, 2],
                linestyle="--",
                linewidth=1.4,
                label=f"True D{drone_index + 1}",
            )

    # --------------------------------------------------------
    # Build a history of confirmed radar tracks only
    # --------------------------------------------------------

    confirmed_history = {}

    for frame_tracks in tracks_history:
        for track in frame_tracks:
            if not track.confirmed:
                continue

            track_id = track.track_id

            if track_id not in confirmed_history:
                confirmed_history[track_id] = []

            confirmed_history[track_id].append(
                track.position.copy()
            )

    for track_id, points in sorted(confirmed_history.items()):
        positions = np.asarray(points, dtype=float)

        if len(positions) < 2:
            continue

        ax.plot(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            linewidth=2.2,
            label=f"Radar Track {track_id}",
        )

        ax.scatter(
            positions[-1, 0],
            positions[-1, 1],
            positions[-1, 2],
            s=35,
        )

    # Radar origin
    ax.scatter(
        0.0, 0.0, 0.0,
        marker="^",
        s=100,
        label="Radar",
    )

    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")
    ax.set_zlabel("Z / m")
    ax.set_title("FMCW Radar 3D Multi-Target Tracking")

    ax.set_xlim(-60, 60)
    ax.set_ylim(0, 230)
    ax.set_zlim(0, 90)

    ax.view_init(elev=25, azim=-60)

    ax.legend(
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig(
        os.path.join("results", "3d_multi_target_tracking.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.show()


def plot_cognitive_history(history):
    """Plot controller-selected settings over the 20-frame run."""
    if not history:
        return
    import pandas as pd

    rows = []
    for frame_no, item in enumerate(history, start=1):
        rows.append({"frame": frame_no, **item["decision"]})
    data = pd.DataFrame(rows)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(data["frame"], data["bandwidth_hz"] / 1e6, marker="o")
    axes[0, 0].set_ylabel("Bandwidth (MHz)")
    axes[0, 0].set_title("Adaptive FMCW Bandwidth")
    axes[0, 1].semilogy(data["frame"], data["pfa"], marker="o")
    axes[0, 1].set_ylabel("CFAR Pfa")
    axes[0, 1].set_title("Adaptive CFAR Threshold Setting")
    axes[1, 0].plot(data["frame"], data["snr_db"], marker="o")
    axes[1, 0].set_ylabel("Simulation SNR (dB)")
    axes[1, 0].set_title("Receiver SNR Stress Setting")
    axes[1, 1].plot(data["frame"], data["clutter_power"], marker="o")
    axes[1, 1].set_ylabel("Clutter power")
    axes[1, 1].set_title("Clutter Stress Setting")
    for axis in axes.flat:
        axis.set_xlabel("Frame")
        axis.grid(True, alpha=0.3)
    fig.suptitle("Cognitive Radar Parameter Decisions")
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig(
        os.path.join("results", "cognitive_parameter_adaptation.png"),
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# RADAR-ONLY MULTI-FRAME TRACKING
# ============================================================

def run_multi_frame_tracking(
    drones,
    params,
    num_frames=20,
    dt=0.1,
):
    tracker = MultiTargetTracker(
        position_gate=7.0,
        velocity_gate=4.0,
        max_tentative_misses=1,
        max_confirmed_misses=4,
        confirmation_hits=4,
        dt=dt,
    )

    drones_history = []
    tracks_history = []
    controller = CognitiveRadarController(
        nominal_bandwidth_hz=params.bandwidth,
        nominal_pfa=1e-5,
        nominal_clutter_power=0.01,
        nominal_snr_db=15.0,
    )

    print("\n" + "=" * 80)
    print("RADAR-ONLY MULTI-FRAME TRACKING")
    print("=" * 80)

    for frame_index in range(num_frames):

        # Move simulated drones before generating each new frame.
        if frame_index > 0:
            for drone in drones:
                drone.update(dt)

        # Save truth for evaluation and plotting only.
        drones_history.append([
            drone.position.copy()
            for drone in drones
        ])

        # Generate the ideal virtual-array MIMO frame.
        clean_frame = generate_multi_target_mimo_frame(
            params,
            drones,
            NUM_ROWS,
            NUM_COLUMNS,
        )

        # Add noise and clutter.
        # Controller settings selected after the previous frame are used here.
        active_decision = controller.history[-1]["decision"] if controller.history else None
        active_snr = active_decision["snr_db"] if active_decision else 15.0
        active_clutter = active_decision["clutter_power"] if active_decision else 0.01
        active_pfa = active_decision["pfa"] if active_decision else 1e-5

        received_frame = apply_environment(
            clean_frame,
            snr_db=active_snr,
            clutter_power=active_clutter,
            seed=1000 + frame_index,
        )

        # Process all array channels.
        rd_cube = process_mimo_frame(
            received_frame,
            params,
        )

        # Use channel 0 for initial CFAR detection.
        rd_map = rd_cube[:, :, 0]

        (
            detections,
            detection_mask,
            threshold,
            limited_rd_map,
            limited_range_axis,
            velocity_axis,
        ) = detect_targets(rd_map, params, pfa=active_pfa)

        # Detection quality validation.
        valid_detections, rejected_detections = validate_detections(
            detections,
            minimum_quality=0.35,
        )

        # Convert detections to radar-derived XYZ measurements.
        measurements = detections_to_measurements(
            valid_detections,
            rd_cube,
            params,
        )

        if frame_index == 0:
            print(f"\nDetection clusters: {len(detections)}")
            print(f"Valid detections: {len(valid_detections)}")
            print(f"Rejected detections: {len(rejected_detections)}")

            print_measurements(
                measurements,
                frame_number=frame_index + 1,
            )

            print("\nMIMO 3D CHECK:")
            for measurement in measurements:
                print(
                    f"Az={measurement['azimuth']:7.2f} deg | "
                    f"El={measurement['elevation']:7.2f} deg | "
                    f"XYZ=("
                    f"{measurement['x']:7.2f}, "
                    f"{measurement['y']:7.2f}, "
                    f"{measurement['z']:7.2f})"
                )

        # IMPORTANT:
        # The tracker receives radar measurements only.
        # No drone ground-truth position is passed to it.
        tracks = tracker.update(measurements)

        # Cognitive feedback uses radar-side metrics only. Ground truth is
        # deliberately excluded. Rejected/cluster ratio is a proxy for clutter
        # pressure, not a measured statistical false-alarm probability.
        confirmed_now = tracker.get_confirmed_tracks()
        tentative_now = tracker.get_tentative_tracks()
        rejected_count = len(rejected_detections)
        mean_snr = float(np.mean([
            d.get("cfar_snr_db", 0.0) for d in valid_detections
        ])) if valid_detections else 0.0
        clutter_pressure = rejected_count / max(
            1, len(valid_detections) + rejected_count
        )
        missed_count = sum(
            1 for track in tracker.tracks
            if track.confirmed and track.misses > 0
        )
        cognitive_metrics = RadarMetrics(
            detections=len(valid_detections),
            confirmed_tracks=len(confirmed_now),
            tentative_tracks=len(tentative_now),
            rejected_detections=rejected_count,
            mean_cfar_snr_db=mean_snr,
            estimated_false_alarm_ratio=clutter_pressure,
            missed_track_count=missed_count,
            environment_snr_db=active_snr,
        )
        decision = controller.update(cognitive_metrics)
        controller.apply_to_parameters(params, decision)
        print(
            f"COGNITIVE | Mode={decision.mode} | "
            f"Next BW={decision.bandwidth_hz/1e6:.1f} MHz | "
            f"Next Pfa={decision.pfa:.1e} | "
            f"Next SNR={decision.snr_db:.1f} dB | "
            f"Next clutter={decision.clutter_power:.4f} | "
            f"Reason={decision.reason}"
        )

        # Evaluate the radar-only tracks against simulated ground truth.
        # Ground truth is used only for scoring, never for track updates.
        report = evaluate_tracking_frame(
            tracks=tracks,
            drones=drones,
        )
        print_tracking_evaluation(
            frame_number=frame_index + 1,
            report=report,
        )

        print("\nTRACK DIAGNOSTIC:")
        for track in tracker.tracks:
            p = track.position
            print(
                f"ID={track.track_id:02d} | "
                f"Confirmed={track.confirmed} | "
                f"Hits={track.hits} | "
                f"Misses={track.misses} | "
                f"XYZ=({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f})"
            )
        # Preserve each frame's track states for plotting.
        tracks_history.append(copy.deepcopy(tracks))

        confirmed_tracks = tracker.get_confirmed_tracks()
        tentative_tracks = tracker.get_tentative_tracks()

        print(
            f"Frame {frame_index + 1:02d} | "
            f"Detections={len(measurements):2d} | "
            f"Tracks={len(tracks):2d} | "
            f"Confirmed={len(confirmed_tracks):2d} | "
            f"Tentative={len(tentative_tracks):2d}"
        )

        for track in confirmed_tracks:
            position = track.position

            print(
                f"   T{track.track_id:02d} | "
                f"XYZ=("
                f"{position[0]:7.2f}, "
                f"{position[1]:7.2f}, "
                f"{position[2]:7.2f}) | "
                f"Radial V={track.radial_velocity:7.2f} m/s | "
                f"Estimated Speed={track.speed():6.2f} m/s | "
                f"Hits={track.hits:2d} | "
                f"Misses={track.misses}"
            )

    # Save the cognitive decision history for analysis and report evidence.
    import csv
    import json
    log_path = "cognitive_decisions.csv"
    with open(log_path, "w", newline="", encoding="utf-8") as csv_file:
        rows = []
        for frame_no, item in enumerate(controller.history, start=1):
            row = {"frame": frame_no, **item["metrics"], **item["decision"]}
            rows.append(row)
        if rows:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    with open("cognitive_decisions.json", "w", encoding="utf-8") as json_file:
        json.dump(controller.history, json_file, indent=2)
    print(f"\nSaved cognitive decision history: {log_path}")
    plot_cognitive_history(controller.history)

    return drones_history, tracks_history


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():
    print("-" * 40)
    print("MULTI-TARGET FMCW RADAR TEST")
    print("-" * 40)

    params = RadarParameters()
    drones = create_default_swarm()

    print(f"Number of drones: {len(drones)}")

    # --------------------------------------------------------
    # Initial simulated target information
    # --------------------------------------------------------

    for i, drone in enumerate(drones):
        print(
            f"\nDrone {i + 1:02d} | "
            f"Range = {drone.range:7.2f} m | "
            f"Velocity = {drone.radial_velocity:8.2f} m/s"
        )

    # --------------------------------------------------------
    # Single-channel FMCW detection test
    # --------------------------------------------------------

    clean_signal = generate_multi_target_frame(
        params,
        drones,
    )

    print(f"\nCombined IQ frame: {clean_signal.shape}")

    received_signal = apply_environment(
        clean_signal,
        snr_db=15.0,
        clutter_power=0.01,
        seed=42,
    )

    _, rd_map = process_single_channel(
        received_signal,
        params,
    )

    (
        detections,
        detection_mask,
        threshold,
        limited_rd_map,
        limited_range_axis,
        velocity_axis,
    ) = detect_targets(rd_map, params)

    print("\n" + "-" * 40)
    print("CFAR RESULT")
    print("-" * 40)
    print(f"Detection cells: {int(np.sum(detection_mask))}")

    print("\n" + "-" * 40)
    print("TARGET LIST")
    print("-" * 40)
    print(f"Targets detected: {len(detections)}")

    for detection in detections:
        print(
            f"Target {detection['target_id']:02d} | "
            f"Range = {detection['range']:8.2f} m | "
            f"Velocity = {detection['velocity']:9.2f} m/s | "
            f"Cells = {detection['cells']:2d} | "
            f"Peak = {detection['magnitude']:8.2f} | "
            f"CFAR SNR = {detection['cfar_snr_db']:7.2f} dB"
        )

    # Offline validation only.
    validate_against_ground_truth(
        drones,
        detections,
    )

    # Independent ideal-array angle sanity check.
    run_mimo_angle_test(
        drones,
        params,
    )

    # Radar-only tracking over multiple frames.
    drones_history, tracks_history = run_multi_frame_tracking(
        drones,
        params,
        num_frames=20,
        dt=0.1,
    )

    # Plot saved historical track states.
    plot_tracking(
        drones_history,
        tracks_history,
    )


if __name__ == "__main__":
    main()
