import numpy as np
import matplotlib.pyplot as plt

from radar.parameters import RadarParameters
from radar.target_echo import generate_target_frame
from radar.environment import apply_environment

from dsp.range_fft import range_fft
from dsp.doppler_fft import doppler_fft

from dsp.range_doppler import (
    create_range_axis,
    create_velocity_axis
)

from dsp.cfar import ca_cfar_2d


# ==================================================
# RADAR CONFIGURATION
# ==================================================

params = RadarParameters()


# ==================================================
# SIMULATED DRONE
# ==================================================

target_range = 50.0
target_velocity = 10.0


print("--------------------------------")
print("COGNITIVE FMCW RADAR SIMULATOR")
print("--------------------------------")

print(
    f"True Range     : {target_range:.2f} m"
)

print(
    f"True Velocity  : {target_velocity:.2f} m/s"
)


# ==================================================
# GENERATE FMCW TARGET FRAME
# ==================================================

frame = generate_target_frame(
    params,
    target_range,
    target_velocity,
    amplitude=1.0
)

print(
    "Radar frame shape:",
    frame.shape
)


# ==================================================
# ENVIRONMENT
# ==================================================

frame = apply_environment(
    frame,
    snr_db=15.0,
    clutter_power=0.01,
    seed=42
)


# ==================================================
# RANGE FFT
# ==================================================

range_data = np.zeros(
    (
        params.doppler_fft_size,
        params.range_fft_size
    ),
    dtype=np.complex128
)


print(
    "Range data dtype:",
    range_data.dtype
)

print(
    "Range data complex:",
    np.iscomplexobj(range_data)
)


for chirp in range(
    params.doppler_fft_size
):

    range_data[chirp] = range_fft(
        frame[chirp],
        params.range_fft_size
    )


print(
    "Range data shape:",
    range_data.shape
)


# ==================================================
# DOPPLER FFT
# ==================================================

rd_map = doppler_fft(
    range_data,
    params.doppler_fft_size
)


print(
    "Range-Doppler map shape:",
    rd_map.shape
)


# ==================================================
# RANGE AND VELOCITY AXES
# ==================================================

range_axis = create_range_axis(
    params
)

velocity_axis = create_velocity_axis(
    params
)


# ==================================================
# OPERATIONAL RANGE LIMIT
# ==================================================

valid_range = (
    (range_axis >= 0) &
    (range_axis <= params.max_range)
)


rd_map_valid = rd_map[
    :,
    valid_range
]


range_axis_valid = range_axis[
    valid_range
]


print(
    f"Operational range: "
    f"{range_axis_valid[0]:.2f} - "
    f"{range_axis_valid[-1]:.2f} m"
)


# ==================================================
# 2D CA-CFAR
# ==================================================

detection_mask, cfar_threshold = ca_cfar_2d(
    rd_map_valid,

    training_doppler=4,
    training_range=8,

    guard_doppler=2,
    guard_range=2,

    pfa=1e-5
)


print()
print("--------------------------------")
print("CFAR DETECTION")
print("--------------------------------")


detection_count = np.count_nonzero(
    detection_mask
)


print(
    "Detection cells:",
    detection_count
)


# ==================================================
# EXTRACT CFAR DETECTION
# ==================================================

if np.any(detection_mask):

    # Keep only CFAR-approved cells
    cfar_map = np.where(
        detection_mask,
        rd_map_valid,
        0
    )

    # Strongest CFAR-approved cell
    doppler_index, range_index = (
        np.unravel_index(
            np.argmax(cfar_map),
            cfar_map.shape
        )
    )

    detected_range = (
        range_axis_valid[
            range_index
        ]
    )

    detected_velocity = (
        velocity_axis[
            doppler_index
        ]
    )

    detected_magnitude = (
        rd_map_valid[
            doppler_index,
            range_index
        ]
    )

    # ----------------------------------------------
    # Accuracy
    # ----------------------------------------------

    range_error = abs(
        detected_range -
        target_range
    )

    velocity_error = abs(
        detected_velocity -
        target_velocity
    )

    print(
        f"CFAR Range    : "
        f"{detected_range:.2f} m"
    )

    print(
        f"CFAR Velocity : "
        f"{detected_velocity:.2f} m/s"
    )

    print(
        f"CFAR Magnitude: "
        f"{detected_magnitude:.2f}"
    )

    print()

    print(
        f"Range error    : "
        f"{range_error:.3f} m"
    )

    print(
        f"Velocity error : "
        f"{velocity_error:.3f} m/s"
    )

else:

    print(
        "No CFAR detections found."
    )


# ==================================================
# CFAR DETECTION MAP
# ==================================================

plt.figure(
    figsize=(10, 6)
)


plt.imshow(
    detection_mask,

    aspect="auto",

    origin="lower",

    extent=[
        range_axis_valid[0],
        range_axis_valid[-1],

        velocity_axis[0],
        velocity_axis[-1]
    ],

    interpolation="nearest"
)


plt.xlabel(
    "Range (m)"
)

plt.ylabel(
    "Radial Velocity (m/s)"
)

plt.title(
    "2D CA-CFAR Detection Map"
)


plt.xlim(
    0,
    params.max_range
)

plt.ylim(
    params.max_velocity * -1,
    params.max_velocity
)


plt.tight_layout()

plt.show()


# ==================================================
# RANGE-DOPPLER MAP
# ==================================================

rd_db = 20 * np.log10(
    rd_map_valid + 1e-12
)


# Normalize to strongest point
rd_db -= np.max(
    rd_db
)


plt.figure(
    figsize=(10, 6)
)


plt.imshow(
    rd_db,

    aspect="auto",

    origin="lower",

    extent=[
        range_axis_valid[0],
        range_axis_valid[-1],

        velocity_axis[0],
        velocity_axis[-1]
    ]
)


plt.colorbar(
    label="Magnitude (dB)"
)


plt.xlabel(
    "Range (m)"
)

plt.ylabel(
    "Radial Velocity (m/s)"
)


plt.title(
    "FMCW Radar Range-Doppler Map"
)


# True target location
plt.axvline(
    target_range,

    linestyle="--",

    linewidth=1
)

plt.axhline(
    target_velocity,

    linestyle="--",

    linewidth=1
)


plt.xlim(
    0,
    params.max_range
)

plt.ylim(
    params.max_velocity * -1,
    params.max_velocity
)


plt.tight_layout()

plt.show()