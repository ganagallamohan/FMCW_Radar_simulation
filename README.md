# FMCW_Radar_simulation
# FMCW Radar Simulator

# Project Overview

A Python-based Frequency Modulated Continuous Wave (FMCW) radar simulation framework designed to demonstrate radar signal processing, target detection, range estimation, and velocity estimation.

The project implements a modular digital signal processing pipeline using FFT-based processing and Constant False Alarm Rate (CFAR) detection.

# Key Features

- FMCW radar signal simulation
- Configurable radar parameters
- Target echo generation
- Range FFT processing
- Doppler FFT processing
- Range-Doppler map generation
- Two-dimensional CA-CFAR detection
- Target range and velocity estimation
- Radar signal visualization
- Modular Python architecture

# Radar Specifications

 Parameter                     Value 
 Carrier frequency             77 GHz 
 Bandwidth                     300 MHz 
 Chirp duration                30 µs 
 Sampling frequency            40 MHz 
 Samples per chirp             1200 
 Range FFT size                2048 
 Doppler FFT size              128 
 Configured maximum range      200 m 
 Configured maximum velocity   32 m/s 
 Theoretical range resolution  Approximately 0.5 m 

# Technologies Used

- Python
- NumPy
- SciPy
- Matplotlib
- Digital Signal Processing
- Radar Signal Processing

# Signal Processing Pipeline

FMCW Signal Generation → Target Echo Simulation → Range FFT → Doppler FFT → Range-Doppler Map → CA-CFAR Detection → Target Estimation

# Installation

Install the required Python libraries:

`pip install numpy scipy matplotlib`

# Execution

Run the main Python program:

`python main.py`

# Test Scenario

- Target range: 50 m
- Target velocity: 10 m/s
- Target amplitude: 1.0

# Applications

- Automotive radar research
- Radar signal processing education
- Surveillance radar research
- Target detection and tracking research
- Defence electronics research
- Advanced driver assistance systems

# Future Improvements

- Multiple target detection
- Adaptive CFAR algorithms
- Moving Target Indication (MTI)
- Clutter suppression
- MIMO radar processing
- Angle of arrival estimation
- Cognitive radar parameter adaptation
- Real-time target tracking

# Author

B.Tech – Electronics and Communication Engineering

GITAM University, Visakhapatnam

# License

MIT License
