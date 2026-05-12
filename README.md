# Noise Cancellation Simulator 🎛️
**DFT Threshold Method — Interactive Audio Processing Simulator**

Built as an independent math study project to visualise how the Discrete Fourier Transform separates signal from noise.

## Core Equation
X_clean[k] = X[k] if |X[k]| > θ, else 0 → Inverse DFT → x_clean[n]

## What it does
- Simulates a mixed audio signal (voice + background noise)
- Applies DFT to convert to frequency domain
- Zeroes out frequency components below a threshold θ
- Reconstructs the cleaned signal via Inverse DFT
- Interactive sliders to adjust voice frequency, noise frequency, amplitude, and threshold in real time

## Tech Stack
- Python, NumPy, Matplotlib
- Interactive widgets via Matplotlib Sliders

## Run locally
```bash
pip install numpy matplotlib
python noise_cancellation_simulator.py
```
