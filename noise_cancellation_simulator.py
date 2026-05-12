"""
Noise Cancellation Simulator
Math Project — Defining a Problem

Demonstrates the Discrete Fourier Transform (DFT) threshold method
for separating signal from noise in audio processing.

Core equation:
    X_clean[k] = X[k]  if |X[k]| > theta
    X_clean[k] = 0     if |X[k]| <= theta

Run: python noise_cancellation_simulator.py
Requires: pip install matplotlib numpy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider
from matplotlib.patches import FancyArrowPatch


# ── Simulation parameters ─────────────────────────────────────────────────────

SAMPLE_RATE = 1000   # samples per second (Hz)
DURATION    = 0.05   # seconds of audio to simulate
N           = int(SAMPLE_RATE * DURATION)  # total number of samples
t           = np.linspace(0, DURATION, N, endpoint=False)

INIT = dict(
    voice_freq  = 220,   # Hz — typical vocal fundamental
    voice_amp   = 0.80,
    noise_freq  = 60,    # Hz — classic mains hum
    noise_amp   = 0.20,
    threshold   = 0.30,
)


# ── DFT helpers ───────────────────────────────────────────────────────────────

def build_signal(voice_freq, voice_amp, noise_freq, noise_amp):
    """Construct mixed time-domain signal: voice + background noise."""
    voice = voice_amp * np.sin(2 * np.pi * voice_freq * t)
    noise = noise_amp * np.sin(2 * np.pi * noise_freq * t)
    return voice, noise, voice + noise


def apply_dft_threshold(mixed_signal, threshold):
    """
    Apply the DFT threshold rule.

    Steps:
      1. DFT  →  frequency domain  X[k]
      2. Zero out components where |X[k]| <= theta
      3. Inverse DFT  →  cleaned time-domain signal
    """
    X = np.fft.rfft(mixed_signal)           # X[k] — complex amplitudes
    amplitudes = np.abs(X) / (N / 2)        # normalise to [0, 1] scale

    # Threshold decision: X_clean[k] = X[k] if |X[k]| > theta, else 0
    X_clean = np.where(amplitudes > threshold, X, 0)

    cleaned = np.fft.irfft(X_clean, n=N)    # back to time domain
    return X, X_clean, amplitudes, cleaned


def snr(signal_amp, noise_amp):
    """Signal-to-noise ratio in dB."""
    if noise_amp == 0:
        return float('inf')
    return 20 * np.log10(signal_amp / noise_amp)


# ── Figure layout ─────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(13, 8), facecolor='#0f0f0f')
fig.canvas.manager.set_window_title('Noise Cancellation Simulator — DFT Threshold Method')

gs = gridspec.GridSpec(
    3, 3,
    figure=fig,
    left=0.07, right=0.97,
    top=0.88,  bottom=0.30,
    hspace=0.55, wspace=0.35
)

ax_raw     = fig.add_subplot(gs[0, :])   # raw mixed waveform (full width)
ax_freq    = fig.add_subplot(gs[1, :2])  # frequency spectrum
ax_thresh  = fig.add_subplot(gs[1, 2])   # threshold bar comparison
ax_clean   = fig.add_subplot(gs[2, :])   # cleaned output waveform

DARK   = '#0f0f0f'
MID    = '#1a1a1a'
BORDER = '#333333'
TEXT   = '#cccccc'
DIM    = '#666666'
GREEN  = '#1DB954'   # voice / clean signal
RED    = '#E24B4A'   # noise / removed
AMBER  = '#EF9F27'   # threshold line
BLUE   = '#378ADD'   # mixed signal

for ax in [ax_raw, ax_freq, ax_thresh, ax_clean]:
    ax.set_facecolor(MID)
    ax.tick_params(colors=DIM, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)

# ── Slider area ───────────────────────────────────────────────────────────────

slider_specs = [
    ('voice_freq',  'Voice freq (Hz)',    80,   500,  INIT['voice_freq'],  1),
    ('voice_amp',   'Voice amplitude',    0.05, 1.0,  INIT['voice_amp'],   0.01),
    ('noise_freq',  'Noise freq (Hz)',    20,   300,  INIT['noise_freq'],  1),
    ('noise_amp',   'Noise amplitude',    0.01, 0.60, INIT['noise_amp'],   0.01),
    ('threshold',   'Threshold \u03b8',   0.01, 0.80, INIT['threshold'],   0.01),
]

sliders = {}
slider_bottom = 0.04
slider_gap    = 0.042

for i, (key, label, vmin, vmax, vinit, vstep) in enumerate(slider_specs):
    bottom = slider_bottom + i * slider_gap
    ax_sl  = fig.add_axes([0.18, bottom, 0.65, 0.022], facecolor='#222222')
    sl     = Slider(ax_sl, '', vmin, vmax, valinit=vinit, valstep=vstep,
                    color=AMBER if key == 'threshold' else '#444444',
                    track_color='#222222')
    sl.label.set_visible(False)
    sl.valtext.set_color(TEXT)
    sl.valtext.set_fontsize(8)
    fig.text(0.06, bottom + 0.005, label, ha='left', va='center',
             color=TEXT, fontsize=8)
    sliders[key] = sl


# ── Stats panel (text objects updated each frame) ─────────────────────────────

stat_x = 0.012
stats_y_start = 0.24

stat_labels = ['Voice passes threshold', 'Noise passes threshold',
               'SNR before', 'SNR after', 'Freq separation', 'Overlap risk']
stat_texts = {}

fig.text(stat_x, stats_y_start + 0.015, 'RESULTS', color=DIM,
         fontsize=7, fontweight='bold', transform=fig.transFigure)

for i, lbl in enumerate(stat_labels):
    y = stats_y_start - 0.005 - i * 0.028
    fig.text(stat_x, y, lbl + ':', color=DIM, fontsize=7.5,
             transform=fig.transFigure)
    stat_texts[lbl] = fig.text(stat_x + 0.13, y, '—', color=TEXT,
                                fontsize=7.5, fontweight='bold',
                                transform=fig.transFigure)

verdict_text = fig.text(0.005, 0.007, '', color=TEXT, fontsize=8,
                         transform=fig.transFigure, wrap=True,
                         style='italic')


# ── Main draw function ────────────────────────────────────────────────────────

def draw(val=None):
    vf  = sliders['voice_freq'].val
    va  = sliders['voice_amp'].val
    nf  = sliders['noise_freq'].val
    na  = sliders['noise_amp'].val
    th  = sliders['threshold'].val

    voice, noise, mixed = build_signal(vf, va, nf, na)
    X, X_clean, amplitudes, cleaned = apply_dft_threshold(mixed, th)

    freqs = np.fft.rfftfreq(N, 1 / SAMPLE_RATE)

    v_pass = va > th
    n_pass = na > th

    snr_before = snr(va, na)
    snr_after  = snr(va, 0) if not n_pass else snr(va, na)
    freq_sep   = abs(vf - nf)

    # ── Plot: raw waveform ────────────────────────────────────────────────────
    ax_raw.cla()
    ax_raw.set_facecolor(MID)
    ax_raw.plot(t * 1000, voice, color=GREEN, lw=0.8, alpha=0.6, label='Voice')
    ax_raw.plot(t * 1000, noise, color=RED,   lw=0.8, alpha=0.6, label='Noise')
    ax_raw.plot(t * 1000, mixed, color=BLUE,  lw=1.2, label='Mixed (mic input)')
    ax_raw.set_title('Raw Mic Input  —  x[n] = voice + noise',
                     color=TEXT, fontsize=9, pad=4)
    ax_raw.set_ylabel('Amplitude', color=DIM, fontsize=8)
    ax_raw.set_xlabel('Time (ms)', color=DIM, fontsize=8)
    ax_raw.tick_params(colors=DIM, labelsize=7)
    ax_raw.legend(fontsize=7, loc='upper right',
                  facecolor='#1a1a1a', edgecolor=BORDER, labelcolor=TEXT)
    for sp in ax_raw.spines.values(): sp.set_edgecolor(BORDER)

    # ── Plot: frequency spectrum ──────────────────────────────────────────────
    ax_freq.cla()
    ax_freq.set_facecolor(MID)
    mask = freqs <= 600
    bar_colors = np.where(amplitudes[mask] > th, GREEN, RED)
    ax_freq.bar(freqs[mask], amplitudes[mask], width=2,
                color=bar_colors, alpha=0.85)
    ax_freq.axhline(th, color=AMBER, lw=1.2, ls='--', label=f'\u03b8 = {th:.2f}')
    ax_freq.set_title('DFT Frequency Spectrum  —  |X[k]|',
                      color=TEXT, fontsize=9, pad=4)
    ax_freq.set_xlabel('Frequency (Hz)', color=DIM, fontsize=8)
    ax_freq.set_ylabel('Normalised amplitude', color=DIM, fontsize=8)
    ax_freq.tick_params(colors=DIM, labelsize=7)
    ax_freq.legend(fontsize=7, loc='upper right',
                   facecolor='#1a1a1a', edgecolor=BORDER, labelcolor=TEXT)
    ax_freq.set_ylim(0, 1.05)
    for sp in ax_freq.spines.values(): sp.set_edgecolor(BORDER)

    # ── Plot: threshold bar ───────────────────────────────────────────────────
    ax_thresh.cla()
    ax_thresh.set_facecolor(MID)
    bars = ax_thresh.bar(
        ['Noise\n' + str(int(nf)) + ' Hz', 'Voice\n' + str(int(vf)) + ' Hz',
         '\u03b8 threshold'],
        [na, va, th],
        color=[RED if n_pass else '#2a5c50', GREEN if v_pass else '#5c2a2a', AMBER],
        width=0.5, alpha=0.9
    )
    ax_thresh.set_title('Amplitude vs Threshold', color=TEXT, fontsize=9, pad=4)
    ax_thresh.set_ylabel('Amplitude', color=DIM, fontsize=8)
    ax_thresh.tick_params(colors=DIM, labelsize=7)
    ax_thresh.set_ylim(0, 1.05)
    for sp in ax_thresh.spines.values(): sp.set_edgecolor(BORDER)

    # ── Plot: cleaned waveform ────────────────────────────────────────────────
    ax_clean.cla()
    ax_clean.set_facecolor(MID)
    ax_clean.plot(t * 1000, cleaned, color=GREEN, lw=1.2,
                  label='Cleaned signal  x_clean[n]')
    ax_clean.plot(t * 1000, voice, color=GREEN, lw=0.6,
                  alpha=0.3, ls='--', label='Original voice (reference)')
    ax_clean.set_title('Output After Threshold Filter  —  x_clean[n]',
                       color=TEXT, fontsize=9, pad=4)
    ax_clean.set_ylabel('Amplitude', color=DIM, fontsize=8)
    ax_clean.set_xlabel('Time (ms)', color=DIM, fontsize=8)
    ax_clean.tick_params(colors=DIM, labelsize=7)
    ax_clean.legend(fontsize=7, loc='upper right',
                    facecolor='#1a1a1a', edgecolor=BORDER, labelcolor=TEXT)
    for sp in ax_clean.spines.values(): sp.set_edgecolor(BORDER)

    # ── Update stats ──────────────────────────────────────────────────────────
    stat_texts['Voice passes threshold'].set_text('YES' if v_pass else 'NO')
    stat_texts['Voice passes threshold'].set_color(GREEN if v_pass else RED)

    stat_texts['Noise passes threshold'].set_text('YES' if n_pass else 'NO')
    stat_texts['Noise passes threshold'].set_color(RED if n_pass else GREEN)

    stat_texts['SNR before'].set_text(
        f'{snr_before:.1f} dB' if snr_before != float('inf') else 'inf dB')

    stat_texts['SNR after'].set_text(
        'inf dB' if snr_after == float('inf') else f'{snr_after:.1f} dB')

    stat_texts['Freq separation'].set_text(f'{freq_sep:.0f} Hz')

    if freq_sep < 40:
        risk, rc = 'HIGH', RED
    elif freq_sep < 100:
        risk, rc = 'MEDIUM', AMBER
    else:
        risk, rc = 'LOW', GREEN
    stat_texts['Overlap risk'].set_text(risk)
    stat_texts['Overlap risk'].set_color(rc)

    # ── Verdict ───────────────────────────────────────────────────────────────
    if not v_pass:
        v = 'Threshold is too high — voice is being cut alongside noise. Lower \u03b8.'
    elif n_pass:
        v = 'Noise is still passing. Raise \u03b8 — but keep voice above the threshold.'
    else:
        v = 'Clean result: voice passes, noise zeroed out. This is the sweet spot.'
    if freq_sep < 40:
        v += '  Warning: frequencies are very close — collateral damage likely.'
    verdict_text.set_text(v)

    fig.canvas.draw_idle()


# ── Connect sliders ───────────────────────────────────────────────────────────

for sl in sliders.values():
    sl.on_changed(draw)


# ── Title & equation ──────────────────────────────────────────────────────────

fig.text(0.5, 0.965,
         'Noise Cancellation Simulator — DFT Threshold Method',
         ha='center', va='top', color=TEXT, fontsize=12, fontweight='bold')

fig.text(0.5, 0.943,
         r'$X_{clean}[k] = X[k]$ if $|X[k]| > \theta$,  else $0$   '
         r'$\longrightarrow$   apply Inverse DFT  $\longrightarrow$  $x_{clean}[n]$',
         ha='center', va='top', color=DIM, fontsize=9)


# ── Initial draw & show ───────────────────────────────────────────────────────

draw()
plt.show()
