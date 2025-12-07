import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

plt.style.use("dark_background")

# -----------------------------
#   Load audio
# -----------------------------
sr, audio = wavfile.read("musicgen_out.wav")

# Convert to mono if stereo
if len(audio.shape) == 2:
    audio = audio.mean(axis=1)

# Normalize for plotting
audio = audio / np.max(np.abs(audio))

# Time axis for waveform
t = np.linspace(0, len(audio) / sr, len(audio))

# -----------------------------
#   Plot Waveform + Spectrogram
# -----------------------------
plt.figure(figsize=(12, 8))

# ---- Waveform ----
plt.subplot(2, 1, 1)
plt.plot(t, audio, c="#8B76E9")
plt.title("Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

# ---- Spectrogram ----
plt.subplot(2, 1, 2)
plt.specgram(audio, Fs=sr, NFFT=1024, noverlap=512)
plt.title("Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")

plt.tight_layout()
plt.savefig("scripts/waveform_spectrogram.png", bbox_inches="tight", dpi=300)
