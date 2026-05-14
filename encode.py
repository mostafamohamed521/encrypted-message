# =============================================================
#  encode.py  —  DSP Project: Audio Steganography
#  Libraries : soundfile, sounddevice, numpy, matplotlib (Sec 8)
#              librosa, SpeechRecognition              (Sec 9)
# =============================================================

import os
import threading
import tkinter as tk
from tkinter import filedialog

import numpy as np
import soundfile   as sf
import sounddevice as sd
import librosa
import speech_recognition as sr_lib
import matplotlib.pyplot        as plt
import matplotlib.gridspec      as gridspec
from matplotlib.widgets import Button, TextBox

# ── constants ──────────────────────────────────────────────────────────────────
OUTPUT_DIR  = "output"
STEGO_PATH  = os.path.join(OUTPUT_DIR, "stego.wav")
CLEAN_PATH  = os.path.join(OUTPUT_DIR, "_clean.wav")
MIC_PATH    = os.path.join(OUTPUT_DIR, "_mic.wav")
PREVIEW_SEC = 30
MIC_DUR     = 5
MIC_SR      = 44100

C = {
    "bg"     : "#1a1a2e",
    "panel"  : "#16213e",
    "card"   : "#0f3460",
    "accent" : "#e94560",
    "blue"   : "#533483",
    "green"  : "#00b4d8",
    "yellow" : "#f4a261",
    "text"   : "#eaeaea",
    "sub"    : "#a8a8b3",
    "w1"     : "#e94560",
    "w2"     : "#00b4d8",
}

# ── helpers ────────────────────────────────────────────────────────────────────

def text_to_bits(text):
    bits = []
    for ch in text:
        bits += [int(b) for b in format(ord(ch), "08b")]
    bits += [0] * 16
    return bits


def play_thread(signal, sr):
    def _run():
        sd.play(signal.astype("float32"), sr)
        sd.wait()
    threading.Thread(target=_run, daemon=True).start()


def apply_style(ax, title=""):
    ax.set_facecolor(C["panel"])
    ax.tick_params(colors=C["sub"], labelsize=7)
    ax.xaxis.label.set_color(C["sub"])
    ax.yaxis.label.set_color(C["sub"])
    for sp in ax.spines.values():
        sp.set_edgecolor(C["card"])
    if title:
        ax.set_title(title, fontsize=9, color=C["text"], pad=5, fontweight="bold")


def make_btn(ax, label, color, hover):
    ax.set_facecolor(C["bg"])
    for sp in ax.spines.values():
        sp.set_visible(False)
    btn = Button(ax, label, color=color, hovercolor=hover)
    btn.label.set_color(C["text"])
    btn.label.set_fontsize(9)
    btn.label.set_fontweight("bold")
    return btn


def set_status(ax, msg, color=None):
    ax.cla()
    ax.axis("off")
    ax.set_facecolor(C["bg"])
    ax.text(0.5, 0.5, msg, ha="center", va="center",
            fontsize=9, color=color or C["sub"],
            transform=ax.transAxes, wrap=True)


def browse_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
    )
    root.destroy()
    return path


# ── core: noise reduction — Sec 9 Spectral Subtraction ────────────────────────

def reduce_noise(song_path):
    y, sr     = librosa.load(song_path, sr=22050, mono=True, duration=60)
    D         = librosa.stft(y)
    magnitude = np.abs(D)
    noise     = np.mean(magnitude[:10])
    mag_clean = np.maximum(magnitude - noise, 0)
    D_clean   = mag_clean * np.exp(1j * np.angle(D))
    y_clean   = librosa.istft(D_clean)
    return y_clean, sr


# ── core: hide message — Sec 8 LSB ────────────────────────────────────────────

def hide_message(y_clean, sr, message):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sf.write(CLEAN_PATH, y_clean, sr)

    data, sr2 = sf.read(CLEAN_PATH, dtype="int16")
    stereo    = data.ndim == 2
    channel   = data[:, 0].copy() if stereo else data.copy()

    bits = text_to_bits(message)
    if len(bits) > len(channel):
        return None, None, None, "Message too long."

    stego = channel.copy()
    for i, bit in enumerate(bits):
        stego[i] = (stego[i] & ~1) | bit

    if stereo:
        result = data.copy()
        result[:, 0] = stego
        sf.write(STEGO_PATH, result, sr2)
    else:
        sf.write(STEGO_PATH, stego, sr2)

    n      = int(PREVIEW_SEC * sr2)
    orig_f = channel[:n].astype("float32") / 32768
    steg_f = stego[:n].astype("float32")   / 32768
    t      = np.linspace(0, n / sr2, n)
    return orig_f, steg_f, t, None


# ── core: mic record + speech-to-text — Sec 8 + Sec 9 ────────────────────────

def record_mic():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    audio = sd.rec(int(MIC_DUR * MIC_SR),
                   samplerate=MIC_SR, channels=1, dtype="int16")
    sd.wait()
    sf.write(MIC_PATH, audio, MIC_SR)
    recognizer = sr_lib.Recognizer()
    with sr_lib.AudioFile(MIC_PATH) as source:
        data = recognizer.record(source)
    try:
        return recognizer.recognize_google(data)
    except sr_lib.UnknownValueError:
        return "Could not recognize speech"


# ── UI ─────────────────────────────────────────────────────────────────────────

def run():
    state = {"orig": None, "stego": None, "sr": None, "song_path": ""}

    fig = plt.figure(figsize=(13, 10))
    fig.patch.set_facecolor(C["bg"])
    fig.suptitle("Audio Steganography  —  Encode",
                 fontsize=14, fontweight="bold", color=C["text"], y=0.98)

    gs = gridspec.GridSpec(
        7, 3,
        height_ratios=[0.8, 0.8, 0.65, 0.55, 0.45, 5.5, 5.5],
        width_ratios=[2.5, 1.2, 1.2],
        hspace=0.6, wspace=0.3,
        top=0.93, bottom=0.05, left=0.07, right=0.97
    )

    # ── row 0: song path display + browse button ──────────────────────────────
    ax_path = fig.add_subplot(gs[0, :2])
    ax_path.set_facecolor(C["panel"])
    for sp in ax_path.spines.values():
        sp.set_edgecolor(C["card"])
        sp.set_linewidth(1.2)
    ax_path.axis("off")
    path_text = ax_path.text(0.02, 0.5, "No file selected",
                              va="center", fontsize=9,
                              color=C["sub"], transform=ax_path.transAxes)

    ax_browse = fig.add_subplot(gs[0, 2])
    btn_browse = make_btn(ax_browse, "📂  Browse Song", C["blue"], "#7b52ab")

    # ── row 1: message box + mic button ───────────────────────────────────────
    ax_msg = fig.add_subplot(gs[1, :2])
    ax_msg.set_facecolor(C["panel"])
    tb_msg = TextBox(ax_msg, "  Message  ",
                     initial="Hello, this is a hidden DSP message.",
                     color=C["panel"], hovercolor=C["card"], label_pad=0.01)
    tb_msg.label.set_color(C["sub"])
    tb_msg.label.set_fontsize(9)
    tb_msg.text_disp.set_color(C["text"])
    tb_msg.text_disp.set_fontsize(9)

    ax_mic = fig.add_subplot(gs[1, 2])
    btn_mic = make_btn(ax_mic, "🎙  Record Mic", C["blue"], "#7b52ab")

    # ── row 2: encode button (full width) ─────────────────────────────────────
    ax_enc = fig.add_subplot(gs[2, :])
    btn_enc = make_btn(ax_enc,
                       "🔒   Apply Noise Reduction  &  Hide Message  →  Save stego.wav",
                       C["accent"], "#c73652")

    # ── row 3: play buttons ───────────────────────────────────────────────────
    ax_p1 = fig.add_subplot(gs[3, 0])
    btn_p1 = make_btn(ax_p1, "▶  Play Original", C["card"], "#1a4a7a")

    ax_p2 = fig.add_subplot(gs[3, 1])
    btn_p2 = make_btn(ax_p2, "▶  Play Stego", C["card"], "#1a4a7a")

    ax_p3 = fig.add_subplot(gs[3, 2])
    btn_p3 = make_btn(ax_p3, "⏹  Stop", "#3a3a4a", "#555566")

    # ── row 4: status bar ─────────────────────────────────────────────────────
    ax_st = fig.add_subplot(gs[4, :])
    set_status(ax_st, "Browse a WAV file, enter a message, then press  🔒  Hide Message")

    # ── rows 5-6: waveforms ───────────────────────────────────────────────────
    ax_w1 = fig.add_subplot(gs[5, :])
    apply_style(ax_w1, "Original Audio  —  Before Hiding Message")
    ax_w1.set_xlabel("Time (s)", fontsize=8)
    ax_w1.set_ylabel("Amplitude", fontsize=8)
    ax_w1.grid(True, alpha=0.12, color=C["sub"])
    ax_w1.text(0.5, 0.5, "Waveform will appear here",
               ha="center", va="center", transform=ax_w1.transAxes,
               color=C["sub"], fontsize=10)

    ax_w2 = fig.add_subplot(gs[6, :])
    apply_style(ax_w2, "Stego Audio  —  After Hiding Message  (sounds identical)")
    ax_w2.set_xlabel("Time (s)", fontsize=8)
    ax_w2.set_ylabel("Amplitude", fontsize=8)
    ax_w2.grid(True, alpha=0.12, color=C["sub"])

    # ── callbacks ─────────────────────────────────────────────────────────────

    def on_browse(_):
        path = browse_file()
        if path:
            state["song_path"] = path
            short = os.path.basename(path)
            path_text.set_text(f"  {short}")
            path_text.set_color(C["text"])
            fig.canvas.draw()

    def on_mic(_):
        set_status(ax_st, f"🎙  Recording {MIC_DUR}s — Speak now...", C["yellow"])
        fig.canvas.draw(); plt.pause(0.05)
        try:
            text = record_mic()
            tb_msg.set_val(text)
            set_status(ax_st, f'✅  Recognized: "{text}"', C["green"])
        except Exception as e:
            set_status(ax_st, f"❌  Mic error: {e}", C["accent"])
        fig.canvas.draw()

    def on_encode(_):
        song_path = state["song_path"]
        message   = tb_msg.text.strip()

        if not song_path or not os.path.exists(song_path):
            set_status(ax_st, "❌  Please browse and select a WAV file first.", C["accent"])
            fig.canvas.draw(); return
        if not message:
            set_status(ax_st, "❌  Message is empty.", C["accent"])
            fig.canvas.draw(); return

        set_status(ax_st, "⏳  Applying Noise Reduction (Spectral Subtraction)...", C["yellow"])
        ax_w1.cla()
        apply_style(ax_w1, "Original Audio  —  Before Hiding Message")
        ax_w1.text(0.5, 0.5, "Processing...", ha="center", va="center",
                   transform=ax_w1.transAxes, color=C["sub"], fontsize=10)
        fig.canvas.draw(); plt.pause(0.05)

        try:
            y_clean, sr        = reduce_noise(song_path)
            orig_f, steg_f, t, err = hide_message(y_clean, sr, message)
        except Exception as e:
            set_status(ax_st, f"❌  Error: {e}", C["accent"])
            fig.canvas.draw(); return

        if err:
            set_status(ax_st, f"❌  {err}", C["accent"])
            fig.canvas.draw(); return

        state["orig"]  = orig_f
        state["stego"] = steg_f
        state["sr"]    = sr

        ax_w1.cla()
        apply_style(ax_w1, "Original Audio  —  Before Hiding Message")
        ax_w1.plot(t, orig_f, color=C["w1"], linewidth=0.4)
        ax_w1.set_xlabel("Time (s)", fontsize=8)
        ax_w1.set_ylabel("Amplitude", fontsize=8)
        ax_w1.grid(True, alpha=0.12, color=C["sub"])

        ax_w2.cla()
        apply_style(ax_w2, "Stego Audio  —  After Hiding Message  (sounds identical)")
        ax_w2.plot(t, steg_f, color=C["w2"], linewidth=0.4)
        ax_w2.set_xlabel("Time (s)", fontsize=8)
        ax_w2.set_ylabel("Amplitude", fontsize=8)
        ax_w2.grid(True, alpha=0.12, color=C["sub"])

        set_status(ax_st, f'✅  Saved →  {STEGO_PATH}   |   Message: "{message}"', C["green"])
        fig.canvas.draw()

    def on_play1(_):
        if state["orig"]  is not None: play_thread(state["orig"],  state["sr"])

    def on_play2(_):
        if state["stego"] is not None: play_thread(state["stego"], state["sr"])

    def on_stop(_):
        sd.stop()

    btn_browse.on_clicked(on_browse)
    btn_mic.on_clicked(on_mic)
    btn_enc.on_clicked(on_encode)
    btn_p1.on_clicked(on_play1)
    btn_p2.on_clicked(on_play2)
    btn_p3.on_clicked(on_stop)

    plt.show()


if __name__ == "__main__":
    run()
