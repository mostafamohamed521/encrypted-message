# =============================================================
#  decode.py  —  DSP Project: Audio Steganography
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
from matplotlib.widgets import Button

# ── constants ──────────────────────────────────────────────────────────────────
OUTPUT_DIR  = "output"
SAMPLE_RATE = 22050
PREVIEW_SEC = 30

C = {
    "bg"    : "#1a1a2e",
    "panel" : "#16213e",
    "card"  : "#0f3460",
    "accent": "#e94560",
    "blue"  : "#533483",
    "green" : "#00b4d8",
    "yellow": "#f4a261",
    "text"  : "#eaeaea",
    "sub"   : "#a8a8b3",
    "w1"    : "#e94560",
    "w2"    : "#00b4d8",
    "w3"    : "#f4a261",
}

# ── helpers ────────────────────────────────────────────────────────────────────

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
            transform=ax.transAxes)


def browse_file():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select Stego WAV File",
        filetypes=[("WAV files", "*.wav"), ("All files", "*.*")]
    )
    root.destroy()
    return path


# ── core: extract LSB — Sec 8 sf.read ─────────────────────────────────────────

def extract_message(stego_path):
    data, _ = sf.read(stego_path, dtype="int16")
    channel  = data[:, 0] if data.ndim == 2 else data
    bits     = [int(s) & 1 for s in channel]
    chars    = []
    for i in range(0, len(bits) - 8, 8):
        code = int("".join(map(str, bits[i:i + 8])), 2)
        if code == 0:
            break
        chars.append(chr(code))
    return "".join(chars)


# ── core: STFT + HPSS — Sec 9 ─────────────────────────────────────────────────

def separate_components(stego_path):
    y, sr      = librosa.load(stego_path, sr=SAMPLE_RATE,
                               mono=True, duration=PREVIEW_SEC)
    D          = librosa.stft(y)
    D_h, D_p   = librosa.decompose.hpss(D)
    harmonic   = librosa.istft(D_h)
    percussive = librosa.istft(D_p)
    n          = min(len(y), len(harmonic), len(percussive))
    return y[:n], harmonic[:n], percussive[:n], sr


# ── UI ─────────────────────────────────────────────────────────────────────────

def run():
    state = {
        "stego": None, "harmonic": None,
        "percussive": None, "sr": None,
        "stego_path": ""
    }

    fig = plt.figure(figsize=(13, 13))
    fig.patch.set_facecolor(C["bg"])
    fig.suptitle("Audio Steganography  —  Decode",
                 fontsize=14, fontweight="bold", color=C["text"], y=0.99)

    gs = gridspec.GridSpec(
        9, 3,
        height_ratios=[0.8, 0.65, 0.45, 0.45, 0.45, 4.5, 4.5, 4.5, 2.8],
        width_ratios=[2.5, 1.2, 1.2],
        hspace=0.55, wspace=0.3,
        top=0.95, bottom=0.03, left=0.07, right=0.97
    )

    # ── row 0: path display + browse ──────────────────────────────────────────
    ax_path = fig.add_subplot(gs[0, :2])
    ax_path.set_facecolor(C["panel"])
    for sp in ax_path.spines.values():
        sp.set_edgecolor(C["card"]); sp.set_linewidth(1.2)
    ax_path.axis("off")
    path_text = ax_path.text(0.02, 0.5, "No file selected",
                              va="center", fontsize=9,
                              color=C["sub"], transform=ax_path.transAxes)

    ax_browse = fig.add_subplot(gs[0, 2])
    btn_browse = make_btn(ax_browse, "📂  Browse Stego", C["blue"], "#7b52ab")

    # ── row 1: decode button ──────────────────────────────────────────────────
    ax_dec = fig.add_subplot(gs[1, :])
    btn_dec = make_btn(ax_dec,
                       "🔓   Extract Hidden Message  &  Separate Audio Components",
                       C["accent"], "#c73652")

    # ── rows 2-4: play buttons ────────────────────────────────────────────────
    ax_pb1 = fig.add_subplot(gs[2, 0])
    btn_pb1 = make_btn(ax_pb1, "▶  Play Stego", C["card"], "#1a4a7a")

    ax_pb2 = fig.add_subplot(gs[3, 0])
    btn_pb2 = make_btn(ax_pb2, "▶  Play Music", C["card"], "#1a4a7a")

    ax_pb3 = fig.add_subplot(gs[4, 0])
    btn_pb3 = make_btn(ax_pb3, "▶  Play Rhythm", C["card"], "#1a4a7a")

    ax_stop = fig.add_subplot(gs[2, 1])
    btn_stop = make_btn(ax_stop, "⏹  Stop", "#3a3a4a", "#555566")

    # ── status ────────────────────────────────────────────────────────────────
    ax_st = fig.add_subplot(gs[2:5, 2])
    set_status(ax_st, "Browse a stego WAV\nthen press  🔓  Extract")

    # ── waveforms ─────────────────────────────────────────────────────────────
    ax_w1 = fig.add_subplot(gs[5, :])
    apply_style(ax_w1, "Stego Audio  —  Full Signal  (contains hidden message)")
    ax_w1.set_xlabel("Time (s)", fontsize=8); ax_w1.set_ylabel("Amplitude", fontsize=8)
    ax_w1.grid(True, alpha=0.12, color=C["sub"])
    ax_w1.text(0.5, 0.5, "Waveforms will appear here after decoding",
               ha="center", va="center", transform=ax_w1.transAxes,
               color=C["sub"], fontsize=10)

    ax_w2 = fig.add_subplot(gs[6, :])
    apply_style(ax_w2, "Music  —  Harmonic Component  (STFT + HPSS)")
    ax_w2.set_xlabel("Time (s)", fontsize=8); ax_w2.set_ylabel("Amplitude", fontsize=8)
    ax_w2.grid(True, alpha=0.12, color=C["sub"])

    ax_w3 = fig.add_subplot(gs[7, :])
    apply_style(ax_w3, "Rhythm  —  Percussive Component  (STFT + HPSS)")
    ax_w3.set_xlabel("Time (s)", fontsize=8); ax_w3.set_ylabel("Amplitude", fontsize=8)
    ax_w3.grid(True, alpha=0.12, color=C["sub"])

    # ── message box ───────────────────────────────────────────────────────────
    ax_msg = fig.add_subplot(gs[8, :])
    ax_msg.set_facecolor(C["card"])
    for sp in ax_msg.spines.values():
        sp.set_edgecolor(C["accent"]); sp.set_linewidth(1.5)
    ax_msg.axis("off")
    ax_msg.text(0.5, 0.78, "Extracted Hidden Message",
                ha="center", va="center", fontsize=8,
                color=C["sub"], transform=ax_msg.transAxes, fontstyle="italic")
    msg_text = ax_msg.text(0.5, 0.38, "—",
                            ha="center", va="center", fontsize=13,
                            color=C["green"], transform=ax_msg.transAxes,
                            fontweight="bold")

    # ── callbacks ─────────────────────────────────────────────────────────────

    def on_browse(_):
        path = browse_file()
        if path:
            state["stego_path"] = path
            path_text.set_text(f"  {os.path.basename(path)}")
            path_text.set_color(C["text"])
            fig.canvas.draw()

    def on_decode(_):
        stego_path = state["stego_path"]

        if not stego_path or not os.path.exists(stego_path):
            set_status(ax_st, "❌  Browse a\nstego WAV first.", C["accent"])
            fig.canvas.draw(); return

        set_status(ax_st, "⏳  Extracting\nmessage...", C["yellow"])
        fig.canvas.draw(); plt.pause(0.05)

        try:
            message = extract_message(stego_path)
        except Exception as e:
            set_status(ax_st, f"❌  Error:\n{e}", C["accent"])
            fig.canvas.draw(); return

        set_status(ax_st, "⏳  Separating\ncomponents\n(STFT+HPSS)...", C["yellow"])
        fig.canvas.draw(); plt.pause(0.05)

        try:
            y_stego, harmonic, percussive, sr = separate_components(stego_path)
        except Exception as e:
            set_status(ax_st, f"❌  Error:\n{e}", C["accent"])
            fig.canvas.draw(); return

        state["stego"]      = y_stego
        state["harmonic"]   = harmonic
        state["percussive"] = percussive
        state["sr"]         = sr

        t = np.linspace(0, len(y_stego) / sr, len(y_stego))

        for ax, sig, title, color in [
            (ax_w1, y_stego,    "Stego Audio  —  Full Signal  (contains hidden message)", C["w1"]),
            (ax_w2, harmonic,   "Music  —  Harmonic Component  (STFT + HPSS)",            C["w2"]),
            (ax_w3, percussive, "Rhythm  —  Percussive Component  (STFT + HPSS)",         C["w3"]),
        ]:
            ax.cla()
            apply_style(ax, title)
            ax.plot(t[:len(sig)], sig, color=color, linewidth=0.4)
            ax.set_xlabel("Time (s)", fontsize=8)
            ax.set_ylabel("Amplitude", fontsize=8)
            ax.grid(True, alpha=0.12, color=C["sub"])

        msg_text.set_text(f'"{message}"')
        set_status(ax_st, "✅  Done!", C["green"])
        print(f"Extracted: '{message}'")
        fig.canvas.draw()

    def on_stop(_): sd.stop()

    btn_browse.on_clicked(on_browse)
    btn_dec.on_clicked(on_decode)
    btn_pb1.on_clicked(lambda _: play_thread(state["stego"],      state["sr"]) if state["stego"]      is not None else None)
    btn_pb2.on_clicked(lambda _: play_thread(state["harmonic"],   state["sr"]) if state["harmonic"]   is not None else None)
    btn_pb3.on_clicked(lambda _: play_thread(state["percussive"], state["sr"]) if state["percussive"] is not None else None)
    btn_stop.on_clicked(on_stop)

    plt.show()


if __name__ == "__main__":
    run()
