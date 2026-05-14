import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use('Agg')


def plot_components(original, harmonic, percussive, sr, message, output_path='output/result.png'):
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    fig.suptitle('DSP Project — Audio Steganography', fontsize=14, fontweight='bold')

    tracks = [
        (original,   'Full Audio (with hidden message)',  'steelblue'),
        (harmonic,   'Music — Harmonic Component',        'green'),
        (percussive, 'Percussion — Percussive Component', 'darkorange'),
    ]

    for ax, (signal, title, color) in zip(axes[:3], tracks):
        t = np.linspace(0, len(signal) / sr, len(signal))
        ax.plot(t, signal, color=color, linewidth=0.4)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.grid(True, alpha=0.3)

    axes[3].text(
        0.5, 0.5,
        f'Extracted Hidden Message:\n"{message}"',
        ha='center', va='center', fontsize=13,
        transform=axes[3].transAxes,
        bbox=dict(boxstyle='round,pad=0.6', facecolor='lightyellow',
                  edgecolor='goldenrod', linewidth=2)
    )
    axes[3].set_title('Hidden Message', fontsize=11)
    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved -> {output_path}")
