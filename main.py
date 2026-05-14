import os
from utils.converter  import to_wav
from core.encoder     import embed_message
from core.decoder     import extract_message
from core.separator   import separate_components
from core.plotter     import plot_components

OUTPUT_DIR = 'output'


def encode(song_path, message, output_path=None):
    if not os.path.exists(song_path):
        raise FileNotFoundError(f"File not found: {song_path}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = output_path or os.path.join(OUTPUT_DIR, 'stego_output.wav')

    wav_path = to_wav(song_path, os.path.join(OUTPUT_DIR, '_converted.wav'))
    embed_message(wav_path, message, output_path)


def decode(stego_path=None):
    stego_path = stego_path or os.path.join(OUTPUT_DIR, 'stego_output.wav')

    if not os.path.exists(stego_path):
        raise FileNotFoundError(f"File not found: {stego_path}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    message                        = extract_message(stego_path)
    original, harmonic, percussive, sr = separate_components(stego_path)
    plot_components(
        original, harmonic, percussive, sr, message,
        output_path=os.path.join(OUTPUT_DIR, 'result.png')
    )


if __name__ == '__main__':
    SONG_PATH = 'song.mp3'
    MESSAGE   = 'Hello, this is a hidden DSP message.'

    encode(SONG_PATH, MESSAGE)
    decode()
