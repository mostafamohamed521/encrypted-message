import soundfile as sf
from utils.bits import text_to_bits


def embed_message(audio_path, message, output_path):
    data, sr = sf.read(audio_path, dtype='int16')
    stereo   = data.ndim == 2
    channel  = data[:, 0].copy() if stereo else data.copy()

    bits = text_to_bits(message)
    if len(bits) > len(channel):
        raise ValueError("Message is too long for this audio file.")

    stego = channel.copy()
    for i, bit in enumerate(bits):
        stego[i] = (stego[i] & ~1) | bit

    if stereo:
        result         = data.copy()
        result[:, 0]   = stego
        sf.write(output_path, result, sr)
    else:
        sf.write(output_path, stego, sr)

    print(f"Encoded -> {output_path}")
