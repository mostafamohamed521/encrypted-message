import soundfile as sf
from utils.bits import bits_to_text


def extract_message(audio_path):
    data, _ = sf.read(audio_path, dtype='int16')
    channel  = data[:, 0] if data.ndim == 2 else data
    bits     = [int(s) & 1 for s in channel]
    message  = bits_to_text(bits)
    print(f"Extracted message: '{message}'")
    return message
