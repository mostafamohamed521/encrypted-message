import subprocess
import os


def to_wav(input_path, output_path='_converted.wav'):
    ext = os.path.splitext(input_path)[1].lower()
    if ext == '.wav':
        return input_path
    subprocess.run(
        ['ffmpeg', '-i', input_path, '-ar', '44100', '-ac', '2', output_path, '-y'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True
    )
    return output_path
