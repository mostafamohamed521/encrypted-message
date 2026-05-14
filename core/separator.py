import librosa

SAMPLE_RATE = 22050
DURATION    = 60


def separate_components(audio_path):
    y, sr        = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, duration=DURATION)
    D            = librosa.stft(y)
    D_h, D_p     = librosa.decompose.hpss(D)
    harmonic     = librosa.istft(D_h)
    percussive   = librosa.istft(D_p)
    n            = min(len(y), len(harmonic), len(percussive))
    return y[:n], harmonic[:n], percussive[:n], sr
