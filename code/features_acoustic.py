"""
"""

import numpy as np
from tqdm import tqdm
from transformers.audio_utils import mel_filter_bank, spectrogram, window_function
from util.audio import load_audio
from util.constants import LANGS, RUNS
from util.path import Path


def compute_spectrogram(
    audiofile: str,
    feature_size: int = 80,
    sampling_rate: int = 16000,
    hop_length: int = 160,
    n_fft: int = 400,
):

    waveform = load_audio(audiofile)

    mel_filters = mel_filter_bank(
        num_frequency_bins=1 + n_fft // 2,
        num_mel_filters=feature_size,
        min_frequency=0.0,
        max_frequency=8000.0,
        sampling_rate=sampling_rate,
        norm="slaney",
        mel_scale="slaney",
    )

    log_spec = spectrogram(
        waveform,
        window_function(n_fft, "hann"),
        frame_length=n_fft,
        hop_length=hop_length,
        power=2.0,
        mel_filters=mel_filters,
        log_mel="log10",
    )

    log_spec = log_spec[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0

    return log_spec


def spectral(audio_path: str):

    spectrogram = compute_spectrogram(audio_path)
    features = spectrogram.T

    enc_sample_rate = 100
    tr_sample_rate = enc_sample_rate * 2
    chunks = np.array_split(features, int(np.ceil(len(features) / tr_sample_rate)))
    ds_states = np.vstack([c.mean(axis=0, keepdims=True) for c in chunks])

    return ds_states


def main(language: list[str], **kwargs):

    audio_path = Path(root="ds003643/stimuli", task="lppXX", section="X", ext="wav")
    output_path = Path(root="mats/spectral", task="lppXX", run="X", ext="npy")

    for lang in tqdm(language, desc="lang", ncols=80):
        for run in tqdm(RUNS, desc="run ", ncols=80, leave=False):
            audio_path.update(task=f"lpp{lang}", section=f"{run}")
            file_path = audio_path.fpath
            if lang != "EN":
                file_path = file_path.replace("section-", "section_")

            embeddings = spectral(file_path)

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.save(output_path, embeddings)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    _args = parser.parse_args()
    main(**vars(_args))
