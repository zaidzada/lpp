""" """

import librosa
import numpy as np
import pandas as pd
import pyphen
from nilearn.glm.first_level import glover_hrf
from tqdm import tqdm
from util.constants import (
    CN,
    EN,
    LANGS,
    RAW_BOLD_SLICES,
    RUNS,
    SUB_TO_RUN,
    SUBS,
    TR,
    TRIAL_TRS,
)
from util.path import Path
from util.transcript import get_transcript

HRF = glover_hrf(TR, oversampling=1)


def get_motion_confounds(language: str, run: int) -> np.ndarray:

    conf_path = Path(
        root="ds003643/derivatives/fmriprep",
        datatype="func",
        sub="",
        task="",
        run="",
        desc="confounds",
        suffix="timeseries",
        ext=".tsv",
    )

    fds = []
    for sub in SUBS[language]:
        sub_run = SUB_TO_RUN[sub][run - 1]
        conf_path.update(task=f"lpp{language}", sub=sub, run=sub_run)
        fd = pd.read_csv(conf_path, sep="\t", usecols=["framewise_displacement"])
        fds.append(fd.to_numpy()[RAW_BOLD_SLICES[language]])

    mean_fd = np.stack(fds).mean(0).squeeze()
    return dict(mean_fwd=mean_fd)


def get_transcript_confounds(
    transcript_df: pd.DataFrame, language: str, **kwargs
) -> np.ndarray:

    transcript_df = transcript_df.copy()
    word_rate = transcript_df.groupby("TR")["word"].count().to_numpy()

    if language != CN:
        dic = pyphen.Pyphen(lang=language)
        transcript_df["word"].apply(lambda word: len(dic.inserted(word).split("-")))
        transcript_df["syllable_rate"] = transcript_df["word"].apply(
            lambda word: len(dic.inserted(word).split("-"))
        )
    else:
        transcript_df["syllable_rate"] = transcript_df["word"].apply(len)
    speech_rate = transcript_df.groupby("TR")["syllable_rate"].sum()
    speech_rate = speech_rate.to_numpy()

    sentence_cuts = (
        transcript_df.groupby("TR")["sentence_index"].unique().apply(len).to_numpy() > 1
    )

    return dict(
        word_rate=word_rate, speech_rate=speech_rate, sentence_cuts=sentence_cuts
    )


def get_acoustic_confounds(audio_path: str, **kwargs):

    audio, sr = librosa.load(audio_path)

    # compute RMS energy
    frame_length = int(sr * TR)  # Convert TR to samples
    hop_length = frame_length  # Non-overlapping frames matching TRs
    rms_energy = librosa.feature.rms(
        y=audio, frame_length=frame_length, hop_length=hop_length
    )

    # compute sudden acoustic changes
    # audio, sr = librosa.load(audio_path)
    spec_flux = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop_length)

    # Identify peaks above threshold as sudden changes
    threshold = spec_flux.mean() + 2 * spec_flux.std()
    peak_changes = np.where(spec_flux > threshold, 1, 0).astype(np.float32)

    return dict(energy=rms_energy.squeeze(), changes=peak_changes)


def get_confounds(transcript_df: pd.DataFrame, audio_path: str | Path, **kwargs):

    transcript_confounds = get_transcript_confounds(transcript_df, **kwargs)
    acoustic_confounds = get_acoustic_confounds(audio_path, **kwargs)
    motion_confounds = get_motion_confounds(**kwargs)

    confounds = {}
    for name, value in transcript_confounds.items():
        confounds[name] = np.convolve(value, HRF, mode="full")
    for name, value in acoustic_confounds.items():
        confounds[name] = np.convolve(value, HRF, mode="full")
    for name, value in motion_confounds.items():
        confounds[name] = value

    # confounds = {}
    # for name, value in transcript_confounds.items():
    #     confounds[name] = value
    # for name, value in acoustic_confounds.items():
    #     confounds[name] = value
    # for name, value in motion_confounds.items():
    #     confounds[name] = value

    return confounds


def main(language: list[str], **kwargs):

    audio_path = Path(root="ds003643/stimuli", task="lppXX", section="X", ext="wav")
    output_path = Path(root="mats/confounds", task="lppXX", run="X", ext="tsv")

    for language in tqdm(language, desc="lang", ncols=80, mininterval=1):
        transcript_df = get_transcript(language, add_sentence_index=True)
        transcript_df["TR"] = transcript_df.onset.divide(TR).apply(np.floor).apply(int)

        for run in tqdm(RUNS, desc="run ", leave=False, ncols=80, mininterval=1):
            audio_path.update(task=f"lpp{language}", section=f"{run}")
            file_path = audio_path.fpath
            if language != EN:
                file_path = file_path.replace("section-", "section_")

            section_df = transcript_df[transcript_df["section"] == run]

            confounds = get_confounds(section_df, file_path, language=language, run=run)

            n_samples = TRIAL_TRS[language][run - 1]
            for name, value in confounds.items():
                if len(value) > n_samples:
                    confounds[name] = value[:n_samples]
                elif len(value) < n_samples:
                    confounds[name] = np.pad(value, (0, n_samples - len(value)))

            confounds_df = pd.DataFrame(confounds)

            # output_path.update(task=f"lpp{language}", run=f"{run}", desc="raw")
            output_path.update(task=f"lpp{language}", run=f"{run}")
            output_path.mkdirs()
            confounds_df.to_csv(output_path, sep="\t")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    _args = parser.parse_args()
    main(**vars(_args))
