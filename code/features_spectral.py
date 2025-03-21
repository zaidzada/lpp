"""Extract spectral embeddings from Whisper feature extractor.

This is different from features_acoustic becauase it does it at the word level.

"""

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import WhisperFeatureExtractor
from util.audio import load_audio
from util.constants import LANGS, RUNS
from util.path import Path
from util.transcript import get_aligned_transcript

torch.set_grad_enabled(False)


def spectral(
    processor,
    audio_path: str | Path,
    transcript_df: pd.DataFrame,
    sr: int = 16000,
):

    waveform = load_audio(audio_path)

    input_states = []
    for _, sentence_df in tqdm(
        transcript_df.groupby("sentence_index"),
        leave=False,
        ncols=80,
        miniters=20,
        desc="sent",
    ):
        # onset_sec = sentence_df["onset"].iloc[0]
        offset_sec = sentence_df["offset"].iloc[-1]
        context_onset = max(0, offset_sec - 30)
        sentence_waveform = waveform[int(context_onset * sr) : int(offset_sec * sr)]

        encoder_inputs = processor(
            sentence_waveform, return_tensors="np", sampling_rate=sr
        )
        input_features = encoder_inputs["input_features"]

        # we want to skip context audio states and trim padding
        # every 100 samples is one second
        onset_df = (sentence_df[["onset", "offset"]] - context_onset) * 100
        slices = [
            slice(int(np.floor(row.onset)), int(np.ceil(row.offset)))
            for _, row in onset_df.iterrows()
        ]
        states = np.stack([input_features[..., slc].mean(-1) for slc in slices])
        input_states.append(states)

    input_embeddings = np.concatenate(input_states, axis=0)

    return dict(input_embeddings=input_embeddings)


def main(language: list[str], **kwargs):

    audio_path = Path(root="ds003643/stimuli", task="lppXX", section="X", ext="wav")
    output_path = Path(root="mats/spectral-v2", task="lppXX", run="X", ext="npz")

    processor = WhisperFeatureExtractor.from_pretrained("openai/whisper-large-v3")

    for lang in tqdm(language, desc="lang", ncols=80):
        transcript_df = get_aligned_transcript(lang)

        for run in tqdm(RUNS, desc="run ", leave=False, ncols=80):
            audio_path.update(task=f"lpp{lang}", section=f"{run}")
            audio_file_path = audio_path.fpath
            if lang != "EN":
                audio_file_path = audio_file_path.replace("section-", "section_")

            transcript_run_df = transcript_df[transcript_df["section"] == run]
            embeddings = spectral(
                processor,
                audio_file_path,
                transcript_run_df,
            )

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.savez(output_path, **embeddings)

        transcript_path = output_path.copy().update(ext="csv")
        del transcript_path["run"]
        transcript_df.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    _args = parser.parse_args()

    main(**vars(_args))
