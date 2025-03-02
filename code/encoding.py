"""Encoding"""

import json
import warnings
from collections import defaultdict

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from himalaya.backend import set_backend
from himalaya.kernel_ridge import KernelRidgeCV
from himalaya.ridge import RidgeCV
from himalaya.scoring import correlation_score
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from util.constants import (
    LANGS,
    N_RUNS,
    RAW_BOLD_SLICES,
    RUNS,
    SUB_TO_RUN,
    SUBS,
    TR,
    TRIAL_TRS,
)
from util.path import Path
from util.transcript import get_transcript
from voxelwise_tutorials.delayer import Delayer

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_grad_enabled(False)


def get_sub_bold(sub: str, lang: str, hemi: str = "L") -> np.ndarray:

    bold_path = Path(
        root="derivatives/downsampled",
        datatype="func",
        sub=sub,
        task=f"lpp{lang}",
        run="00",
        hemi=hemi,
        space="schaefer1k",
        suffix="bold",
        ext=".func.gii",
    )

    bold = []
    for run in range(N_RUNS):
        sub_run = SUB_TO_RUN[sub][run]
        bold_path.update(run=sub_run)
        data = nib.load(bold_path).agg_data()
        data = data[RAW_BOLD_SLICES[lang]]
        bold.append(data)
    return np.vstack(bold)


def get_whisper_features(lang: str, modelname: str, **kwargs) -> np.ndarray:
    audio_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", run="X", ext="npy")
    features = []
    for run in RUNS:
        audio_path.update(run=run)
        feature = np.load(audio_path)

        n_trs = TRIAL_TRS[lang][run - 1]
        n_features = len(feature)

        if n_features > n_trs:
            feature = feature[:n_trs]

        features.append(feature)

    features = np.vstack(features)
    return features


def get_transcript_features(
    lang: str, modelname: str, layer: int = -1, downsample: bool = True, **kwargs
) -> np.ndarray:
    # reduces transcript over tokens
    emb_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", run="X", ext="npy")
    transcript_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", ext="csv")

    cols = ["word_idx", "word", "lemma", "onset", "offset", "section"]
    df_transcript = pd.read_csv(transcript_path, usecols=cols)

    features = []
    transcripts = []
    for run in RUNS:
        emb_path.update(run=run)
        feature = np.load(emb_path.fpath, mmap_mode="r")
        feature = feature[layer]

        df_run = df_transcript[df_transcript.section == run]
        df_run.reset_index(drop=True, inplace=True)
        assert len(df_run) == len(feature)

        reduce_features = []
        for _, df_word in df_run.groupby("word_idx"):
            reduce_features.append(feature[df_word.index].mean(0))
        features.append(np.stack(reduce_features))
        transcripts.append(df_run.groupby("word_idx").first())

    transcript = pd.concat(transcripts)
    features = np.vstack(features)

    if downsample:
        features = downsample_features(lang, transcript, features)

    return features


def downsample_features(language, transcript_df, features):
    feature_dim = features.shape[-1]
    transcript_df["TR"] = transcript_df.onset.divide(TR).apply(np.floor).apply(int)

    new_features = []
    for section, section_df in transcript_df.groupby("section"):
        n_trs = TRIAL_TRS[language][section - 1]
        run_features = np.zeros((n_trs, feature_dim), dtype=features.dtype)
        for tr in range(n_trs):
            tr_mask = section_df["TR"] == tr
            if tr_mask.any():
                tr_indices = section_df.index[tr_mask]
                run_features[tr] = features[tr_indices, ...].mean(0)
        new_features.append(run_features)

    return np.vstack(new_features)


def get_features(lang: str, modelname: str, **kwargs) -> np.ndarray:
    if "spectral" in modelname or "whisper" in modelname:
        return get_whisper_features(lang, modelname, **kwargs)
    else:
        return get_transcript_features(lang, modelname, **kwargs)


def rereference_features(language: str, reference: str, reference_features):

    with open(f"mats/align_{language}_{reference}.json", "r") as fp:
        align_dict = json.load(fp)

    transcript = get_transcript(language)

    t1i = np.array(list(map(int, align_dict.keys())))
    aligned_transcript = transcript.loc[t1i]
    aligned_transcript.reset_index(drop=True, inplace=True)

    aligned_features = []
    for value in align_dict.values():
        aligned_features.append(reference_features[value].mean(0))
    aligned_features = np.stack(aligned_features)

    aligned_features = downsample_features(
        language, aligned_transcript, aligned_features
    )

    return aligned_transcript, aligned_features


def main(
    language: list[str],
    modelname: str,
    layer: int,
    reference: str,
    alphas: list[float],
    suffix: str,
    device: str,
    **kwargs,
):

    if device == "cuda":
        set_backend("torch_cuda")

    if reference is not None:
        reference_features = get_transcript_features(
            reference, modelname, layer=layer, downsample=False
        )

    for lang in tqdm(language, desc="lang"):

        if reference is None:
            features = get_features(lang, modelname, layer=layer)
        else:
            # align reference's features with `lang`
            _, features = rereference_features(lang, reference, reference_features)

        lang_runs = TRIAL_TRS[lang]
        run_ids = np.repeat(np.arange(N_RUNS), lang_runs)

        for sub in tqdm(SUBS[lang], desc="sub ", leave=False):

            X = features
            Y = get_sub_bold(sub, lang)

            # Prepare model
            delays = [1, 2, 3, 4]
            n_samples = len(X)
            n_features = X.shape[1] * len(delays)
            inner_cv = KFold(n_splits=2, shuffle=False)
            if n_samples > n_features:
                solver = RidgeCV(alphas, fit_intercept=True, cv=inner_cv)
            else:
                solver = KernelRidgeCV(alphas, fit_intercept=True, cv=inner_cv)
            pipeline = make_pipeline(StandardScaler(), Delayer(delays=delays), solver)

            # train model
            result = {}
            results = defaultdict(list)
            cv = LeaveOneGroupOut()
            i = 0
            for train_index, test_index in cv.split(X, Y, run_ids):
                X_train, X_test = X[train_index], X[test_index]
                Y_train, Y_test = Y[train_index], Y[test_index]

                pipeline.fit(X_train, Y_train)

                Y_preds = pipeline.predict(X_test)
                scores = correlation_score(Y_test, Y_preds)
                results["cv_scores"].append(scores.numpy(force=True))
                result[f"preds_run-{i}"] = Y_preds.numpy(force=True)
                i += 1

            result["cv_scores"] = np.stack(results["cv_scores"])

            # save
            output_path = Path(
                root="results/encoding",
                sub=sub,
                layer=str(layer),
                datatype=f"{modelname}{suffix}",
                ext="npz",
            )
            output_path.mkdirs()
            np.savez(output_path, **result)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-m", "--modelname", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("-r", "--reference", choices=LANGS)
    parser.add_argument("-s", "--suffix", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--alphas", default=np.logspace(0, 19, 20))
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
