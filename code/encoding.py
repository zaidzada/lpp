"""Encoding"""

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
from util.constants import LANGS, N_RUNS, RAW_BOLD_SLICES, RUNS, SUB_TO_RUN, SUBS, TR
from util.path import Path
from voxelwise_tutorials.delayer import Delayer

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_grad_enabled(False)


def get_sub_bold(sub: str, lang: str, hemi: str = "L") -> np.ndarray:

    bold_path = Path(
        root="downsampled",
        datatype="func",
        sub=sub,
        task=f"lpp{lang}",
        run="00",
        hemi=hemi,
        space="fsaverage6",
        suffix="bold",
        ext=".func.gii",
    )

    bold = []
    for run in range(N_RUNS):
        sub_run = SUB_TO_RUN[sub][run]
        bold_path.update(run=sub_run)
        data = nib.load(bold_path).agg_data()
        bold.append(data)
    return bold


def get_whisper_features(lang: str, modelname: str) -> np.ndarray:
    audio_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", run="X", ext="npy")
    features = []
    for run in RUNS:
        audio_path.update(run=run)
        feature = np.load(audio_path)
        features.append(feature)
    return features


def get_mbart_features(lang: str, modelname: str) -> np.ndarray:
    emb_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", run="X", ext="npy")

    transcript_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", ext="csv")
    df_transcript = pd.read_csv(transcript_path)
    df_transcript["TR"] = df_transcript.onset.divide(TR).apply(np.floor).apply(int)

    features = []
    for run in RUNS:
        emb_path.update(run=run)
        feature = np.load(emb_path)

        df_run = df_transcript[df_transcript.section == run]
        assert len(df_run) == len(feature)

        n_trs = int(np.ceil(df_run.offset.iloc[-1] / TR))
        run_features = np.zeros((n_trs, feature.shape[-1]), dtype=feature.dtype)
        for tr in range(n_trs):
            tr_mask = (df_run["TR"] == tr).to_numpy()
            if tr_mask.any():
                run_features[tr] = feature[tr_mask, ...].mean(0)
        features.append(run_features)

    return features


def main(
    language: list[str],
    modelname: str,
    alphas: list[float],
    suffix: str,
    device: str,
    first_lang: bool,
    **kwargs,
):
    if device == "cuda":
        set_backend("torch_cuda")

    if first_lang:
        # features = get_whisper_features("EN", modelname)
        features = get_mbart_features(language[0], modelname)

    for lang in tqdm(language, desc="lang"):

        if not first_lang:
            # features = get_whisper_features(lang, modelname)
            features = get_mbart_features(lang, modelname)

        for sub in tqdm(SUBS[lang], desc="sub ", leave=False):

            bolds = get_sub_bold(sub, lang)

            # make sure features and bold have same number of TRs.
            X = []
            Y = []
            for feature, bold in zip(features, bolds):

                # first trim the bold signal based on lags.
                bold = bold[RAW_BOLD_SLICES[lang]]
                n_feature = len(feature)
                n_bold = len(bold)

                # then align if necessary
                if n_feature > n_bold:
                    X.append(feature[:n_bold])
                    Y.append(bold)
                elif n_feature < n_bold:
                    X.append(feature)
                    Y.append(bold[:n_feature])
                else:
                    X.append(feature)
                    Y.append(bold)

            run_lens = [len(bold) for bold in Y]
            run_ids = np.repeat(np.arange(N_RUNS), run_lens)

            X = np.vstack(X)
            Y = np.vstack(Y)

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
                datatype=f"{modelname}{suffix}",
                ext="npz",
            )
            output_path.mkdirs()
            np.savez(output_path, **result)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("-m", "--modelname", default="whisper-large-v3")
    parser.add_argument("-s", "--suffix", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--first-lang", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--alphas", default=np.logspace(0, 19, 20))
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
