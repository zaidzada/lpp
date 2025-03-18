"""Encoding banded"""

import warnings
from collections import defaultdict

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from encoding import downsample_features, get_sub_bold
from himalaya.backend import set_backend
from himalaya.kernel_ridge import ColumnKernelizer, Kernelizer, MultipleKernelRidgeCV
from himalaya.scoring import correlation_score_split
from nilearn.maskers import NiftiMasker
from sklearn.model_selection import LeaveOneGroupOut, PredefinedSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, RUNS, SUBS, TRIAL_TRS
from util.path import Path
from voxelwise_tutorials.delayer import Delayer

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_grad_enabled(False)


def get_features(lang: str, modelname: str, layer: int, **kwargs) -> np.ndarray:

    emb_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", run="X", ext="npz")
    transcript_path = Path(root=f"mats/{modelname}", task=f"lpp{lang}", ext="csv")

    enc_features = []
    dec_features = []
    for run in RUNS:
        emb_path.update(run=run)
        feature = np.load(emb_path.fpath, mmap_mode="r")
        encoder_embeddings = feature["encoder_embeddings"]
        decoder_embeddings = feature["decoder_embeddings"][layer]
        enc_features.append(encoder_embeddings)
        dec_features.append(decoder_embeddings)
    enc_features = np.vstack(enc_features)
    dec_features = np.vstack(dec_features)

    cols = ["word_idx", "word", "lemma", "onset", "offset", "section"]
    transcript_df = pd.read_csv(transcript_path, usecols=cols)

    ds_enc_features = downsample_features(lang, transcript_df, enc_features)
    ds_dec_features = downsample_features(lang, transcript_df, dec_features)

    return ds_enc_features, ds_dec_features


def main(
    language: list[str],
    modelname: str,
    space: str,
    layer: int,
    alphas: list[float],
    suffix: str,
    device: str,
    **kwargs,
):

    if device == "cuda":
        set_backend("torch_cuda")
    masker = NiftiMasker(
        mask_img="mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
    ).fit()
    affine = nib.load(masker.mask_img).affine

    for lang in tqdm(language, desc="lang", ncols=80):

        enc_features, dec_features = get_features(lang, modelname, layer=layer)
        feature_names = ("encoder", "decoder")
        slices = [
            slice(0, enc_features.shape[1]),
            slice(enc_features.shape[1], enc_features.shape[1] + dec_features.shape[1]),
        ]

        lang_runs = TRIAL_TRS[lang]
        run_ids = np.repeat(np.arange(N_RUNS), lang_runs)

        for sub in tqdm(SUBS[lang], desc="sub ", leave=False, ncols=80, miniters=15):

            output_path = Path(
                root=f"results/encoding-banded/{space}",
                sub=sub,
                layer=str(layer),
                datatype=f"{modelname}{suffix}",
                ext="npz",
            )
            # if output_path.isfile():
            #     continue

            X = np.hstack((enc_features, dec_features))
            Y = get_sub_bold(sub, lang, space, **kwargs)
            # for volumetric data
            Y = masker.transform(nib.Nifti1Image(Y, affine))
            Y = Y.astype(np.float32)

            # Prepare model
            delays = [1, 2, 3, 4]
            solver_params = dict(alphas=alphas, progress_bar=False, n_iter=100)
            model = MultipleKernelRidgeCV(
                kernels="precomputed",
                solver="random_search",
                solver_params=solver_params,
            )
            preprocess_pipeline = make_pipeline(
                StandardScaler(), Delayer(delays=delays), Kernelizer(kernel="linear")
            )
            kernelizers_tuples = [
                (name, preprocess_pipeline, slice_)
                for name, slice_ in zip(feature_names, slices)
            ]
            column_kernelizer = ColumnKernelizer(kernelizers_tuples)
            pipeline = make_pipeline(
                column_kernelizer,
                model,
            )

            # train model
            result = {}
            results = defaultdict(list)
            cv = LeaveOneGroupOut()
            i = 0
            for train_index, test_index in cv.split(X, Y, run_ids):
                X_train, X_test = X[train_index], X[test_index]
                Y_train, Y_test = Y[train_index], Y[test_index]

                # for MNIColinNative
                # 9 runs = 1 s per iteration = 100 s * 9 = ~15 min / sub
                # 3 runs = 1 s per iteration = 60  s * 9 = 9 min / sub
                # 2 runs = 1 s per iteration = 50  s * 9 = 7.5 min / sub
                inner_cv = PredefinedSplit(run_ids[train_index] % 2)
                pipeline["multiplekernelridgecv"].cv = inner_cv
                pipeline.fit(X_train, Y_train)

                Y_preds = pipeline.predict(X_test, split=True)
                scores = correlation_score_split(Y_test, Y_preds)
                results["cv_scores"].append(scores.numpy(force=True))
                result[f"preds_run-{i}"] = Y_preds.numpy(force=True)
                i += 1

            result["cv_scores"] = np.stack(results["cv_scores"])

            # save
            output_path.mkdirs()
            np.savez(output_path, **result)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-m", "--modelname", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--desc", type=str)
    parser.add_argument("--hemi", type=str)
    parser.add_argument("--numpy", action="store_true")
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--alphas", default=np.logspace(0, 19, 20))
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
