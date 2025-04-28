"""Train and evluate encoding models on multiple languages."""

import warnings
from collections import defaultdict
from os import environ

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from encoding import get_features, get_sub_bold
from himalaya.backend import set_backend
from himalaya.kernel_ridge import KernelRidgeCV
from himalaya.ridge import RidgeCV
from himalaya.scoring import correlation_score
from nilearn.maskers import NiftiMasker
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from util.constants import (N_RUNS, SEAMLESS_BERT_INTERSECTION,
                            SEAMLESS_LANG_CODES, SUBS_FLAT, TRIAL_TRS)
from util.path import Path
from voxelwise_tutorials.delayer import Delayer

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_grad_enabled(False)


def main(
    subject: str | int,
    target_languages: list[str],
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

    if isinstance(subject, int) or subject.isnumeric():
        subject = SUBS_FLAT[int(subject)]

    lang = subject[:2]

    transcript_df, features = get_features(lang, modelname, layer=layer)
    lang_runs = TRIAL_TRS[lang]
    run_ids = np.repeat(np.arange(N_RUNS), lang_runs)

    X = features
    Y = get_sub_bold(subject, lang, space, **kwargs)
    # for volumetric data
    Y = masker.transform(nib.Nifti1Image(Y, affine))
    Y = Y.astype(np.float32)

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
    for k, (train_index, test_index) in enumerate(cv.split(X, Y, run_ids)):
        X_train, X_test = X[train_index], X[test_index]
        Y_train, Y_test = Y[train_index], Y[test_index]

        pipeline.fit(X_train, Y_train)

        # evaluate against other languages

        # 1. reduce test bold to sentence level
        test_run = run_ids[test_index][0].item()
        transcript_run_df = transcript_df[transcript_df["section"] == test_run + 1]
        sentence_slices = transcript_run_df.groupby("sentence_index")["TR"].apply(
            lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1)
        )
        sentence_Y_test = np.stack(
            [Y_test[slc].mean(0) for slc in sentence_slices.tolist()]
        )

        Y_preds = pipeline.predict(X_test)
        sentence_preds = np.stack(
            [Y_preds[slc].mean(0) for slc in sentence_slices.tolist()]
        )
        scores = correlation_score(sentence_Y_test, sentence_preds)
        results["cv_scores"].append(scores.numpy(force=True))

        for target_lang in tqdm(
            target_languages, leave=False, desc=f"tgt{k}", ncols=80, mininterval=5
        ):
            target_lang = target_lang.upper()
            target_df = pd.read_csv(
                f"mats/bert-multi/{target_lang}/task-lpp{target_lang}.csv",
                index_col=0,
            )
            target_np = np.load(
                f"mats/bert-multi/{target_lang}/task-lpp{target_lang}_run-{test_run+1}.npy",
                mmap_mode="r",
            )

            target_embs = target_np[layer]
            target_preds = pipeline.predict(target_embs)

            # reduce actual and predicted bold to sentence levels
            target_df = target_df[target_df["section"] == test_run + 1]
            sentence_slices = target_df.groupby("sentence_index")["word_idx"].apply(
                lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1)
            )
            target_sent_preds = np.stack(
                [target_preds[slc].mean(0) for slc in sentence_slices.tolist()]
            )

            target_corrs = correlation_score(sentence_Y_test, target_sent_preds)
            results[f"cv_scores_{target_lang}"].append(target_corrs.numpy(force=True))

    for key in results.keys():
        result[key] = np.stack(results[key])

    # save
    output_path = Path(
        root=f"results/encoding/{space}",
        sub=subject,
        layer=str(layer),
        datatype=f"{modelname}{suffix}",
        ext="npz",
    )
    output_path.mkdirs()
    np.savez(output_path, **result)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-s", "--subject")
    parser.add_argument("--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-m", "--modelname", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--desc", type=str)
    parser.add_argument("--hemi", type=str)
    parser.add_argument("--numpy", action="store_true")
    parser.add_argument(
        "-t",
        "--target-languages",
        nargs="+",
        choices=SEAMLESS_LANG_CODES,
        default=SEAMLESS_BERT_INTERSECTION,
    )
    parser.add_argument("--suffix", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--alphas", default=np.logspace(0, 19, 20))
    _args = parser.parse_args()

    task_id = environ.get("SLURM_ARRAY_TASK_ID")
    if task_id is not None:
        _args.subject = task_id

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
