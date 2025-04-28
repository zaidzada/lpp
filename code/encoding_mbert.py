"""Evaluate encoding models with other embeddings"""

import warnings
from collections import defaultdict
from os import environ

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from encoding import get_sub_bold
from himalaya.backend import set_backend
from himalaya.scoring import correlation_score
from nilearn.maskers import NiftiMasker
from sklearn.model_selection import LeaveOneGroupOut
from tqdm import tqdm
from util.constants import (
    LANGS,
    N_RUNS,
    SEAMLESS_BERT_DIFF,
    SEAMLESS_BERT_INTERSECTION,
    SEAMLESS_LANG_CODES,
    SUBS,
    SUBS_FLAT,
    TR,
    TRIAL_TRS,
)
from util.path import Path
from util.transcript import get_aligned_transcript

warnings.filterwarnings("ignore", category=FutureWarning)


set_backend("torch")

# this forces pytorch to load CUDA tensors on CPU instead
# https://stackoverflow.com/a/78399538
torch.serialization.register_package(0, lambda x: x.device.type, lambda x, _: x.cpu())


def main(subject: str | int, **kwargs):
    if subject in LANGS:
        print("All subjects in ", subject)
        for sub_in_lang in tqdm(SUBS[subject], desc="sub", ncols=80, mininterval=30):
            one_subject(sub_in_lang, **kwargs)
    else:
        one_subject(subject, **kwargs)


def one_subject(
    subject: str | int,
    target_languages: list[str],
    modelname: str,
    target_modelname: str,
    space: str,
    layer: int,
    suffix: str,
    **kwargs,
):

    masker = NiftiMasker(
        mask_img="mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
    ).fit()
    affine = nib.load(masker.mask_img).affine

    if isinstance(subject, int) or subject.isnumeric():
        subject = SUBS_FLAT[int(subject)]

    lang = subject[:2]

    transcript_df = get_aligned_transcript(lang)
    transcript_df["TR"] = transcript_df.onset.divide(TR).apply(np.floor).apply(int)
    lang_runs = TRIAL_TRS[lang]
    run_ids = np.repeat(np.arange(N_RUNS), lang_runs)

    Y = get_sub_bold(subject, lang, space, **kwargs)
    Y = masker.transform(nib.Nifti1Image(Y, affine))
    Y = Y.astype(np.float32)

    result = {}
    results = defaultdict(list)
    cv = LeaveOneGroupOut()
    for k, (_, test_index) in tqdm(
        enumerate(cv.split(Y, Y, run_ids)), total=9, ncols=80, mininterval=10
    ):
        Y_test = Y[test_index]

        # 1. reduce test bold to sentence level
        test_run = run_ids[test_index][0].item()
        transcript_run_df = transcript_df[transcript_df["section"] == test_run + 1]
        sentence_slices = transcript_run_df.groupby("sentence_index")["TR"].apply(
            lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1)
        )
        sentence_Y_test = np.stack(
            [Y_test[slc].mean(0) for slc in sentence_slices.tolist()]
        )

        # Y_preds = pipeline.predict(X_test)
        # sentence_preds = np.stack(
        #     [Y_preds[slc].mean(0) for slc in sentence_slices.tolist()]
        # )
        # scores = correlation_score(sentence_Y_test, sentence_preds)
        # results["cv_scores"].append(scores.numpy(force=True))

        model_path = Path(
            root=f"results/encoding/{space}",
            datatype=modelname,
            sub=subject,
            layer=str(layer),
            desc=str(k),
            suffix="model",
            ext="pkl",
        )
        pipeline = joblib.load(model_path)

        for target_lang in tqdm(
            target_languages,
            # leave=False,
            desc=f"tgt{k}",
            ncols=80,
            mininterval=5,
            disable=True,  # len(target_languages) == 1,
        ):
            target_lang = target_lang.upper()
            target_df = pd.read_csv(
                f"mats/{target_modelname}/{target_lang}/task-lpp{target_lang}.csv",
                index_col=0,
            )
            target_np = np.load(
                f"mats/{target_modelname}/{target_lang}/task-lpp{target_lang}_run-{test_run+1}.npy",
                mmap_mode="r",
            )

            target_embs = target_np[layer]

            run_df = target_df[target_df["section"] == test_run + 1].reset_index(
                drop=True
            )
            run_df.reset_index(names="word_index", inplace=True)
            sentence_slices = run_df.groupby("sentence_index")["word_index"].apply(
                lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1)
            )

            target_preds = pipeline.predict(torch.tensor(target_embs))
            target_preds = target_preds.numpy(force=True)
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
        desc=target_modelname,
        suffix="scores",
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
    )
    parser.add_argument("--target-modelname", required=True)
    parser.add_argument("--suffix", default="")
    _args = parser.parse_args()

    task_id = environ.get("SLURM_ARRAY_TASK_ID")
    if _args.subject is None and task_id is not None:
        _args.subject = task_id

    main(**vars(_args))
