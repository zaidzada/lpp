"""Evaluate encoding models with other embeddings"""

import warnings
from collections import defaultdict

import joblib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from encoding import get_features, get_sub_bold
from himalaya.backend import set_backend
from himalaya.scoring import correlation_score
from nilearn.maskers import NiftiMasker
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUBS, TRIAL_TRS
from util.path import Path
from util.subject import get_bold_path, load_bold
from util.transcript import get_aligned_transcript

warnings.filterwarnings("ignore", category=FutureWarning)


set_backend("torch")

# this forces pytorch to load CUDA tensors on CPU instead
# https://stackoverflow.com/a/78399538
torch.serialization.register_package(0, lambda x: x.device.type, lambda x, _: x.cpu())


def main(
    root: str,
    modelname: str,
    source_lang: list[str],
    target_lang: list[str],
    space: str,
    layer: int,
    suffix: str,
    **kwargs,
):

    group_path = get_bold_path(root, space, **kwargs)
    group_path.update(root=f"{root}/derivatives/grouped", sub="group", ext="npy")

    masker = NiftiMasker(
        mask_img="mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
    ).fit()
    # affine = nib.load(masker.mask_img).affine

    for group_lang in tqdm(target_lang, desc="tgt", ncols=80):
        _, lang_embs = get_features(group_lang, modelname, layer=layer)
        run_bounds = np.cumsum([0] + TRIAL_TRS[group_lang])

        for run in tqdm(np.arange(N_RUNS), desc="run", leave=False, ncols=80):
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{run + 1:02d}"
            )
            if masker is not None and not kwargs.get("numpy", False):
                group_data = masker.transform(group_path)
            else:
                group_data = load_bold(group_path)

            group_embs = lang_embs[run_bounds[run] : run_bounds[run + 1]]

            for sub_lang in tqdm(source_lang, desc="src", leave=False, ncols=80):
                if sub_lang == group_lang:
                    continue

                results = []
                for sub in tqdm(SUBS[sub_lang], desc="sub", leave=False, ncols=80):
                    model_path = Path(
                        root=f"results/encoding/{space}",
                        datatype=modelname,
                        sub=sub,
                        layer=str(layer),
                        desc=str(run),
                        suffix="model",
                        ext="pkl",
                    )
                    pipeline = joblib.load(model_path)

                    target_preds = pipeline.predict(torch.tensor(group_embs))
                    target_preds = target_preds.numpy(force=True)

                    target_corrs = correlation_score(group_data, target_preds)
                    results.append(target_corrs.numpy(force=True))

                # save
                output_path = Path(
                    root=f"results/encoding/{space}",
                    sub=group_path["sub"],
                    run=str(run),
                    layer=str(layer),
                    datatype=f"{modelname}{suffix}",
                    desc=f"from{sub_lang}",
                    suffix="scores",
                    ext="npy",
                )
                output_path.mkdirs()
                np.save(output_path, np.stack(results))


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-m", "--modelname", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--target-lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--source-lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--desc", type=str)
    parser.add_argument("--hemi", type=str)
    parser.add_argument("--numpy", action="store_true")
    parser.add_argument("--suffix", default="")
    _args = parser.parse_args()

    main(**vars(_args))
