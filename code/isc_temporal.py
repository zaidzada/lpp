"""Compute temporal ISC within each language group."""

import nibabel as nib
import numpy as np
from himalaya.scoring import correlation_score
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUB_TO_RUN, SUBS
from util.path import Path
from util.subject import get_bold_path, load_bold


def main_nifti(root: str, language: list[str], space: str, **kwargs):
    # from nilearn.datasets import load_mni152_brain_mask
    # from nilearn.image import resample_img
    from nilearn.maskers import NiftiMasker

    bold_path = get_bold_path(root, space, **kwargs)

    if space.startswith("MNI"):
        mask_path = "mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
        # mask_path = load_mni152_brain_mask()
        masker = NiftiMasker(mask_path).fit()

    group_path = bold_path.copy()
    group_path.update(root=f"{root}/derivatives/grouped", ext=".npy")

    edge_slice = slice(5, -5)

    for run in tqdm(np.arange(N_RUNS), ncols=80):
        for lang in tqdm(language, leave=False, ncols=80):
            group_path.update(sub=f"group{lang}", task=f"lpp{lang}", run=f"{1+run:02d}")
            group_data = np.load(group_path)
            group_data = group_data[edge_slice]

            for sub in tqdm(SUBS[lang], leave=False, ncols=80):
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                sub_data = masker.transform(bold_path)

                scores = correlation_score(group_data, sub_data[edge_slice])

                output_path = bold_path.copy()
                output_path.update(
                    root="results/isc-temporal",
                    datatype=space,
                    run=f"{run:02d}",
                    ext=".npy",
                )
                output_path.mkdirs()
                np.save(output_path, scores)


def main_gifti(root: str, hemi: str, space: str, **kwargs):

    bold_path = Path(
        root=root,
        datatype="func",
        sub="*",
        task="",
        run="",
        hemi=hemi,
        space=space,
        suffix="bold",
        ext=".func.gii",
    )

    group_path = bold_path.copy()
    group_path.update(root=f"{root}/derivatives/grouped", ext="npy")

    bold_path = Path(
        root=root,
        datatype="func",
        sub="*",
        task="",
        run="",
        hemi=hemi,
        # space="schaefer1k",
        space=space,
        suffix="bold",
        ext=".func.gii",
    )
    group_path = bold_path.copy()
    # group_path.update(root=f"{root}/derivatives/grouped", ext=".func.gii")
    group_path.update(root=f"{root}/derivatives/grouped", ext="npy")

    edge_slice = slice(5, -5)

    for run in tqdm(np.arange(N_RUNS), ncols=80):
        for lang in tqdm(LANGS, leave=False, ncols=80):
            group_path.update(sub=f"group{lang}", task=f"lpp{lang}", run=f"{1+run:02d}")
            # group_data = nib.load(group_path).agg_data()
            group_data = np.load(group_path)
            group_data = group_data[edge_slice]

            for sub in tqdm(SUBS[lang], leave=False, ncols=80):
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                # sub_data = np.load(bold_path)
                sub_data = nib.load(bold_path).agg_data()
                # sub_data = sub_data[RAW_BOLD_SLICES[lang]]

                scores = correlation_score(group_data, sub_data[edge_slice])

                output_path = bold_path.copy()
                output_path.update(
                    root="results/temporal-isc",
                    run=f"{run:02d}",
                    datatype=space,
                    ext=".npy",
                )
                output_path.mkdirs()
                np.save(output_path, scores)


def main_numpy(root: str, hemi: str, space: str, **kwargs):

    bold_path = Path(
        root=root,
        # datatype="func",
        sub="",
        task="",
        run="",
        # hemi=hemi,
        space=space,
        desc="schaefer1k",
        suffix="bold",
        ext=".npy",
    )
    group_path = bold_path.copy()
    group_path.update(root=f"{root}/derivatives/grouped", ext="npy")

    bold_path.update(ext="nii.gz.npy")  # for tedana

    edge_slice = slice(5, -5)

    for run in tqdm(np.arange(N_RUNS), ncols=80):
        for lang in tqdm(LANGS, leave=False, ncols=80):
            group_path.update(sub=f"group{lang}", task=f"lpp{lang}", run=f"{1+run:02d}")
            group_data = np.load(group_path)
            group_data = group_data[edge_slice]

            for sub in tqdm(SUBS[lang], leave=False, ncols=80):
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                sub_data = np.load(bold_path)

                scores = correlation_score(group_data, sub_data[edge_slice])

                output_path = bold_path.copy()
                output_path.update(
                    root="results/temporal-isc",
                    run=f"{run:02d}",
                    datatype=space,
                    ext=".npy",
                )
                output_path.mkdirs()
                np.save(output_path, scores)


def main(space: str, **kwargs):
    if kwargs.get("numpy"):
        main_numpy(space=space, **kwargs)
    elif space.startswith("fs"):
        main_gifti(space=space, **kwargs)
    elif space.startswith("MNI"):
        main_nifti(space=space, **kwargs)
    else:
        raise ValueError(f"Unknown space: {space}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-l", "--language", nargs="+", default=LANGS)
    parser.add_argument("-d", "--desc", type=str, default=None)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
