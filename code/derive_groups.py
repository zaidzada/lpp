"""Compute average time series for each language, run, and parcel across subjects."""

import nibabel as nib
import numpy as np
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUB_TO_RUN, SUBS
from util.path import Path


def main_colin(root: str, language: list[str], space: str, overwrite: bool, **kwargs):
    from nilearn.image import resample_img
    from nilearn.maskers import NiftiMasker

    bold_path = Path(
        root=root,
        datatype="func",
        sub="FR001",
        task="lppFR",
        run="01",
        space=space,
        desc="preproc",
        suffix="bold",
        ext=".nii.gz",
    )

    sub_img = nib.load(bold_path)
    mask_path = "mats/tpl-MNIColin27_desc-brain_mask.nii.gz"
    mask_img = resample_img(
        mask_path,
        target_shape=sub_img.shape[:3],
        target_affine=sub_img.affine,
        interpolation="nearest",
        copy_header=True,
        force_resample=False,
    )
    masker = NiftiMasker(mask_img).fit()

    for run in tqdm(np.arange(N_RUNS), desc="run "):
        for lang in tqdm(language, desc="lang", leave=False):

            output_path = bold_path.copy()
            output_path.update(
                root=f"{root}/derivatives/grouped",
                sub=f"group{lang}",
                task=f"task{lang}",
                run=f"{1 + run:02d}",
                ext=".npy",
            )
            if output_path.isfile() and not overwrite:
                print("skipping", run, lang)
                continue

            group_avg = None
            for sub in tqdm(SUBS[lang], desc="subs", leave=False):
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                sub_img = nib.load(bold_path)
                bold_data = masker.transform(sub_img)

                if group_avg is None:
                    group_avg = np.zeros(bold_data.shape, dtype=bold_data.dtype)
                group_avg += bold_data

            group_avg /= len(SUBS[lang])

            output_path.mkdirs()
            np.save(output_path, group_avg)


def main_nifti(root: str, language: list[str], space: str, **kwargs):

    bold_path = Path(
        root=root,
        # datatype="func",
        sub="",
        task="",
        run="",
        space=space,
        desc="schaefer1k",
        # desc="cleaned",
        suffix="bold",
        ext=".nii.gz.npy",
    )

    for run in tqdm(np.arange(N_RUNS), desc="run "):
        for lang in language:
            group_avg = None
            for sub in SUBS[lang]:
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                bold_data = np.load(bold_path)

                if group_avg is None:
                    group_avg = np.zeros(bold_data.shape, dtype=bold_data.dtype)
                group_avg += bold_data

            group_avg /= len(SUBS[lang])

            output_path = bold_path.copy()
            output_path.update(
                root=f"{root}/derivatives/grouped",
                sub=f"group{lang}",
                run=f"{1 + run:02d}",
                ext=".npy",
            )
            output_path.mkdirs()
            np.save(output_path, group_avg)


def main_gifti(root: str, language: list[str], hemi: str, space: str, **kwargs):

    bold_path = Path(
        root=root,
        datatype="func",
        sub="*",
        task="lpp",
        run="",
        hemi=hemi,
        space=space,
        suffix="bold",
        ext=".func.gii",
    )

    for run in tqdm(np.arange(N_RUNS), desc="run "):
        for lang in tqdm(language, desc="lang", leave=False):
            group_avg = None
            for sub in tqdm(SUBS[lang], desc="subs", leave=False):
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                bold_gii = nib.load(bold_path)
                bold_data = bold_gii.agg_data()

                if group_avg is None:
                    group_avg = np.zeros(bold_data.shape, dtype=bold_data.dtype)
                group_avg += bold_data

            group_avg /= len(SUBS[lang])

            # group_gii = nib.gifti.GiftiImage()
            # group_gii.add_gifti_data_array(nib.gifti.GiftiDataArray(group_avg))

            output_path = bold_path.copy()
            output_path.update(
                root=f"{root}/derivatives/grouped",
                sub=f"group{lang}",
                run=f"{1 + run:02d}",
                ext="npy",
            )
            output_path.mkdirs()
            # nib.save(group_gii, output_path)
            np.save(output_path, group_avg)


def main(space: str, **kwargs):
    if space.startswith("fs"):
        main_gifti(space=space, **kwargs)
    elif space.startswith("MNIColin"):
        main_colin(space=space, **kwargs)
    elif space.startswith("MNI152"):
        main_nifti(space=space, **kwargs)
    else:
        raise ValueError(f"Unknown space: {space}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-l", "--language", nargs="+", default=LANGS)
    parser.add_argument("-d", "--desc", default="schaefer1k")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-w", "--overwrite", action="store_true")

    main(**vars(parser.parse_args()))
