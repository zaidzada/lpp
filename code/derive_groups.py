"""Compute average time series for each language, run, and parcel across subjects."""

import numpy as np

# from nilearn.datasets import load_mni152_brain_mask
from nilearn.maskers import NiftiMasker
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUB_TO_RUN, SUBS
from util.subject import get_bold_path, load_bold


def main(root: str, language: list[str], space: str, overwrite: bool, **kwargs):

    bold_path = get_bold_path(root, space, **kwargs)

    if space.startswith("MNI"):
        mask_path = "mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
        masker = NiftiMasker(mask_path).fit()

    existing_files = 0

    for run in tqdm(np.arange(N_RUNS), desc="run ", ncols=80):
        for lang in tqdm(language, desc="lang", leave=False, ncols=80):

            output_path = bold_path.copy()
            output_path.update(
                root=f"{root}/derivatives/grouped",
                sub=f"group{lang}",
                task=f"lpp{lang}",
                run=f"{1 + run:02d}",
                ext="npy",
            )
            if output_path.isfile() and not overwrite:
                existing_files += 1
                continue

            group_avg = None
            for sub in tqdm(SUBS[lang], desc="subs", leave=False, ncols=80):
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)

                if masker is not None:
                    bold_data = masker.transform(bold_path)
                else:
                    bold_data = load_bold(bold_path)

                if group_avg is None:
                    group_avg = np.zeros(bold_data.shape, dtype=bold_data.dtype)
                group_avg += bold_data

            group_avg /= len(SUBS[lang])

            output_path.mkdirs()
            np.save(output_path, group_avg)

    if existing_files > 0 and not overwrite:
        print(existing_files, "existing files were not overwritten")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-l", "--language", nargs="+", default=LANGS)
    parser.add_argument("-d", "--desc", type=str)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("-w", "--overwrite", action="store_true")

    main(**vars(parser.parse_args()))
