"""Compute average time series for each language, run, and parcel across subjects.
"""

import nibabel as nib
import numpy as np
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, RAW_BOLD_SLICES, SUB_TO_RUN, SUBS
from util.path import Path


def main(root: str, hemi: str, space: str, **kwargs):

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
        for lang in LANGS:
            group_avg = None
            for sub in SUBS[lang]:
                sub_run = SUB_TO_RUN[sub][run]
                bold_path.update(task=f"lpp{lang}", sub=sub, run=sub_run)
                bold_gii = nib.load(bold_path)
                bold_data = bold_gii.agg_data()
                # bold_data = bold_data[RAW_BOLD_SLICES[lang], ...]

                if group_avg is None:
                    group_avg = np.zeros(bold_data.shape, dtype=bold_data.dtype)
                group_avg += bold_data

            group_avg /= len(SUBS[lang])

            clean_gii = nib.gifti.GiftiImage()
            clean_gii.add_gifti_data_array(nib.gifti.GiftiDataArray(group_avg))

            output_path = bold_path.copy()
            output_path.update(
                root="derivatives/grouped", sub=f"group{lang}", run=f"{1 + run:02d}"
            )
            output_path.mkdirs()
            nib.save(clean_gii, output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, default="derivatives/downsampled")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-p", "--space", type=str, default="schaefer1k")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
