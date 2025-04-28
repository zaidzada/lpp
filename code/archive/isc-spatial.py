"""Compute spatial ISC
"""

import nibabel as nib
import numpy as np
from scipy.spatial.distance import cdist
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, RAW_BOLD_SLICES, SUB_TO_RUN, SUBS
from util.path import Path


def main(root: str, hemi: str, space: str, **kwargs):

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
    group_path.update(root="grouped")

    edge_slice = slice(5, -5)
    parcel_mask = np.load("mats/narratives-parcels-0.1.npy")

    for run in tqdm(np.arange(N_RUNS)):
        for group_lang in LANGS:
            group_path.update(
                task=f"lpp{group_lang}", run=f"{run:02d}", sub=f"group{group_lang}"
            )
            group_data = nib.load(group_path).agg_data()
            group_data = group_data[edge_slice, parcel_mask]

            # this can be optimized because we're currently loading in subject's data 3 times
            # can keep it in memory instead
            for sub_lang in LANGS:
                for sub in SUBS[sub_lang]:
                    sub_run = SUB_TO_RUN[sub][run]
                    bold_path.update(task=f"lpp{sub_lang}", sub=sub, run=sub_run)
                    sub_data = nib.load(bold_path).agg_data()
                    sub_data = sub_data[RAW_BOLD_SLICES[sub_lang]]

                    rdm = cdist(
                        group_data,
                        sub_data[edge_slice, parcel_mask],
                        metric="correlation",
                    )

                    output_path = bold_path.copy()
                    output_path.update(
                        root="results/spatial-isc",
                        run=f"{run:02d}",
                        task=f"lpp{group_lang}2{sub_lang}",
                        ext=".npy",
                    )
                    output_path.mkdirs()
                    np.save(output_path, rdm)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, default="downsampled")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-p", "--space", type=str, default="fsaverage6")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
