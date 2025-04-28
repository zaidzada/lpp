"""Compute spatial ISC
"""

import nibabel as nib
import numpy as np
from himalaya.scoring import correlation_score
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
    alignment_dict = np.load("mats/alignments.npz")

    for run in tqdm(np.arange(N_RUNS)):
        for group_lang in LANGS:
            group_path.update(
                task=f"lpp{group_lang}", run=f"{run:02d}", sub=f"group{group_lang}"
            )
            group_data = nib.load(group_path).agg_data()
            group_data = group_data[edge_slice]

            for sub_lang in LANGS:
                key = f"run-{run}_group-{group_lang}_subs-{sub_lang}"
                alignment1 = alignment_dict[key + "_i1"]
                alignment2 = alignment_dict[key + "_i2"]

                aligned_group_data = group_data[alignment1]

                for sub in SUBS[sub_lang]:
                    sub_run = SUB_TO_RUN[sub][run]
                    bold_path.update(task=f"lpp{sub_lang}", sub=sub, run=sub_run)
                    sub_data = nib.load(bold_path).agg_data()
                    sub_data = sub_data[RAW_BOLD_SLICES[sub_lang]]
                    sub_data = sub_data[edge_slice]

                    sub_data = sub_data[alignment2]
                    scores = correlation_score(aligned_group_data, sub_data)

                    output_path = bold_path.copy()
                    output_path.update(
                        root="results/spatial-temporal-aligned",
                        run=f"{run:02d}",
                        task=f"lpp{group_lang}2{sub_lang}",
                        ext=".npy",
                    )
                    output_path.mkdirs()
                    np.save(output_path, scores)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, default="downsampled")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-p", "--space", type=str, default="fsaverage6")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
