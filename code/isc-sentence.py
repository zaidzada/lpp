"""Compute temporal ISC at the sentence-level.
"""

import nibabel as nib
import numpy as np
from himalaya.scoring import correlation_score
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, RAW_BOLD_SLICES, SUB_TO_RUN, SUBS, TR
from util.path import Path
from util.transcript import get_aligned_transcript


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
    group_path.update(root="derivatives/grouped", sub="group")

    for run in tqdm(np.arange(N_RUNS)):
        for group_lang in LANGS:
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{1 + run:02d}"
            )
            group_data = nib.load(group_path).agg_data()
            group_data = group_data[RAW_BOLD_SLICES[group_lang]]

            # permutation = np.random.permutation(range(len(group_data)))
            # group_data = group_data[permutation]

            group_df = get_aligned_transcript(group_lang)
            group_df["TR"] = group_df.onset.divide(TR).apply(np.floor).apply(int)
            section_indices = (
                group_df[group_df.section == run + 1]
                .groupby("sentence_index")["TR"]
                .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                .tolist()
            )
            parts = [group_data[slc] for slc in section_indices]
            sentence_group_data = np.stack([p.mean(0) for p in parts])

            for sub_lang in LANGS:
                sub_df = get_aligned_transcript(sub_lang)
                sub_df["TR"] = sub_df.onset.divide(TR).apply(np.floor).apply(int)
                section_indices = (
                    sub_df[sub_df.section == run + 1]
                    .groupby("sentence_index")["TR"]
                    .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                    .tolist()
                )

                for sub in SUBS[sub_lang]:
                    sub_run = SUB_TO_RUN[sub][run]
                    bold_path.update(task=f"lpp{sub_lang}", sub=sub, run=sub_run)
                    sub_data = nib.load(bold_path).agg_data()
                    sub_data = sub_data[RAW_BOLD_SLICES[sub_lang]]

                    sub_parts = [sub_data[slc] for slc in section_indices]
                    sentence_sub_data = np.stack([p.mean(0) for p in sub_parts])

                    scores = correlation_score(sentence_group_data, sentence_sub_data)

                    output_path = bold_path.copy()
                    output_path.update(
                        root="results/isc-sentence",
                        run=f"{run:02d}",
                        suffix=group_lang,
                        ext=".npy",
                    )
                    output_path.mkdirs()
                    np.save(output_path, scores)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, default="derivatives/downsampled")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-p", "--space", type=str, default="schaefer1k")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
