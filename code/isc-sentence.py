"""Compute temporal ISC within each language group.
"""

import nibabel as nib
import numpy as np
from himalaya.scoring import correlation_score
from tqdm import tqdm
from util.constants import EN, FR, LANGS, N_RUNS, RAW_BOLD_SLICES, SUB_TO_RUN, SUBS, TR
from util.path import Path
from util.transcript import get_aligned_transcripts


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
    group_path.update(root="grouped", sub="group")

    for run in tqdm(np.arange(N_RUNS)):
        for group_lang in (EN, FR):
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{run:02d}"
            )
            group_data = nib.load(group_path).agg_data()

            # permutation = np.random.permutation(range(len(group_data)))
            # group_data = group_data[permutation]

            for sub_lang in (EN, FR):

                group_lang_df, sub_lang_df = get_aligned_transcripts(
                    group_lang, sub_lang
                )
                group_lang_df["TR"] = (
                    group_lang_df.onset.divide(TR).apply(np.floor).apply(int)
                )
                section_indices = (
                    group_lang_df[group_lang_df.section == run + 1]
                    .groupby("sentence_index")["TR"]
                    .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                    .tolist()
                )
                parts = [group_data[slc] for slc in section_indices]
                sentence_group_data = np.stack([p.mean(0) for p in parts])

                sub_lang_df["TR"] = (
                    sub_lang_df.onset.divide(TR).apply(np.floor).apply(int)
                )
                section_indices = (
                    sub_lang_df[sub_lang_df.section == run + 1]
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
    parser.add_argument("--root", type=str, default="downsampled")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-p", "--space", type=str, default="fsaverage6")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
