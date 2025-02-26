"""Compute encoding generalization across languages.
"""

import nibabel as nib
import numpy as np
from himalaya.scoring import correlation_score
from tqdm import tqdm
from util.constants import CN, EN, FR, LANGS, N_RUNS, RAW_BOLD_SLICES, SUBS, TR
from util.path import Path
from util.transcript import get_aligned_transcript

# LANG2MODEL = {
#     EN: "bert-english",
#     CN: "bert-chinese",
#     FR: "bert-french",
# }

LANG2MODEL = {
    EN: "spectral",
    CN: "spectral",
    FR: "spectral",
}

LANG2MODEL = {
    EN: "bert-multi",
    CN: "bert-multi",
    FR: "bert-multi",
}


def main(**kwargs):

    bold_path = Path(
        root="results/encoding",
        datatype="",
        sub="*",
        layer="",
        ext=".npz",
    )

    group_path = Path(
        root="derivatives/grouped",
        datatype="func",
        sub="group",
        task="",
        run="",
        hemi="L",
        space="schaefer1k",
        suffix="bold",
        ext=".func.gii",
    )

    for run in tqdm(np.arange(N_RUNS), desc="run "):
        for group_lang in LANGS:
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{run + 1:02d}"
            )
            group_data = nib.load(group_path).agg_data()
            group_data = group_data[RAW_BOLD_SLICES[group_lang]]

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

                modelname = LANG2MODEL[sub_lang]
                bold_path.update(datatype=modelname, layer=11)  # NOTE layer
                # bold_path.update(datatype=modelname, layer="None")  # NOTE layer

                for sub in SUBS[sub_lang]:

                    bold_path.update(sub=sub)
                    predictions = np.load(bold_path, mmap_mode="r")
                    sub_data = predictions[f"preds_run-{run}"]

                    sub_parts = [sub_data[slc] for slc in section_indices]
                    sentence_sub_data = np.stack([p.mean(0) for p in sub_parts])

                    if len(sentence_group_data) != len(sentence_sub_data):
                        breakpoint()

                    scores = correlation_score(sentence_group_data, sentence_sub_data)

                    output_path = bold_path.copy()
                    del output_path["layer"]
                    output_path.update(
                        root="results/enc-sentence",
                        run=f"{run:02d}",
                        group=group_lang,
                        suffix="encoding",
                        ext=".npy",
                    )
                    output_path.mkdirs()
                    np.save(output_path, scores)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    # parser.add_argument("-l", "--language", required=True)
    # parser.add_argument("-m", "--modelname", required=True)
    # parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
