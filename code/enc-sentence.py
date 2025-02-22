"""Compute encoding generalization across languages.
"""

import nibabel as nib
import numpy as np
from himalaya.scoring import correlation_score
from tqdm import tqdm
from util.constants import EN, FR, LANGS, N_RUNS, SUBS, TR
from util.path import Path
from util.transcript import get_aligned_transcripts

LANG2MODEL = {
    EN: "bert-base-uncased",
    # CN: "bert-base-chinese",
    FR: "bert-base-french-europeana-cased",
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
        root="grouped",
        datatype="func",
        sub="group",
        task="",
        run="",
        hemi="L",
        space="fsaverage6",
        suffix="bold",
        ext=".func.gii",
    )

    for run in tqdm(np.arange(N_RUNS), desc="run "):
        for group_lang in (EN, FR):
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{run:02d}"
            )
            group_data = nib.load(group_path).agg_data()

            for sub_lang in (EN, FR):

                modelname = LANG2MODEL[sub_lang]
                bold_path.update(datatype=modelname, layer=11)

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

                    bold_path.update(sub=sub)
                    predictions = np.load(bold_path, mmap_mode="r")
                    sub_data = predictions[f"preds_run-{run}"]

                    sub_parts = [sub_data[slc] for slc in section_indices]
                    sentence_sub_data = np.stack([p.mean(0) for p in sub_parts])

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
