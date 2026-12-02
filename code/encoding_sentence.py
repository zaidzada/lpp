"""Compute encoding generalization across languages."""

import numpy as np
import pandas as pd
from himalaya.scoring import correlation_score, correlation_score_split
from nilearn.maskers import NiftiMasker
from sklearn.linear_model import LinearRegression
from tqdm import tqdm
from util.constants import CN, EN, FR, LANGS, N_RUNS, SUBS, TR
from util.path import Path

# from util.signal import phase_randomize
from util.subject import get_bold_path, load_bold
from util.transcript import get_aligned_transcript

LANG2MODEL = {
    "uBERT": {EN: "bert-english", CN: "bert-chinese", FR: "bert-french", "layer": 11},
    "uBERTl0": {
        EN: "bert-english",
        CN: "bert-chinese",
        FR: "bert-french",
        "layer": "0",
    },
    "uBERT-untrained": {
        EN: "bert-en-untrained",
        CN: "bert-cn-untrained",
        FR: "bert-fr-untrained",
        "layer": 11,
    },
    "spacy": {EN: "spacy-large", CN: "spacy-large", FR: "spacy-large", "layer": "None"},
    "spectral": {EN: "spectral", CN: "spectral", FR: "spectral", "layer": "None"},
    "spectral-v2": {
        EN: "spectral-v2",
        CN: "spectral-v2",
        FR: "spectral-v2",
        "layer": "None",
    },
    "mBERT": {EN: "bert-multi", CN: "bert-multi", FR: "bert-multi", "layer": 11},
    "whisper": {
        EN: "whisper-large",
        CN: "whisper-large",
        FR: "whisper-large",
        "layer": 16,
    },
    "whisper-english": {
        EN: "whisper-english",
        "layer": 12,
    },
    "goldfish": {
        EN: "goldfish-english",
        CN: "goldfish-chinese",
        FR: "goldfish-french",
        "layer": 8,
    },
    "goldfish-untrained": {
        EN: "goldfish-english-untrained",
        CN: "goldfish-chinese-untrained",
        FR: "goldfish-french-untrained",
        "layer": 8,
    },
}


def get_residuals(data: np.ndarray, confounds: np.ndarray) -> np.ndarray:
    model = LinearRegression().fit(confounds, data)
    residuals = data - model.predict(confounds)
    return residuals


def main(
    root: str,
    modelname: str,
    source_lang: list[str],
    target_lang: list[str],
    space: str,
    shuffle: bool,
    **kwargs,
):

    run_max_sentence = [None, 298, 506, None, None, 1069, 1274, 1439, None]

    bold_path = Path(root=f"results/encoding/{space}", sub="", layer="", ext="npz")

    banded = modelname.startswith("whisper")
    if banded:
        print("Using banded")
        bold_path = Path(
            root=f"results/encoding-banded/{space}", sub="", layer="", ext="npz"
        )

    group_path = get_bold_path(root, space, **kwargs)
    group_path.update(root=f"{root}/derivatives/grouped", sub="group", ext="npy")

    masker = None
    if space.startswith("MNI"):
        mask_path = "mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
        # mask_path = load_mni152_brain_mask()
        masker = NiftiMasker(mask_path).fit()

    for run in tqdm(np.arange(N_RUNS), desc="run", ncols=80):
        for group_lang in tqdm(target_lang, desc="tgt", leave=False, ncols=80):
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{run + 1:02d}"
            )
            if masker is not None and not kwargs.get("numpy", False):
                group_data = masker.transform(group_path)
            else:
                group_data = load_bold(group_path)
            # group_data = phase_randomize(group_data)  # control

            group_df = get_aligned_transcript(group_lang)
            group_df["onset"] += 6  # to account for HRF
            group_df["TR"] = group_df.onset.divide(TR).apply(np.floor).apply(int)
            group_run_df = group_df[group_df.section == run + 1]
            if run_max_sent := run_max_sentence[run]:
                group_run_df = group_run_df[
                    group_run_df["sentence_index"] <= run_max_sent
                ]

            section_indices = (
                group_run_df
                .groupby("sentence_index")["TR"]
                .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                .tolist()
            )
            parts = [group_data[slc] for slc in section_indices]
            sentence_group_data = np.stack([p.mean(0) for p in parts])

            # remove confounds at sentence level
            confound_path = Path(
                root="mats/confounds", task=f"lpp{group_lang}", run=run + 1, ext=".tsv"
            )
            group_confounds = pd.read_csv(confound_path, sep="\t", index_col=0)
            sentence_confounds = np.stack([
                group_confounds[slc].mean(axis=0) for slc in section_indices
            ])
            sentence_trs = np.array([len(p) for p in parts]).reshape(-1, 1)
            sentence_confounds = np.hstack((sentence_confounds, sentence_trs))
            sentence_group_data = get_residuals(sentence_group_data, sentence_confounds)

            if shuffle:
                rng = np.random.default_rng(42)
                sentence_group_data = rng.permutation(sentence_group_data)

            for sub_lang in tqdm(source_lang, desc="src", leave=False, ncols=80):
                sub_df = get_aligned_transcript(sub_lang)
                sub_df["onset"] += 6  # to account for HRF
                sub_df["TR"] = sub_df.onset.divide(TR).apply(np.floor).apply(int)
                sub_run_df = sub_df[sub_df.section == run + 1]
                if run_max_sent := run_max_sentence[run]:
                    sub_run_df = sub_run_df[
                        sub_run_df["sentence_index"] <= run_max_sent
                    ]

                section_indices = (
                    sub_run_df
                    .groupby("sentence_index")["TR"]
                    .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                    .tolist()
                )

                model_spec = LANG2MODEL[modelname]
                bold_path.update(
                    datatype=model_spec[sub_lang], layer=model_spec["layer"]
                )

                for sub in SUBS[sub_lang]:
                    bold_path.update(sub=sub)
                    predictions = np.load(bold_path, mmap_mode="r")
                    sub_data = predictions[f"preds_run-{run}"]

                    if not banded:
                        sub_parts = [sub_data[slc] for slc in section_indices]
                        sentence_sub_data = np.stack([p.mean(0) for p in sub_parts])
                        scores = correlation_score(
                            sentence_group_data, sentence_sub_data
                        )
                    else:
                        sub_parts = [sub_data[:, slc] for slc in section_indices]
                        sentence_sub_data = np.stack([p.mean(1) for p in sub_parts])
                        sentence_sub_data = np.swapaxes(sentence_sub_data, 0, 1)
                        scores = correlation_score_split(
                            sentence_group_data, sentence_sub_data
                        )

                    output_path = bold_path.copy()
                    del output_path["layer"]
                    output_path.update(
                        root="results/encoding-sentence",
                        datatype=output_path[
                            "datatype"
                        ],  # + modelname,  # if layer != 11
                        run=f"{run:02d}",
                        group=group_lang,
                        suffix="encoding" if not shuffle else "shuffled",
                        ext=".npy",
                    )
                    output_path.mkdirs()
                    np.save(output_path, scores)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("-p", "--space", type=str, required=True)
    parser.add_argument("-m", "--modelname", type=str, required=True)
    parser.add_argument("--target-lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--source-lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("-d", "--desc", type=str, default=None)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-s", "--shuffle", action="store_true")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
