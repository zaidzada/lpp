"""Compute temporal ISC at the sentence-level."""

import numpy as np
import pandas as pd
from himalaya.scoring import correlation_score
from nilearn.maskers import NiftiMasker
from sklearn.linear_model import LinearRegression
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUB_TO_RUN, SUBS, TR
from util.path import Path
from util.subject import get_bold_path, load_bold
from util.transcript import get_aligned_transcript


def get_residuals(data: np.ndarray, confounds: np.ndarray) -> np.ndarray:
    model = LinearRegression().fit(confounds, data)
    residuals = data - model.predict(confounds)
    return residuals


def main(
    root: str, source_lang: list[str], target_lang: list[str], space: str, **kwargs
):

    run_max_sentence = [None, 298, 506, None, None, 1069, 1274, 1439, None]

    bold_path = get_bold_path(root, space, **kwargs)
    bold_path.update(ext=".nii.gz")  # NOTE overwrite numpy b/c group requires numpy

    group_path = bold_path.copy()
    group_path.update(root=f"{root}/derivatives/grouped", sub="group", ext="npy")

    masker = None
    if space.startswith("MNI"):
        mask_path = "mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
        # mask_path = load_mni152_brain_mask()
        masker = NiftiMasker(mask_path).fit()

    for run in tqdm(np.arange(N_RUNS), desc="run", ncols=80):
        for group_lang in tqdm(target_lang, desc="tgt", leave=False, ncols=80):
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{1 + run:02d}"
            )
            if masker is not None and not kwargs.get("numpy", False):
                group_data = masker.transform(group_path)
            else:
                group_data = load_bold(group_path)
            # group_data = phase_randomize(group_data)

            group_df = get_aligned_transcript(group_lang)
            group_df["onset"] += 6  # to account for HRF
            group_df["TR"] = group_df.onset.divide(TR).apply(np.floor).apply(int)
            group_run_df = group_df[group_df.section == run + 1]
            if run_max_sent := run_max_sentence[run]:
                group_run_df = group_run_df[
                    group_run_df["sentence_index"] <= run_max_sent
                ]

            section_indices = (
                group_run_df.groupby("sentence_index")["TR"]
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
            sentence_confounds = np.stack(
                [group_confounds[slc].mean(0) for slc in section_indices]
            )
            sentence_trs = np.array([len(p) for p in parts]).reshape(-1, 1)
            sentence_confounds = np.hstack((sentence_confounds, sentence_trs))
            sentence_group_data = get_residuals(sentence_group_data, sentence_confounds)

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
                    sub_run_df.groupby("sentence_index")["TR"]
                    .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                    .tolist()
                )

                for sub in SUBS[sub_lang]:
                    sub_run = SUB_TO_RUN[sub][run]
                    bold_path.update(task=f"lpp{sub_lang}", sub=sub, run=sub_run)

                    if masker is not None:
                        sub_data = masker.transform(bold_path)
                    else:
                        sub_data = load_bold(bold_path.fpath)
                        # sub_data = sub_data[RAW_BOLD_SLICES[sub_lang]]

                    sub_parts = [sub_data[slc] for slc in section_indices]
                    sentence_sub_data = np.stack([p.mean(0) for p in sub_parts])

                    scores = correlation_score(sentence_group_data, sentence_sub_data)

                    output_path = bold_path.copy()
                    output_path.update(
                        root="results/isc-sentence",
                        datatype=space,
                        run=f"{run:02d}",
                        suffix=group_lang,
                        ext=".npy",
                    )
                    output_path.mkdirs()
                    np.save(output_path, scores)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--target-lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--source-lang", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("-p", "--space", type=str, required=True)
    parser.add_argument("-d", "--desc", type=str, default=None)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
