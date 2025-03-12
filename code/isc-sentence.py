"""Compute temporal ISC at the sentence-level."""

import numpy as np
from himalaya.scoring import correlation_score
from nilearn.maskers import NiftiMasker
from scipy.fftpack import fft, ifft
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, RAW_BOLD_SLICES, SUB_TO_RUN, SUBS, TR
from util.path import Path
from util.subject import get_bold_path, load_bold
from util.transcript import get_aligned_transcript


def phase_randomize(data: np.ndarray, axis: int = 0, rng=None) -> np.ndarray:
    """Returns a vector of the same size and amplitude spectrum but with shuffled phase information.
    Adapted from https://github.com/brainiak/brainiak/blob/master/brainiak/utils/utils.py
    """

    n_examples, n_samples = data.shape
    if rng is None:
        rng = np.random.default_rng()

    # Get randomized phase shifts
    if n_samples % 2 == 0:
        pos_freq = np.arange(1, n_samples // 2)
        neg_freq = np.arange(n_samples - 1, n_samples // 2, -1)
    else:
        pos_freq = np.arange(1, (n_samples - 1) // 2 + 1)
        neg_freq = np.arange(n_samples - 1, (n_samples - 1) // 2, -1)

    phase_shifts = rng.random(size=(n_examples, len(pos_freq))) * 2 * np.pi

    # Fast Fourier transform along time dimension of data
    fft_data = fft(data, axis=axis)

    # Shift pos and neg frequencies symmetrically, to keep signal real
    # TODO: make these two lines respect the axis argument
    fft_data[:, pos_freq] *= np.exp(1j * phase_shifts)
    fft_data[:, neg_freq] *= np.exp(-1j * phase_shifts)

    # Inverse FFT to put data back in time domain
    shifted_data = np.real(ifft(fft_data, axis=axis))

    return shifted_data


def main(root: str, space: str, **kwargs):

    bold_path = get_bold_path(root, space, **kwargs)
    bold_path.update(ext=".nii.gz")  # NOTE overwrite numpy

    masker = None
    if space.startswith("MNI"):
        mask_path = "mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
        # mask_path = load_mni152_brain_mask()
        masker = NiftiMasker(mask_path).fit()

    group_path = bold_path.copy()
    group_path.update(root=f"{root}/derivatives/grouped", sub="group", ext="npy")

    for run in tqdm(np.arange(N_RUNS)):
        for group_lang in tqdm(LANGS, leave=False):
            group_path.update(
                sub=f"group{group_lang}", task=f"lpp{group_lang}", run=f"{1 + run:02d}"
            )
            if masker is not None and not kwargs.get("numpy", False):
                group_data = masker.transform(group_path)
            else:
                group_data = load_bold(group_path)
                group_data = group_data[RAW_BOLD_SLICES[group_lang]]
            # group_data = phase_randomize(group_data)

            group_df = get_aligned_transcript(group_lang)
            group_df["TR"] = group_df.onset.divide(TR).apply(np.floor).apply(int)  # + 2
            section_indices = (
                group_df[group_df.section == run + 1]
                .groupby("sentence_index")["TR"]
                .apply(lambda x: slice(x.iloc[0].item(), x.iloc[-1].item() + 1))
                .tolist()
            )
            # max_tr = len(group_data)
            # parts = [
            #     group_data[slc.start : min(slc.stop, max_tr)] for slc in section_indices
            # ]
            parts = [group_data[slc] for slc in section_indices]
            sentence_group_data = np.stack([p.mean(0) for p in parts])

            for sub_lang in tqdm(LANGS, leave=False):
                sub_df = get_aligned_transcript(sub_lang)
                sub_df["TR"] = sub_df.onset.divide(TR).apply(np.floor).apply(int)  # + 2
                section_indices = (
                    sub_df[sub_df.section == run + 1]
                    .groupby("sentence_index")["TR"]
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
                        sub_data = sub_data[RAW_BOLD_SLICES[sub_lang]]

                    # max_tr = len(sub_data)
                    # sub_parts = [
                    #     sub_data[slc.start : min(slc.stop, max_tr)]
                    #     for slc in section_indices
                    # ]
                    sub_parts = [sub_data[slc] for slc in section_indices]
                    sentence_sub_data = np.stack([p.mean(0) for p in sub_parts])

                    # if np.isnan(sentence_sub_data.sum()): breakpoint()
                    # sentence_group_data = np.where(np.isnan(sentence_group_data), 0, sentence_group_data)
                    # sentence_sub_data = np.where(np.isnan(sentence_sub_data), 0, sentence_sub_data)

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
    parser.add_argument("-p", "--space", type=str, required=True)
    parser.add_argument("-d", "--desc", type=str, default=None)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
