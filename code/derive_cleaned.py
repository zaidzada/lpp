"""Run confound regression
"""

import warnings

import nibabel as nib
import numpy as np
from nilearn import signal
from nilearn.glm.first_level import glover_hrf
from tqdm import tqdm
from util.constants import (
    LANGS,
    N_RUNS,
    RAW_BOLD_SLICES,
    SUB_TO_RUN,
    SUBS,
    TR,
    TRIAL_TRS,
)
from util.extract_confounds import get_confounds
from util.path import Path
from util.transcript import get_transcript

# for: DeprecationWarning: The default strategy for standardize is currently 'zscore'
warnings.filterwarnings("ignore", category=DeprecationWarning)

model = {
    "confounds": ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z", "cosine"],
    "aCompCor": [{"n_comps": 5, "tissue": "CSF"}, {"n_comps": 5, "tissue": "WM"}],
}


def clean(bold_filepath: str, extra_confounds: np.ndarray) -> np.ndarray:

    confound_path = bold_filepath.copy()
    del confound_path["space"], confound_path["hemi"]
    confound_path.update(desc="confounds", suffix="timeseries", ext="tsv")

    confounds = get_confounds(confound_path, model)
    confounds = confounds.to_numpy()
    confounds = np.hstack((confounds, extra_confounds))

    bold_gii = nib.load(bold_filepath)
    bold = bold_gii.agg_data()

    bold_clean = signal.clean(
        bold.T,
        confounds=confounds,
        detrend=True,
        t_r=TR,
        ensure_finite=True,
        standardize="zscore_sample",
        standardize_confounds=True,
    )

    clean_gii = nib.gifti.GiftiImage(header=bold_gii.header, extra=bold_gii.extra)
    clean_gii.add_gifti_data_array(nib.gifti.GiftiDataArray(bold_clean))
    return clean_gii


def get_language_confounds(language: str, run: int) -> np.ndarray:
    transcript_df = get_transcript(language, add_sentence_index=True)
    transcript_df["TR"] = transcript_df.onset.divide(TR).apply(np.floor).apply(int)
    section_df = transcript_df[transcript_df["section"] == run + 1]
    word_rate = section_df.groupby("TR")["word"].count().to_numpy()

    # TODO picture in first run?

    hrf = glover_hrf(TR, oversampling=1)
    hrf_word_rate = np.convolve(word_rate, hrf, mode="full")

    # expand to full run size
    n_samples = TRIAL_TRS[language][run]
    bold_slice = RAW_BOLD_SLICES[language]
    n_samples += bold_slice.start - bold_slice.stop

    confounds = np.zeros((n_samples, 1))
    confounds[bold_slice.start :, 0] = hrf_word_rate[: n_samples - bold_slice.start]

    return confounds


def main(root: str, languages: list[str], hemi: str, overwrite: bool, **kwargs):

    bold_path = Path(
        root=root,
        datatype="func",
        sub="",
        task="",
        run="",
        hemi=hemi,
        space="fsaverage6",
        suffix="bold",
        ext=".func.gii",
    )

    for language in tqdm(languages):
        for run in tqdm(np.arange(N_RUNS), leave=False):

            extra_confounds = get_language_confounds(language, run)

            for sub in tqdm(SUBS[language], leave=False):
                sub_run_id = SUB_TO_RUN[sub][run]
                bold_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")

                output_path = bold_path.copy()
                output_path.update(root="derivatives/cleaned")
                output_path.mkdirs()

                breakpoint()
                if not output_path.isfile() or overwrite:
                    clean_gii = clean(bold_path, extra_confounds=extra_confounds)
                    nib.save(clean_gii, output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, default="derivatives/fmriprep")
    parser.add_argument("-l", "--languages", nargs="+", default=LANGS)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-w", "--overwrite", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
