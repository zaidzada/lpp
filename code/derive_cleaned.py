"""Run confound regression"""

import warnings

import nibabel as nib
import numpy as np
from nilearn import maskers, signal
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

    confound_path = Path(
        root="derivatives/fmriprep",
        datatype="func",
        sub=bold_filepath["sub"],
        task=bold_filepath["task"],
        run=bold_filepath["run"],
        desc="confounds",
        suffix="timeseries",
        ext="tsv",
    )

    confounds = get_confounds(confound_path, model)
    confounds = confounds.to_numpy()
    confounds = np.hstack((confounds, extra_confounds))

    if bold_filepath["space"].startswith("fs"):
        return clean_gifti(bold_filepath, confounds)
    else:
        return clean_nifti(bold_filepath, confounds)


def clean_nifti(bold_filepath: str, confounds: np.ndarray) -> np.ndarray:

    mask_path = Path(
        root="derivatives/fmriprep",
        datatype="func",
        sub=bold_filepath["sub"],
        task=bold_filepath["task"],
        run=bold_filepath["run"],
        space=bold_filepath["space"],
        desc="brain",
        suffix="mask",
        ext="nii.gz",
    )

    masker = maskers.NiftiMasker(
        mask_img=mask_path,
        standardize="zscore_sample",
        standardize_confounds=True,
        detrend=True,
        t_r=TR,
    )
    bold_new = masker.fit_transform(bold_filepath, confounds=confounds)
    # TODO make an image
    return bold_new


def clean_gifti(bold_filepath: str, confounds: np.ndarray) -> np.ndarray:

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

    hrf = glover_hrf(TR, oversampling=1)
    hrf_word_rate = np.convolve(word_rate, hrf, mode="full")

    # expand to full run size
    n_samples = TRIAL_TRS[language][run]
    bold_slice = RAW_BOLD_SLICES[language]
    n_samples += bold_slice.start - bold_slice.stop

    confounds = np.zeros((n_samples, 1))
    confounds[bold_slice.start :, 0] = hrf_word_rate[: n_samples - bold_slice.start]

    return confounds


def main(
    root: str, languages: list[str], space: str, hemi: str, overwrite: bool, **kwargs
):

    ext = ".func.gii" if space.startswith("fs") else ".nii.gz"

    # TODO handle both
    # sub-CN001_task-lppCN_run-04_hemi-L_space-fsaverage6_bold.func.gii
    # sub-CN001_task-lppCN_run-09_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz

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

    bold_path = Path(
        root=root,
        sub="",
        task="",
        run="",
        space="MNI152NLin2009cAsym",
        desc="denoised",
        suffix="bold",
        ext=".nii.gz",
    )

    for language in tqdm(languages):
        for run in tqdm(np.arange(N_RUNS), leave=False):

            extra_confounds = get_language_confounds(language, run)

            for sub in tqdm(SUBS[language], leave=False):
                sub_run_id = SUB_TO_RUN[sub][run]
                bold_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")

                output_path = bold_path.copy()
                output_path.update(
                    root=f"{root}/derivatives/cleaned",
                    datatype="func",
                    desc="cleaned",
                    ext="npy",
                )
                output_path.mkdirs()

                if not output_path.isfile() or overwrite:
                    clean_bold = clean(bold_path, extra_confounds=extra_confounds)
                    nib.save(clean_bold, output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-r", "--root", required=True)
    parser.add_argument("-l", "--languages", nargs="+", default=LANGS)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-w", "--overwrite", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
