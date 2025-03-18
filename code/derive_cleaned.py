"""Run confound regression"""

import warnings

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import maskers, signal
from nilearn.glm.first_level import glover_hrf
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUB_TO_RUN, SUBS, TR
from util.extract_confounds import get_confounds
from util.path import Path
from util.subject import get_bold_path

# for: DeprecationWarning: The default strategy for standardize is currently 'zscore'
warnings.filterwarnings("ignore", category=DeprecationWarning)

model = {
    "confounds": ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z", "cosine"],
    "aCompCor": [{"n_comps": 5, "tissue": "CSF"}, {"n_comps": 5, "tissue": "WM"}],
}


def get_fmriprep_confounds(bold_filepath: str) -> np.ndarray:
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
    return confounds


def get_stimuli_confounds(language: str, run: int) -> np.ndarray:
    confound_path = f"mats/confounds/task-lpp{language}_run-{run+1}.tsv"
    confounds_df = pd.read_csv(confound_path, sep="\t", index_col=0)
    confounds = confounds_df.to_numpy()
    confounds = np.nan_to_num(confounds, copy=False)
    return confounds


def clean(bold_filepath: str, confounds: np.ndarray, **kwargs) -> np.ndarray:

    space = bold_filepath["space"]
    if space.startswith("fs"):
        return clean_gifti(bold_filepath, confounds, **kwargs)
    elif space.startswith("MNI"):
        return clean_nifti(bold_filepath, confounds, **kwargs)
    else:
        raise ValueError(f"Unknown space: {space}")


def clean_nifti(
    bold_filepath: str, confounds: np.ndarray, masker, **kwargs
) -> np.ndarray:

    bold_new = masker.transform(bold_filepath, confounds=confounds)
    return masker.inverse_transform(bold_new)


def clean_gifti(bold_filepath: str, confounds: np.ndarray, **kwargs) -> np.ndarray:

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


def main(
    root: str, languages: list[str], space: str, hemi: str, overwrite: bool, **kwargs
):

    bold_path = get_bold_path(root, space, **kwargs)

    mask_path = "mats/tpl-MNIColin27native_desc-brain_mask.nii.gz"
    masker = maskers.NiftiMasker(
        mask_img=mask_path,
        standardize="zscore_sample",
        standardize_confounds=True,
        detrend=True,
        t_r=TR,
    ).fit()

    for language in tqdm(languages, ncols=80, mininterval=10):
        for run in tqdm(np.arange(N_RUNS), leave=False, ncols=80, mininterval=5):

            confounds = get_stimuli_confounds(language, run)
            # extra_confounds = get_fmriprep_confounds(language, run)

            for sub in tqdm(SUBS[language], leave=False, ncols=80, mininterval=1):
                sub_run_id = SUB_TO_RUN[sub][run]
                bold_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")

                output_path = bold_path.copy()
                output_path.update(
                    root=f"{root}/derivatives/cleaned",
                    datatype="func",
                    desc="cleaned",
                )
                output_path.mkdirs()

                if not output_path.isfile() or overwrite:
                    clean_bold = clean(bold_path, confounds=confounds, masker=masker)
                    nib.save(clean_bold, output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-r", "--root", required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-l", "--languages", nargs="+", default=LANGS)
    parser.add_argument("-d", "--desc", type=str)
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-w", "--overwrite", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
