"""Run confound regression
"""

import warnings

import nibabel as nib
import numpy as np
from nilearn import signal
from tqdm import tqdm
from util.constants import TR
from util.extract_confounds import get_confounds
from util.path import Path

# for: DeprecationWarning: The default strategy for standardize is currently 'zscore'
warnings.filterwarnings("ignore", category=DeprecationWarning)

model = {
    "confounds": ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z", "cosine"],
    "aCompCor": [{"n_comps": 5, "tissue": "CSF"}, {"n_comps": 5, "tissue": "WM"}],
}


def clean(bold_filepath: str) -> np.ndarray:

    confound_path = Path.frompath(bold_filepath)
    del confound_path["space"], confound_path["hemi"]
    confound_path.update(desc="confounds", suffix="timeseries", ext="tsv")

    if confound_path.isfile():
        confounds = get_confounds(confound_path, model)

        bold_gii = nib.load(bold_filepath)
        bold = bold_gii.agg_data()

        bold_clean = signal.clean(
            bold.T,
            confounds=confounds.to_numpy(),
            detrend=True,
            t_r=TR,
            ensure_finite=True,
            standardize="zscore_sample",
            standardize_confounds=True,
        )

        clean_gii = nib.gifti.GiftiImage(header=bold_gii.header, extra=bold_gii.extra)
        clean_gii.add_gifti_data_array(nib.gifti.GiftiDataArray(bold_clean))
        return clean_gii

    else:
        print("No confounds path found:", confound_path.fpath)

    return None


def main(root: str, sub: str, task: str, run: str, hemi: str, space: str, **kwargs):

    bold_path = Path(
        root=root,
        datatype="func",
        sub=sub,
        task=task,
        run=run,
        hemi=hemi,
        space=space,
        suffix="bold",
        ext=".func.gii",
    )

    for filepath in tqdm(list(bold_path.match())):
        clean_gii = clean(filepath)
        if clean_gii is None:
            continue

        output_path = Path.frompath(filepath)
        output_path.update(root="cleaned")
        output_path.mkdirs()

        nib.save(clean_gii, output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, default="fmriprep")
    parser.add_argument("-s", "--sub", type=str, default="*")
    parser.add_argument("-t", "--task", type=str, default="*")
    parser.add_argument("-r", "--run", type=str, default="*")
    parser.add_argument("-e", "--hemi", type=str, default="*")
    parser.add_argument("-p", "--space", type=str, default="fsaverage6")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
