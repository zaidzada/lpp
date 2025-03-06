"""Spatially downsample surface data to atlas parcels.
"""

from os import path

import nibabel as nib
import numpy as np
import requests
from nilearn import image, maskers
from tqdm import tqdm
from util.constants import LANGS, N_RUNS, SUB_TO_RUN, SUBS, TR
from util.path import Path


def schaefer(
    parcels: int = 1000,
    networks: int = 17,
    kong: bool = True,
    space: str = "fsaverage6",
    data_dir: str = "mats",
):

    kong = "Kong2022_" if kong else ""
    filename = f"Schaefer2018_{parcels}Parcels_{kong}{networks}Networks"
    if space.startswith("fs"):
        subdir = f"FreeSurfer5.3/{space}/label/"
        filename += "_order.annot"
        filenames = ["lh." + filename, "rh." + filename]
    elif space.startswith("MNI"):
        subdir = "MNI/"
        filename += "_order_FSLMNI152_1mm.nii.gz"
        filenames = [filename]

    url = (
        "https://github.com/ThomasYeoLab/CBIG/raw/master/stable_projects/brain_parcellation/"
        f"Schaefer2018_LocalGlobal/Parcellations/{subdir}"
    )

    local_files = []
    for filename in filenames:
        local_fn = path.join(data_dir, filename)
        local_files.append(local_fn)
        if not path.isfile(local_fn):
            response = requests.get(url + filename)
            if not response.ok:
                raise RuntimeError("Unable to retrieve file " + url + filename)
            with open(local_fn, "wb") as f:
                f.write(response.content)

    return local_files


def main_nifti(root: str, space: str, **kwargs):
    files = schaefer(space="MNI152")
    atlas_label_img = files[0]

    bold_path = Path(
        root=root,
        # datatype="func",
        sub="",
        task="",
        run="",
        space=space,
        desc="cleaned",
        suffix="bold",
        ext=".npy",
    )

    brain_mask_path = Path(
        root="ds003643/derivatives/fmriprep",
        datatype="func",
        sub="",
        task="",
        run="",
        space=space,
        desc="brain",
        suffix="mask",
        ext="nii.gz",
    )

    bold_path.update(desc="denoised", ext=".nii.gz")

    for language in tqdm(LANGS):
        for run in tqdm(np.arange(N_RUNS), leave=False):
            for sub in tqdm(SUBS[language], leave=False):

                sub_run_id = SUB_TO_RUN[sub][run]
                bold_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")
                brain_mask_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")

                # resample atlas to data
                brain_mask = image.load_img(brain_mask_path)
                label_img = image.resample_img(
                    atlas_label_img,
                    interpolation="nearest",
                    target_shape=brain_mask.shape[:3],
                    target_affine=brain_mask.affine,
                    copy_header=True,
                    force_resample=False,
                )
                label_data = label_img.get_fdata()

                # get subject data
                masker = maskers.NiftiMasker(
                    mask_img=brain_mask,
                    standardize=None,
                    detrend=False,
                    t_r=TR,
                ).fit()
                # sub_flat_data = np.load(bold_path)
                # sub_img = masker.inverse_transform(sub_flat_data)
                sub_img = nib.load(bold_path)
                sub_data = sub_img.get_fdata()

                n_trs = sub_data.shape[-1]
                parcel_data = np.zeros((n_trs, 1000), dtype=sub_data.dtype)
                for i in range(1, 1001):
                    parcel_mask = label_data == i
                    parcel_data[:, i - 1] = sub_data[parcel_mask].mean(0)

                output_path = bold_path.copy()
                output_path.update(
                    root=f"{root}/derivatives/downsampled", desc="schaefer1k"
                )
                output_path.mkdirs()
                np.save(output_path, parcel_data)


def main(root: str, language: list[str], hemi: str, space: str, **kwargs):

    files = schaefer()
    lh_labels, _, lh_names = nib.freesurfer.io.read_annot(files[0])
    rh_labels, _, rh_names = nib.freesurfer.io.read_annot(files[1])

    # cache masks
    lh_parc_masks = {i: lh_labels == i for i in range(1, len(lh_names))}
    rh_parc_masks = {i: rh_labels == i for i in range(1, len(rh_names))}

    names = lh_names
    masks = lh_parc_masks
    if hemi == "R":
        names = rh_names
        masks = rh_parc_masks

    bold_path = Path(
        root=root,
        datatype="func",
        sub="",
        task="",
        run="",
        hemi=hemi,
        space=space,
        suffix="bold",
        ext=".func.gii",
    )

    for language in tqdm(language):
        for run in tqdm(np.arange(N_RUNS), leave=False):
            for sub in tqdm(SUBS[language], leave=False):
                sub_run_id = SUB_TO_RUN[sub][run]
                bold_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")

                output_path = bold_path.copy()
                output_path.update(
                    root=f"{root}/derivatives/downsampled", space="schaefer1k"
                )
                if output_path.isfile():
                    continue

                bold_gii = nib.load(bold_path)
                bold_data = bold_gii.agg_data()

                parcel_data = np.zeros(
                    (len(bold_data), len(names) - 1), dtype=bold_data.dtype
                )
                for i in range(1, len(names)):
                    parcel_mask = masks[i]
                    parcel_data[:, i - 1] = bold_data[:, parcel_mask].mean(-1)

                clean_gii = nib.gifti.GiftiImage(
                    header=bold_gii.header, extra=bold_gii.extra
                )
                clean_gii.add_gifti_data_array(nib.gifti.GiftiDataArray(parcel_data))

                output_path.mkdirs()
                nib.save(clean_gii, output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("-l", "--languages", nargs="+", default=LANGS)
    parser.add_argument("-p", "--space", type=str, default="fsaverage6")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-v", "--verbose", action="store_true")

    main_nifti(**vars(parser.parse_args()))
