"""Spatially downsample surface data to atlas parcels."""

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


def main_nifti(root: str, languages: list[str], space: str, overwrite: bool, **kwargs):
    files = schaefer(space="MNI152")
    atlas_label_img = files[0]

    bold_path = Path(
        root=root,
        datatype="func",
        sub="",
        task="",
        run="",
        space=space,
        desc="preproc",
        suffix="bold",
        ext=".nii.gz",
    )

    mask_img = nib.load(f"mats/tpl-{space}_desc-brain_mask.nii.gz")
    existing_files = 0

    for language in tqdm(languages):
        for run in tqdm(np.arange(N_RUNS), leave=False):
            for sub in tqdm(SUBS[language], leave=False):
                sub_run_id = SUB_TO_RUN[sub][run]
                bold_path.update(sub=sub, run=sub_run_id, task=f"lpp{language}")

                output_path = bold_path.copy()
                output_path.update(
                    root=f"{root}/derivatives/downsampled", desc="schaefer1k", ext="npy"
                )
                if output_path.isfile() and not overwrite:
                    existing_files += 1
                    continue

                # resample atlas to data
                masker = maskers.NiftiLabelsMasker(
                    atlas_label_img,
                    mask_img=mask_img,
                    resampling_target="data",
                )
                parcel_data = masker.fit_transform(bold_path)

                output_path.mkdirs()
                np.save(output_path, parcel_data)

    if existing_files > 0 and not overwrite:
        print(existing_files, "existing files were not overwritten")


def main_gifti(root: str, language: list[str], hemi: str, space: str, **kwargs):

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


def main(space: str, **kwargs):
    if space.startswith("fs"):
        main_gifti(space=space, **kwargs)
    elif space.startswith("MNI"):
        main_nifti(space=space, **kwargs)
    else:
        raise ValueError(f"Unknown space: {space}")


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("-p", "--space", required=True)
    parser.add_argument("-l", "--languages", nargs="+", default=LANGS)
    parser.add_argument("-d", "--desc")
    parser.add_argument("-e", "--hemi", type=str, default="L")
    parser.add_argument("-n", "--numpy", action="store_true")
    parser.add_argument("-w", "--overwrite", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    main(**vars(parser.parse_args()))
