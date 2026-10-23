import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import nibabel as nib
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    # from dtw import dtw
    from nilearn import image
    from surfplot import Plot
    from surfplot.utils import threshold

    from util.path import Path
    from util.plot import build_surf
    from util.constants import LANGS, N_RUNS, SUBS

    from neuromaps import transforms
    from neuromaps.datasets import fetch_fslr
    from nilearn.maskers import NiftiMasker

    return (
        LANGS,
        N_RUNS,
        NiftiMasker,
        Path,
        Plot,
        SUBS,
        build_surf,
        fetch_fslr,
        image,
        nib,
        np,
        plt,
        threshold,
        transforms,
    )


@app.cell
def _(NiftiMasker, fetch_fslr, transforms):
    surfaces = fetch_fslr()
    sulc_lh, sulc_rh = surfaces["sulc"]
    # surf_lh, surf_rh = surfaces["inflated"]
    surf_lh, surf_rh = surfaces["veryinflated"]

    masker = NiftiMasker(mask_img="../mats/tpl-MNIColin27native_desc-brain_mask.nii.gz").fit()
    mni152_3mm = transforms.fetch_atlas("MNI152", "3mm")["2009cAsym_T1w"]
    return masker, mni152_3mm, sulc_lh, sulc_rh, surf_lh, surf_rh


@app.cell
def _(Path):
    root = "../results/isc-temporal"

    bold_path = Path(
        root=root,
        datatype="",
        sub="*",
        task="",
        run="",
        space="MNIColin27native",
        desc="cleaned",
        suffix="bold",
        ext=".npy",
    )
    bold_path
    return (bold_path,)


@app.cell
def _(
    LANGS,
    N_RUNS,
    Plot,
    SUBS,
    bold_path,
    build_surf,
    image,
    masker,
    mni152_3mm,
    nib,
    np,
    sulc_lh,
    sulc_rh,
    surf_lh,
    surf_rh,
    threshold,
    transforms,
):
    # Functions

    def plot_brain(scores: np.ndarray, fig, ax, vmin: float, vmax: float):

        vol_data = masker.inverse_transform(scores)
        vol_data2 = image.resample_to_img(
            vol_data,
            mni152_3mm,
            force_resample=False,
            copy_header=True,
            interpolation="nearest",
        )
        nib.save(vol_data2, "tmp.nii")
        gii_lh, gii_rh = transforms.mni152_to_fslr("tmp.nii")

        # threshold after projection to avoid interpolation artefacts
        lh_data = threshold(gii_lh.agg_data(), vmin)
        rh_data = threshold(gii_rh.agg_data(), vmin)
        # lh_data, rh_data = gii_lh.agg_data(), gii_rh.agg_data()

        p = Plot(surf_lh=surf_lh, surf_rh=surf_rh, brightness=0.8)
        p.add_layer({"left": sulc_lh, "right": sulc_rh}, cmap="binary_r", cbar=False, alpha=0.7)
        p.add_layer(
            {"left": lh_data, "right": rh_data}, cmap="YlOrRd_r", color_range=(vmin, vmax)
        )

        build_surf(p, fig, ax, cbar_location="bottom")

    def get_scores_within_only(mapping: dict):
        all_scores_within = []
        for group_lang in LANGS:
            for sub in SUBS[group_lang]:
                sub_scores = []
                for run in range(N_RUNS):
                    bold_path.update(
                        datatype="MNIColin27native",
                        sub=sub,
                        task=f"lpp{group_lang}",
                        run=f"{run:02d}",
                    )
                    sub_scores.append(np.load(bold_path))
                all_scores_within.append(np.stack(sub_scores).mean(0))
        all_scores_within = np.stack(all_scores_within)
        return all_scores_within

    def get_scores_within(mapping: dict):
        all_scores_within = []
        for group_lang in LANGS:
            for sub in SUBS[group_lang]:
                sub_scores = []
                for run in range(N_RUNS):
                    bold_path.update(
                        datatype=mapping[group_lang],
                        sub=sub,
                        run=f"{run:02d}",
                        suffix=group_lang,
                    )
                    sub_scores.append(np.load(bold_path))
                all_scores_within.append(np.stack(sub_scores).mean(0))
        all_scores_within = np.stack(all_scores_within)
        return all_scores_within


    def get_scores_across(mapping: dict):
        all_scores_across = []
        for group_lang in LANGS:
            for sub_lang in LANGS:
                if group_lang == sub_lang:
                    continue
                for sub in SUBS[sub_lang]:
                    sub_scores = []
                    for run in range(N_RUNS):
                        bold_path.update(
                            datatype=mapping[sub_lang],
                            sub=sub,
                            run=f"{run:02d}",
                            group=group_lang,
                        )
                        # bold_path.update(suffix="shuffled")  # NOTE !
                        sub_scores.append(np.load(bold_path))
                    all_scores_across.append(np.stack(sub_scores).mean(0))
        all_scores_across = np.stack(all_scores_across)
        return all_scores_across

    return get_scores_within, get_scores_within_only, plot_brain


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # temporal
    """)
    return


@app.cell
def _(get_scores_within_only):
    isc_within = get_scores_within_only({"EN": "english", "FR": "french", "CN": "chinese"})
    avg_isc_within = isc_within.mean(0)
    isc_within.shape, avg_isc_within.shape
    return (avg_isc_within,)


@app.cell
def _(avg_isc_within, plot_brain, plt):
    vmin, vmax = 0.25, 0.4

    fig, ax = plt.subplots(dpi=200)

    plot_brain(avg_isc_within, fig, ax, vmin, vmax)

    fig.tight_layout()
    # fig.savefig('../figures/fig3/panel_b_within.svg')
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # sentence
    """)
    return


@app.cell
def _(bold_path):
    bold_path.update(
        root="../results/isc-sentence",
        datatype="",
        sub="*",
        task="",
        run="",
        space="MNIColin27native",
        desc="preproc",
        suffix="*",
        ext=".npy",
    )
    bold_path
    return


@app.cell
def _(get_scores_within):
    isc_sent_within = get_scores_within({"EN": "english", "FR": "french", "CN": "chinese"})
    return


if __name__ == "__main__":
    app.run()
