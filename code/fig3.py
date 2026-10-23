import marimo

__generated_with = "0.23.6"
app = marimo.App()


@app.cell
def _():
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    from nilearn import image
    from nilearn.maskers import NiftiMasker
    from scipy.stats import false_discovery_control, ttest_1samp
    from neuromaps import transforms
    from neuromaps.datasets import fetch_fslr
    from surfplot import Plot
    from surfplot.utils import threshold
    from util.constants import LANGS, EN, CN, FR, SUBS, N_RUNS
    from util.path import Path
    from util.plot import build_surf

    plt.style.use("presentation.mplstyle")
    return (
        CN,
        EN,
        FR,
        LANGS,
        N_RUNS,
        NiftiMasker,
        Path,
        Plot,
        SUBS,
        build_surf,
        false_discovery_control,
        fetch_fslr,
        image,
        nib,
        np,
        plt,
        threshold,
        transforms,
        ttest_1samp,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Functions
    """)
    return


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
                        group=group_lang,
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

    return get_scores_across, get_scores_within, plot_brain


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
    space = "MNIColin27native"
    root = f"../results/encoding/{space}"

    root = "../results/encoding-sentence"

    bold_path = Path(
        root=root,
        datatype="",
        sub="*",
        run="",
        group="",
        suffix="encoding",
        ext=".npy",
    )
    bold_path
    return (bold_path,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # BERT, spacy, layer0, multi
    """)
    return


@app.cell
def _(CN, EN, FR, get_scores_across, get_scores_within):
    models_multi = {EN: "bert-multi", CN: "bert-multi", FR: "bert-multi"}
    models_spacy = {EN: "spacy-large", CN: "spacy-large", FR: "spacy-large"}
    models_bert0 = {EN: "bert-englishuBERTl0", CN: "bert-chineseuBERTl0", FR: "bert-frenchuBERTl0"}
    models_bert = {EN: "bert-english", CN: "bert-chinese", FR: "bert-french"}

    chosen_model = models_spacy

    actual_scores_within = get_scores_within(chosen_model)
    actual_scores_across = get_scores_across(chosen_model)
    return actual_scores_across, actual_scores_within


@app.cell
def _(CN, EN, FR, get_scores_across, get_scores_within):
    untrained_scores_within = get_scores_within({
        EN: "bert-en-untrained",
        CN: "bert-cn-untrained",
        FR: "bert-fr-untrained",
    })

    untrained_scores_across = get_scores_across({
        EN: "bert-en-untrained",
        CN: "bert-cn-untrained",
        FR: "bert-fr-untrained",
    })
    return untrained_scores_across, untrained_scores_within


@app.cell
def _(
    actual_scores_across,
    actual_scores_within,
    untrained_scores_across,
    untrained_scores_within,
):
    _relative = True

    if _relative:
        scores_within = actual_scores_within - untrained_scores_within
        scores_across = actual_scores_across - untrained_scores_across
    else:
        scores_within = actual_scores_within
        scores_across = actual_scores_across
    return scores_across, scores_within


@app.cell
def _(false_discovery_control, np, scores_within, ttest_1samp):
    _test_result = ttest_1samp(scores_within, popmean=0, nan_policy='omit', axis=0, alternative='two-sided')
    # popmean from untrained model
    # test_result = ttest_1samp(scores_within, popmean=0.018, nan_policy="omit", axis=0, alternative="greater")
    _ps = _test_result.pvalue
    _ps = np.nan_to_num(_ps, copy=False)
    _ps_adjusted = false_discovery_control(_ps, method="by")
    _sigmask = _ps_adjusted < 0.001
    print(_sigmask.shape, _sigmask.mean())

    avg_scores_within = scores_within.mean(0)
    avg_scores_within[~_sigmask] = 0

    _scores_vmin = avg_scores_within[_sigmask].min()
    _scores_vmax = avg_scores_within[_sigmask].max()
    print(_scores_vmin, _scores_vmax)
    return (avg_scores_within,)


@app.cell
def _(false_discovery_control, np, scores_across, ttest_1samp):
    _test_result = ttest_1samp(scores_across, popmean=0, nan_policy='omit', axis=0, alternative='two-sided')
    # popmean from untrained model
    # test_result = ttest_1samp(scores_within, popmean=0.018, nan_policy="omit", axis=0, alternative="greater")
    _ps = _test_result.pvalue
    _ps = np.nan_to_num(_ps, copy=False)
    _ps_adjusted = false_discovery_control(_ps, method="by")
    _sigmask = _ps_adjusted < 0.001
    print(_sigmask.shape, _sigmask.mean())

    avg_scores_across = scores_across.mean(0)
    avg_scores_across[~_sigmask] = 0

    _scores_vmin = avg_scores_across[_sigmask].min()
    _scores_vmax = avg_scores_across[_sigmask].max()
    print(_scores_vmin, _scores_vmax)
    return (avg_scores_across,)


@app.cell
def _(avg_scores_across, avg_scores_within, plot_brain, plt):
    vmin, vmax = 0.05, 0.2

    fig, axes = plt.subplots(1, 2, figsize=(5, 2.75), dpi=200)

    ax = axes[0]
    plot_brain(avg_scores_within, fig, ax, vmin, vmax)
    ax.set_title("within language", fontsize=9)

    ax = axes[1]
    plot_brain(avg_scores_across, fig, ax, vmin, vmax)
    ax.set_title("across language", fontsize=9)

    fig.tight_layout()
    # fig.savefig('../figures/fig3/panel_b_within.svg')
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
