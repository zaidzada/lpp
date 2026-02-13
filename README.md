# Brains and language model converge on a shared conceptual space

Source code for the paper "Brains and language models converge on a shared conceptual space across different languages".

## System requirements

### OS requirements

This software is support for *Linux* and has been tested on Fedora 9.6.

### Python dependencies

All depenencies and version numbers are listed in the `requirements.txt` file in this repository. The main dependencies are:

```
torch torchaudio nilearn ipykernel matplotlib seaborn himalaya natsort surfplot transformers ipywidgets ipympl tiktoken protobuf sentencepiece nltk voxelwise_tutorials accelerate simalign neuromaps librosa pyphen plotly umap-learn openai spacy anytree
```

### Hardware requirements

The use of GPUs is optional but speeds up the encoding analyses and extracting embeddings.

## Installation guide

The following installation should take less than 5 minutes.

```bash
git clone  git@github.com:zaidzada/lpp.git
cd lpp
uv venv --python 33.13
uv pip install -f requirements.txt
```

Then download the open dataset using the following (up to 30 minutes):

```bash
datalad install https://github.com/OpenNeuroDatasets/ds003643.git
datalad get -d ds003643 ds003643/stimuli
datalad get -d ds003643 ds003643/annotation
datalad get -d ds003643 ds003643/derivatives
```

## Instructions for use

After downloading, follow the targets in the `Makefile` to reproduce particular analyses. For example, `make group_afni` to generate group average time series. The main targets are:

- `transcribe` transcribes audio using WhisperX
- `align` aligns sentences across languages
- `bert_embs` generates BERT embeddings for each language
- `bert_embs_untrained` generate untrained BERT embeddings
- `whisper_embs` generate all whisper embeddings
- `encode_bert*` runs encoding analyses (~60 min)
- `encode_sents` performs cross-lingual encoding tests (~15 min)
- `encode_whisper_afni` runs encoding analyses for Whisper embeddings

### Demo

The following Jupyter notebooks serve as a demo to generate the figures in the paper:

- `code/figure1.ipynb`
- `code/figure2.ipynb`
- `code/figure3.ipynb`
- `code/figure4.ipynb`
- `code/figure5.ipynb`

Going through them will generate all temporary data and figures.

## Cite

Zada, Z., Nastase, S. A., Li, J., & Hasson, U. (2025). Brains and language models converge on a shared conceptual space across different languages (Version 1). arXiv. https://doi.org/10.48550/ARXIV.2506.20489

```
@misc{zada2025brains,
      title={Brains and language models converge on a shared conceptual space across different languages}, 
      author={Zaid Zada and Samuel A Nastase and Jixing Li and Uri Hasson},
      year={2025},
      eprint={2506.20489},
      archivePrefix={arXiv},
      primaryClass={q-bio.NC},
      url={https://arxiv.org/abs/2506.20489}, 
}
```

## License

This software is covered uner the `CC BY-SA 4.0` license.
