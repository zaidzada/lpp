import json
from collections import defaultdict

import numpy as np
import torch
from simalign import SentenceAligner
from tqdm import tqdm
from util.constants import LANGS
from util.transcript import get_en_fr_transcripts


def get_aligned_transcripts(from_lang: str, to_lang: str) -> tuple:
    if from_lang == "EN" and to_lang == "FR":
        from_df, to_df = get_en_fr_transcripts()
    elif from_lang == "FR" and to_lang == "EN":
        to_df, from_df = get_en_fr_transcripts()
    else:
        raise NotImplementedError()

    return from_df, to_df


def main(from_lang: str, to_lang: str, modelname: str, device: str, **kwargs):

    from_df, to_df = get_aligned_transcripts(from_lang, to_lang)
    n_sents = 1 + min(to_df.sentence_index.max(), from_df.sentence_index.max())

    aligner = SentenceAligner(
        model=modelname,
        token_type="bpe",
        matching_methods="m",
        device=device,
    )

    align_dict = defaultdict(list)
    for i in tqdm(np.arange(n_sents)):
        src_df = from_df[from_df["sentence_index"] == i]
        tgt_df = to_df[to_df["sentence_index"] == i]

        src_txt = src_df.word.astype(str).tolist()
        tgt_txt = tgt_df.word.astype(str).tolist()

        alignments = aligner.get_word_aligns(src_txt, tgt_txt)
        alignment1, alignment2 = zip(*alignments["mwmf"])

        for a1, a2 in zip(alignment1, alignment2):
            src_index = src_df.index[a1].item()
            tgt_index = tgt_df.index[a2].item()
            align_dict[src_index].append(tgt_index)

    with open(f"mats/align_{from_lang}_{to_lang}.json", "w") as fp:
        json.dump(align_dict, fp, indent=2)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-f", "--from_lang", choices=LANGS)
    parser.add_argument("-t", "--to_lang", choices=LANGS)
    parser.add_argument("-m", "--modelname", default="bert-base-multilingual-uncased")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
