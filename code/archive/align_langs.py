import json
from collections import defaultdict

import numpy as np
import torch
from simalign import SentenceAligner
from tqdm import tqdm
from util.constants import LANGS
from util.transcript import get_aligned_transcript


def align(from_lang: str, to_lang: str, aligner: SentenceAligner):
    from_df = get_aligned_transcript(from_lang)
    to_df = get_aligned_transcript(to_lang)
    n_sents = 1 + min(to_df.sentence_index.max(), from_df.sentence_index.max())

    align_dict = defaultdict(list)
    for i in tqdm(np.arange(n_sents), desc=f"{from_lang}→{to_lang}"):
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


def main(modelname: str, device: str, **kwargs):

    aligner = SentenceAligner(
        model=modelname,
        token_type="bpe",
        matching_methods="m",
        device=device,
    )

    for from_lang in LANGS:
        for to_lang in LANGS:
            if from_lang == to_lang:
                continue
            align(from_lang, to_lang, aligner)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-m", "--modelname", default="bert-base-multilingual-uncased")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
