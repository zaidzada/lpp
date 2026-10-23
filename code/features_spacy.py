import re
from typing import Optional

import numpy as np
import spacy
from sklearn.preprocessing import LabelBinarizer
from spacy.tokens import Doc
from tqdm import tqdm
from util.path import Path
from util.transcript import get_aligned_transcript


def main(
    language: str,
    modelname: str,
    model_alias: Optional[str] = None,
    **kwargs,
):

    if model_alias is None:
        model_alias = modelname.split("/")[-1]

    output_path = Path(root=f"mats/{model_alias}", task="lppXX", run="X", ext="npy")

    nlp = spacy.load(modelname)

    dependencySet = nlp.get_pipe("parser").labels  # ty:ignore[unresolved-attribute]
    dependencyEncoder = LabelBinarizer().fit(dependencySet)

    posSet = None
    if "tagger" in nlp.pipe_names:
        posSet = nlp.get_pipe("tagger").labels  # ty:ignore[unresolved-attribute]
    elif language.upper() == "FR":
        morphLabels = nlp.get_pipe("morphologizer").labels  # ty:ignore[unresolved-attribute]
        posSet = list(
            set([
                re.search(r"\bPOS=([^|]+)", a).group(1)  # ty:ignore[unresolved-attribute]
                for a in morphLabels
            ])
        )
    taggerEncoder = LabelBinarizer().fit(posSet)

    lang = language.upper()
    transcript_df = get_aligned_transcript(lang)
    transcript_df.insert(0, "word_idx", transcript_df.index.values)
    if lang != "CN":
        transcript_df["word_with_ws"] = transcript_df.word.astype(str) + " "
    else:
        transcript_df["word_with_ws"] = transcript_df.word.astype(str)
    transcript_df["hftoken"] = transcript_df.word_with_ws.apply(nlp.tokenizer)
    transcript_df = transcript_df.explode("hftoken", ignore_index=True)

    for run, section_df in tqdm(transcript_df.groupby("section"), ncols=80):
        for _, sentence in section_df.groupby("sentence_index"):
            words = [token.text for token in sentence.hftoken.tolist()]
            spaces = [token.whitespace_ == " " for token in sentence.hftoken.tolist()]
            doc = Doc(nlp.vocab, words=words, spaces=spaces)
            doc = nlp(doc)
            for tok_dx, token in zip(sentence.index, doc):
                section_df.at[tok_dx, "pos"] = token.tag_
                section_df.at[tok_dx, "dep"] = token.dep_
                transcript_df.at[tok_dx, "pos"] = token.tag_
                transcript_df.at[tok_dx, "dep"] = token.dep_

        a = taggerEncoder.transform(section_df.pos.tolist())
        b = dependencyEncoder.transform(section_df.dep.tolist())
        embeddings = np.hstack((a, b)).astype(np.float32)

        output_path.update(task=f"lpp{lang}", run=f"{run}")
        output_path.mkdirs()
        np.save(output_path, embeddings)

    transcript_path = output_path.copy().update(ext="csv")
    del transcript_path["run"]
    transcript_df.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "-l",
        "--language",
    )
    parser.add_argument("-m", "--modelname", default="en_core_web_lg")
    parser.add_argument("-a", "--model-alias", default="spacy-large")
    _args = parser.parse_args()

    main(**vars(_args))
