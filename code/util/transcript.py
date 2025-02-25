import numpy as np
import pandas as pd
from util.constants import EN, FR

DEFAULT_COLS = ["word", "lemma", "onset", "offset", "section"]


def get_transcript(lang: str, add_sentence_index: bool = False) -> pd.DataFrame:
    transcript_path = f"ds003643/annotation/{lang}/lpp{lang}_word_information.csv"
    parse_tree_path = f"ds003643/annotation/{lang}/lpp{lang}_tree.csv"

    if lang == "FR":
        parse_tree_path = parse_tree_path.replace(".csv", "_fixed.csv")

    df_transcript = pd.read_csv(transcript_path, usecols=DEFAULT_COLS)

    empty_mask = (
        (df_transcript.word == " ")
        | (df_transcript.word == "")
        | df_transcript.word.isna()
    )
    if empty_mask.any():
        # print(f"{lang} transcript has {empty_mask.sum()} empty word column values.")
        df_transcript.loc[empty_mask, "word"] = df_transcript.loc[empty_mask, "lemma"]

    if add_sentence_index:
        df_parse_tree = parse_trees_to_dataframe(parse_tree_path)
        df_transcript["sentence_index"] = df_parse_tree["sentence_index"]

    return df_transcript


def parse_trees_to_dataframe(file_path: str):
    import nltk

    data = []

    with open(file_path, "r") as fp:
        for sentence_index, line in enumerate(fp):
            tree_string = line.strip()
            try:
                tree = nltk.Tree.fromstring(tree_string)
                for word, pos in tree.pos():
                    data.append(
                        {"word": word, "pos": pos, "sentence_index": sentence_index}
                    )
            except ValueError:
                print(f"Failed to parse line {sentence_index + 1}")

    df = pd.DataFrame(data)
    return df


def get_aligned_transcript(lang: str, copy: bool = True) -> pd.DataFrame:

    transcript_path = f"mats/lpp{lang}_aligned_transcript.csv"
    transcript_df = pd.read_csv(
        transcript_path, usecols=DEFAULT_COLS + ["sentence_index"]
    )

    # transcript_path = f"mats/lpp{lang}_aligned_punctd_transcript.csv"
    # transcript_df = pd.read_csv(
    #     transcript_path, usecols=DEFAULT_COLS + ["word_punc", "sentence_index"]
    # )

    if copy:
        return transcript_df.copy()

    return transcript_df
