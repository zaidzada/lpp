import numpy as np
import pandas as pd
from util.constants import EN, FR


def get_transcript(lang: str, add_sentence_index: bool = False) -> pd.DataFrame:
    transcript_path = f"ds003643/annotation/{lang}/lpp{lang}_word_information.csv"
    parse_tree_path = f"ds003643/annotation/{lang}/lpp{lang}_tree.csv"

    if lang == "FR":
        parse_tree_path = parse_tree_path.replace(".csv", "_fixed.csv")

    cols = ["word", "lemma", "onset", "offset", "section"]
    df_transcript = pd.read_csv(transcript_path, usecols=cols)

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


def get_en_fr_transcripts():
    # align french and english transcripts
    dft_en = get_transcript(EN, add_sentence_index=True)
    dft_fr = get_transcript(FR, add_sentence_index=True)

    dft_en.drop(3919, inplace=True)  # sentence 318: "i" in english but not in french
    dft_en.loc[3919:, "sentence_index"] -= 1
    dft_en.loc[8523:, "sentence_index"] += 1  # break up sentence 806
    dft_en.drop(np.arange(10082, 10088), inplace=True)  # remove sentences 972-974
    dft_en.loc[10088:, "sentence_index"] -= 3
    dft_en.drop(np.arange(10114, 10123), inplace=True)  # remove sentences 976-978
    dft_en.loc[10123:, "sentence_index"] -= 3
    dft_en = dft_en.loc[:15231]

    dft_fr.iloc[6243:, -1] += 1  # sentence 523 combines two sentences in english
    dft_fr.iloc[6285:, -1] += 1  # break up sentence 528

    dft_en.reset_index(drop=True, inplace=True)
    dft_fr.reset_index(drop=True, inplace=True)

    return dft_en, dft_fr


def get_aligned_transcripts(from_lang: str, to_lang: str, copy: bool = True) -> tuple:

    if from_lang == to_lang:
        lang_df = get_transcript(from_lang, add_sentence_index=True)
        from_df = lang_df
        to_df = lang_df
    elif from_lang == EN and to_lang == FR:
        from_df, to_df = get_en_fr_transcripts()
    elif from_lang == FR and to_lang == EN:
        to_df, from_df = get_en_fr_transcripts()
    else:
        raise NotImplementedError()

    if copy:
        from_df = from_df.copy()
        to_df = to_df.copy()

    return from_df, to_df
