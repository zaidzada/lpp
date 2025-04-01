"""

https://en.wikipedia.org/wiki/List_of_ISO_639-2_codes
https://help.openai.com/en/articles/8357869-how-to-change-your-language-setting-in-chatgpt
"""

import pandas as pd
import tiktoken
from openai import OpenAI
from tqdm import tqdm
from util.constants import RUNS
from util.path import Path

# AMH and SOM not in BERT
GPT_LANGS = {
    "ALB": "Albanian",
    "AMH": "Amharic",
    "ARA": "Arabic",
    "ARM": "Armenian",
    "BEN": "Bengali",
    "BOS": "Bosnian",
    "BUL": "Bulgarian",
    "BUR": "Burmese",
    "CAT": "Catalan",
    "CHI": "Chinese",
    "HRV": "Croatian",
    "CZE": "Czech",
    "DAN": "Danish",
    "DUT": "Dutch",
    "EST": "Estonian",
    "FIN": "Finnish",
    "FRA": "French",
    "GEO": "Georgian",
    "GER": "German",
    "GRE": "Greek",
    "GUJ": "Gujarati",
    "HIN": "Hindi",
    "HUN": "Hungarian",
    "ISL": "Icelandic",
    "IND": "Indonesian",
    "ITA": "Italian",
    "JPN": "Japanese",
    "KAN": "Kannada",
    "KAZ": "Kazakh",
    "KOR": "Korean",
    "LAV": "Latvian",
    "LIT": "Lithuanian",
    "MAC": "Macedonian",
    "MAY": "Malay",
    "MAL": "Malayalam",
    "MAR": "Marathi",
    "MON": "Mongolian",
    "NOR": "Norwegian",
    "PER": "Persian",
    "POL": "Polish",
    "POR": "Portuguese",
    "PAN": "Punjabi",
    "RUM": "Romanian",
    "RUS": "Russian",
    "SRP": "Serbian",
    "SLO": "Slovak",
    "SLV": "Slovenian",
    "SOM": "Somali",
    "SPA": "Spanish",
    "SWA": "Swahili",
    "SWE": "Swedish",
    "TGL": "Tagalog",
    "TAM": "Tamil",
    "TEL": "Telugu",
    "THA": "Thai",
    "TUR": "Turkish",
    "UKR": "Ukrainian",
    "URD": "Urdu",
    "VIE": "Vietnamese",
}

prompt = (
    "You are an expert translator. "
    "The user will supply you with English sentences, one per line. "
    "You will translate each sentence into %s, also one per line. "
    "You must only respond with the translated %s sentences and nothing else."
)


def translate_oneshot(
    lang_code: str, model, sentences: list[str], metadata: dict
) -> list[str]:

    language = GPT_LANGS[lang_code]

    history = [{"role": "developer", "content": prompt % (language, language)}]

    content = "\n".join(sentences)
    history.append({"role": "user", "content": content})

    client = OpenAI()
    response = client.responses.create(
        model=model, input=history, temperature=0.5, metadata=metadata
    )
    translation = response.output_text

    return translation


def translate_chat_manual_state(
    lang_code: str,
    model,
    sentences: list[str],
) -> list[str]:

    client = OpenAI()
    language = GPT_LANGS[lang_code]

    prompt = f"You are an expert translator. Translate the following English sentences into {language}. Only respond with the translated sentence and nothing else."
    history = [{"role": "developer", "content": prompt}]

    responses = []
    translated_sentences = []
    for sentence in tqdm(
        sentences,
        ncols=80,
        desc=lang_code,
    ):
        history.append({"role": "user", "content": sentence})

        # max_output_tokens
        response = client.responses.create(model=model, input=history, temperature=0.5)

        translation = response.output_text
        history.append({"role": "assistant", "content": translation})

        translated_sentences.append(translation)
        responses.append(response)

    return translated_sentences, responses


def translate_chat_auto_state(
    lang_code: str,
    model,
    sentences: list[str],
) -> list[str]:

    client = OpenAI()
    language = GPT_LANGS[lang_code]

    prompt = f"You are an expert translator. Translate the following English sentences into {language}. Only respond with the translated sentence and nothing else."
    prompt_input = [{"role": "developer", "content": prompt}]

    responses = []
    translated_sentences = []
    previous_response_id = None
    for sent_id, sentence in tqdm(
        enumerate(sentences), ncols=80, desc=lang_code, total=len(sentences)
    ):
        model_input = [{"role": "user", "content": sentence}]
        if sent_id == 0:
            model_input = prompt_input + model_input

        # max_output_tokens?
        try:
            response = client.responses.create(
                model=model,
                input=model_input,
                previous_response_id=previous_response_id,
                temperature=0.5,
            )
            previous_response_id = response.id
        except Exception as e:
            print("Error!")
            print(e)
            breakpoint()

        translation = response.output_text
        translated_sentences.append(translation)
        responses.append(response)

    return translated_sentences, responses


def estimate_tokens(sentences: list[str], modelname: str):
    enc = tiktoken.encoding_for_model(modelname)

    prompt = "You are an expert translator. Translate the following English sentences into LANGUAGE. Only respond with the translated sentence and nothing else."
    history = [{"role": "developer", "content": prompt}]

    estimated_input_tokens = 0
    estimated_output_tokens = 0

    for sentence in tqdm(sentences, ncols=80):
        history.append({"role": "user", "content": sentence})

        model_input = " ".join([a["content"] for a in history])
        estimated_input_tokens += len(enc.encode(model_input))

        history.append({"role": "assistant", "content": sentence})
        estimated_output_tokens += len(enc.encode(sentence))

    print_estimated_price(estimated_input_tokens, estimated_output_tokens)


def print_estimated_price(estimated_input_tokens: int, estimated_output_tokens: int):
    input_tokens_per_mil = estimated_input_tokens / 1_000_000
    output_tokens_per_mil = estimated_output_tokens / 1_000_000

    # https://openai.com/api/pricing/ as of 2024-04-01
    gpt_4o_mini_input_price = 0.150
    gpt_4o_mini_output_price = 0.600
    gpt_4o_input_price = 2.50
    gpt_4o_output_price = 10.0

    price_mini = (
        input_tokens_per_mil * gpt_4o_mini_input_price
        + output_tokens_per_mil * gpt_4o_mini_output_price
    )
    price_full = (
        input_tokens_per_mil * gpt_4o_input_price
        + output_tokens_per_mil * gpt_4o_output_price
    )

    print("Estimated input tokens:", estimated_input_tokens)
    print("Estimated output tokens:", estimated_output_tokens)
    print(f"gpt4o-mini price: ${price_mini:0.2f}")
    print(f"gpt4o      price: ${price_full:0.2f}")


def main(languages: list[str], modelname: str, **kwargs):

    transcript_df = pd.read_csv("mats/lppEN_aligned_punctuated_sentences.csv")

    output_path = Path(root=f"mats/gpt-translations", task="lppXXX", run="", ext="csv")

    # tokenizer = tiktoken.encoding_for_model(modelname)

    for language in tqdm(languages, ncols=80, disable=len(languages) == 1):
        if language not in GPT_LANGS:
            print("Unknown language code:", language)
            continue

        for run in tqdm(RUNS, ncols=80, leave=False):

            run_df = transcript_df[transcript_df["section"] == run]
            sentences = run_df["sentence"].to_list()
            # n_tokens = len(tokenizer.encode(" ".join(sentences)))
            # print_estimated_price(n_tokens, n_tokens)

            translation = translate_oneshot(
                language,
                modelname,
                sentences,
                metadata=dict(lang=language, section=str(run)),
            )
            translation = translation.split("\n")

            old_df = run_df.copy()
            old_df.drop("sentence", axis=1, inplace=True)
            old_df.reset_index(drop=True, inplace=True)
            new_df = pd.DataFrame(translation, columns=["sentence"])
            translation_df = pd.concat((old_df, new_df), axis=1)

            output_path.update(task=f"lpp{language.upper()}", run=run)
            output_path.mkdirs()
            translation_df.to_csv(output_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "-l", "--languages", nargs="+", required=True, choices=GPT_LANGS
    )
    parser.add_argument("-m", "--modelname", default="gpt-4o-mini")
    _args = parser.parse_args()

    main(**vars(_args))
