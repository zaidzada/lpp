"""
https://en.wikipedia.org/wiki/List_of_ISO_639-2_codes
https://help.openai.com/en/articles/8357869-how-to-change-your-language-setting-in-chatgpt
"""

from os import environ

import pandas as pd
from openai import AzureOpenAI
from tqdm import tqdm
from util.constants import RUNS
from util.path import Path
from util.transcript import get_aligned_transcript

sandbox_endpoint = "https://api-ai-sandbox.princeton.edu/"
sandbox_api_version = "2024-02-01"
sandbox_api_key = environ["AI_SANDBOX_KEY"]

client = AzureOpenAI(
    api_key=sandbox_api_key,
    azure_endpoint=sandbox_endpoint,
    api_version=sandbox_api_version,
)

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


def translate_per_sentence(
    lang_code: str, model: str, sentences: list[str]
) -> list[str]:
    language = GPT_LANGS[lang_code]

    history = [
        {
            "role": "developer",
            "content": f"Translate the English sentences into {language}.",
        }
    ]

    punctuated_sentences = []
    for sentence in tqdm(sentences, ncols=80, leave=False):

        history.append({"role": "user", "content": str(sentence)})

        try:
            completion = client.chat.completions.create(
                model=model,
                messages=history,
                temperature=0.5,
                max_completion_tokens=None,
            )
            response_text = completion.choices[0].message.content

            if response_text is None:
                response_text = "<censored>"

            if len(history) > 7:  # 1 prompt + 3 completions * 2 user and assistant
                history.pop(1)
                history.pop(1)

        except Exception as e:
            # print("ERROR", lang_code, sentence)
            response_text = "<censored>"
            # for i, part in enumerate(history): print(i, part)

        history.append({"role": "assistant", "content": response_text})
        punctuated_sentences.append(response_text)

    return punctuated_sentences


def main(languages: list[str], modelname: str, runs: list[int], **kwargs):

    transcript_df = get_aligned_transcript(lang="EN")

    output_path = Path(root=f"mats/gpt-translations", task="lpp", run="", ext="csv")

    dfs = []
    for language in tqdm(languages, ncols=80, disable=len(languages) == 1):

        for run in tqdm(runs, ncols=80, leave=False, disable=len(runs) == 1):
            run_df = transcript_df[transcript_df["section"] == run]
            sentences = (
                run_df.groupby("sentence_index")["word"]
                .apply(lambda x: " ".join(x))
                .to_list()
            )

            translation = translate_per_sentence(
                language,
                modelname,
                sentences,
            )

            output_path.update(datatype=language, task=f"lpp{language}", run=run)
            output_path.mkdirs()
            translation_df = pd.DataFrame(translation, columns=["sentence"])
            translation_df.to_csv(output_path)
            dfs.append(translation_df)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "-l", "--languages", nargs="+", required=True, choices=GPT_LANGS
    )
    parser.add_argument("-r", "--runs", nargs="+", type=int, default=RUNS, choices=RUNS)
    parser.add_argument("-m", "--modelname", default="gpt-4o")
    _args = parser.parse_args()

    main(**vars(_args))
