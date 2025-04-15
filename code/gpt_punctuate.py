""" """

import json
from os import environ

import pandas as pd
from openai import AzureOpenAI
from tqdm import tqdm
from util.constants import LANGS, RUNS
from util.path import Path

prompt = """\
You will be given a Chinese sentence or phrase from a children's book \
that is missing punctuation and capitalization. The sentence will formatted as a Python list \
where each item in the list corresponds to a word or sub-word token. \
Your task is to add the missing punctuation and capitalizations, while still preserving \
the list in the output. \

Follow the following rules when completing this task:
1. Always use single quotes for list items.
2. Properly escape inner quotes with a backslash.
3. Do not merge tokens.
4. Punctuation should only be added to existing words or tokens, and should not be added as a new list item.
5. Hyphenated words may remain as individual items. Do not merge them if they are already separate.
6. It's extremely important that the number of items in each list list does not change.
7. Output the sentence as JSON in the format: {"result": [<new list>]}.
"""


sandbox_endpoint = "https://api-ai-sandbox.princeton.edu/"
sandbox_api_version = "2024-02-01"
sandbox_api_key = environ["AI_SANDBOX_KEY"]


def punctuate_per_sentence_manual(
    model: str, sentences: list[str], metadata: dict
) -> list[str]:

    punctuated_sentences = []
    for sentence in tqdm(sentences, ncols=80):
        result = {"result": sentence}
        result["result"][-1] += "。"
        punctuated_sentences.append(result)

    return punctuated_sentences


def punctuate_per_sentence(
    model: str, sentences: list[str], metadata: dict
) -> list[str]:

    client = AzureOpenAI(
        api_key=sandbox_api_key,
        azure_endpoint=sandbox_endpoint,
        api_version=sandbox_api_version,
    )

    punctuated_sentences = []
    for sentence in tqdm(sentences, ncols=80):
        history = [
            {"role": "developer", "content": prompt},
            {"role": "user", "content": str(sentence)},
        ]

        result = None

        try:
            completion = client.chat.completions.create(
                model=model,
                messages=history,
                temperature=0.5,
                max_completion_tokens=None,
                response_format={"type": "json_object"},
            )
            response_text = completion.choices[0].message.content
            result = json.loads(response_text)

            if new_sentence := result.get("result"):
                if len(new_sentence) != len(sentence):
                    # result = None
                    result = {"result": sentence}
                    result["result"][-1] += "。"

        except Exception as e:
            print("ERROR", sentence)
            print(e)

            # manual fix
            result = {"result": sentence}
            result["result"][-1] += "。"

        if result is None:
            print("\nBreaking. Problem with sentence:")
            bad_result = json.loads(response_text)
            print(sentence)
            print(bad_result.get("result"))
            print(len(sentence), len(bad_result.get("result")))
            print("Fix it and set result = dict(result=[...]) and continue.")
            print("result = {'result':")
            # breakpoint()
            print(len(sentence), len(result["result"]))

        punctuated_sentences.append(result)

    return punctuated_sentences


def main(language: str, modelname: str, **kwargs):

    transcript_df = pd.read_csv(
        f"mats/transcripts/lpp{language}_aligned_transcript.csv", index_col=0
    )

    output_path = Path(
        root=f"mats/gpt-punctuations", task=f"lpp{language}", run="", ext="csv"
    )
    output_path.mkdirs()

    for run in tqdm(RUNS[7:], ncols=80):  # NOTE 7

        run_df = transcript_df[transcript_df["section"] == run]
        sentences = run_df.groupby("sentence_index")["word"].apply(list).to_list()

        new_sentences = punctuate_per_sentence(
            modelname,
            sentences,
            metadata=dict(task="punctuate", lang=language, section=str(run)),
        )

        new_sentence_df = pd.DataFrame(new_sentences)
        new_sentence_df.rename({"result": "sentence"}, axis=1, inplace=True)
        new_sentence_df.insert(0, "sentence_index", new_sentence_df.index.to_numpy())

        new_word_df = new_sentence_df.explode("sentence")
        new_word_df.reset_index(drop=True, inplace=True)
        old_df = run_df.copy()
        # breakpoint()
        old_df["word"] = new_word_df["sentence"].to_list()
        old_df.drop(["lemma"], axis=1, inplace=True)
        output_path.update(run=run, suffix="word", ext="csv")
        old_df.to_csv(output_path, index=False)


# result = {'result': sentence}; result['result'][-1] += '。'

if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-l", "--language", required=True, choices=LANGS)
    parser.add_argument("-m", "--modelname", default="gpt-4o")
    _args = parser.parse_args()

    main(**vars(_args))
