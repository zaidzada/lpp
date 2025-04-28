import json

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from util.constants import CN, EN, FR, LANGS, RUNS
from util.path import Path
from util.transcript import get_aligned_transcript

torch.set_grad_enabled(False)

LANG2MODEL = {
    EN: "google-bert/bert-base-uncased",
    CN: "google-bert/bert-base-chinese",
    FR: "dbmdz/bert-base-french-europeana-cased",
}

LANG2ALIAS = {EN: "bert-english", CN: "bert-chinese", FR: "bert-french"}


def get_input_embeds(language: str, transcript: pd.DataFrame):

    modelname = LANG2MODEL[language]

    tokenizer = AutoTokenizer.from_pretrained(modelname)
    model = AutoModel.from_pretrained(modelname)

    transcript.insert(0, "word_idx", transcript.index.values)
    transcript["hftoken"] = transcript.word.apply(
        lambda x: tokenizer.tokenize(" " + str(x))
    )
    token_transcript = transcript.explode("hftoken", ignore_index=True)
    tokens = token_transcript.hftoken.apply(tokenizer.convert_tokens_to_ids)
    token_ids = torch.tensor(tokens.tolist())

    token_embeddings = model.embeddings.word_embeddings.weight[token_ids]

    word_embeddings = []
    for _, group in token_transcript.groupby("word_idx"):
        word_embeddings.append(token_embeddings[group.index].mean(0))
    word_embeddings = np.stack(word_embeddings)

    return word_embeddings


def align_features(transcript, language: str, reference: str, reference_features):

    with open(f"mats/align_{language}_{reference}.json", "r") as fp:
        align_dict = json.load(fp)

    t1i = np.array(list(map(int, align_dict.keys())))
    aligned_transcript = transcript.loc[t1i]
    aligned_transcript.reset_index(drop=True, inplace=True)

    aligned_features = []
    for value in align_dict.values():
        aligned_features.append(reference_features[value].mean(0))
    aligned_features = np.stack(aligned_features)

    return aligned_transcript, aligned_features


def main(model_language: str, input_language: str, device: str, **kwargs):

    model_df = get_aligned_transcript(model_language)
    input_df = get_aligned_transcript(input_language)
    input_embeds = get_input_embeds(input_language, input_df)

    model_aligned_df, aligned_embeds = align_features(
        model_df, model_language, input_language, input_embeds
    )

    modelname = LANG2MODEL[model_language]
    model_alias = LANG2ALIAS[model_language]

    output_path = Path(
        root=f"mats/{model_alias}_input-{input_language}",
        task="lppXX",
        run="X",
        ext="npy",
    )

    model = AutoModel.from_pretrained(modelname, output_hidden_states=True)
    print(
        f"Model : {modelname}"
        f"Model class : {type(model)}"
        f"\nLayers: {model.config.num_hidden_layers}"
        f"\nEmbDim: {model.config.hidden_size}"
    )
    model = model.eval()

    tokenizer = AutoTokenizer.from_pretrained(modelname)
    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id
    cls_embed = model.embeddings.word_embeddings.weight[cls_token_id]
    sep_embed = model.embeddings.word_embeddings.weight[sep_token_id]

    model = model.to(device)

    for run, section in tqdm(
        model_aligned_df.groupby("section"), desc="run ", leave=False
    ):
        states = []
        for _, sentence in section.groupby("sentence_index"):
            sentence_embeds = torch.tensor(aligned_embeds[sentence.index])
            example = torch.cat([cls_embed[None], sentence_embeds, sep_embed[None]])
            outputs = model(inputs_embeds=example[None].to(device))
            hidden_states = torch.vstack(outputs["hidden_states"])[:, 1:-1]
            states.append(hidden_states.numpy(force=True))

        embeddings = np.concatenate(states, axis=1)
        output_path.update(task=f"lpp{input_language}", run=f"{run}")
        output_path.mkdirs()
        np.save(output_path, embeddings)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--model-language", choices=LANGS)
    parser.add_argument("--input-language", choices=LANGS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
