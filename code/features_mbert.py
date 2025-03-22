import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from util.constants import RUNS, SEAMLESS_BERT_INTERSECTION, SEAMLESS_LANG_CODES
from util.path import Path

torch.set_grad_enabled(False)

# Failed:

# HYE 4
# KAT 4
# KHK 6
# MYA 5
# PAN 7


def main(language: list[str], modelname: str, model_alias: str, device: str, **kwargs):

    if model_alias is None:
        model_alias = modelname.split("/")[-1]

    tokenizer = AutoTokenizer.from_pretrained(modelname)
    model = AutoModel.from_pretrained(modelname, output_hidden_states=True)
    print(
        f"Model : {modelname}"
        f"Model class : {type(model)}"
        f"\nLayers: {model.config.num_hidden_layers}"
        f"\nEmbDim: {model.config.hidden_size}"
    )
    model = model.eval()
    model = model.to(device)

    for lang in tqdm(language, desc="lang", ncols=80):
        cls_token_id = tokenizer.cls_token_id
        sep_token_id = tokenizer.sep_token_id

        lang = lang.upper()
        output_path = Path(
            root=f"mats/{model_alias}/{lang}", task="lppXX", run="X", ext="npy"
        )

        transcripts = []
        for run in tqdm(RUNS, desc="run ", leave=False, ncols=80):

            transcript_path = f"mats/translations/task-lpp{lang.upper()}_run-{run}.csv"
            transcript_df = pd.read_csv(transcript_path, index_col=0, header=None)
            transcript = transcript_df[1].apply(lambda x: tokenizer.encode(x)[1:-1])
            transcript = transcript.to_frame("token_id")
            transcript.reset_index(names="sentence_index", inplace=True)
            transcript = transcript.explode("token_id", ignore_index=True)
            transcript["hftoken"] = transcript["token_id"].apply(
                tokenizer.convert_ids_to_tokens
            )
            transcript.insert(0, "section", run)
            transcript.insert(0, "word_idx", transcript.index.values)
            transcripts.append(transcript)

            states = []
            for _, sentence in transcript.groupby("sentence_index"):
                n_sentence_tokens = len(sentence)
                n_context_tokens = 509 - n_sentence_tokens  # 512 - 3 special tokens
                sentence_start_id = sentence.index[0].item()
                context_start_id = max(0, sentence_start_id - n_context_tokens)
                context = transcript.iloc[context_start_id:sentence_start_id]

                example = torch.tensor(
                    [
                        [cls_token_id]
                        + context["token_id"].to_list()
                        + [sep_token_id]
                        + sentence["token_id"].to_list()
                        + [sep_token_id]
                    ]
                )
                # position_ids = model.embeddings.position_ids[:, : example.shape[1]]
                # position_embs = model.embeddings.position_embeddings(position_ids)
                # position_states = position_embs[:, -len(sentence) - 1 : -1, :]

                if example.shape[-1] > 512:
                    print(lang, run)
                    exit(1)

                outputs = model(input_ids=example.to(device))
                sentence_states = [
                    state[:, -len(sentence) - 1 : -1, :]
                    for state in outputs["hidden_states"]
                ]
                hidden_states = torch.vstack(sentence_states)
                states.append(hidden_states.numpy(force=True))

            embeddings = np.concatenate(states, axis=1)

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.save(output_path, embeddings)

        transcript_path = output_path.copy().update(ext="csv")
        del transcript_path["run"]
        full_transcipt = pd.concat(transcripts, axis=0)
        full_transcipt.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "-l",
        "--language",
        nargs="+",
        choices=SEAMLESS_LANG_CODES,
        default=SEAMLESS_BERT_INTERSECTION,
    )
    parser.add_argument("-m", "--modelname", default="bert-base-multilingual-cased")
    parser.add_argument("-a", "--model-alias", default="bert-multi")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
