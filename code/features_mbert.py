import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer, set_seed
from util.constants import RUNS
from util.path import Path

torch.set_grad_enabled(False)


def main(
    language: list[str],
    modelname: str,
    model_alias: str,
    untrained: bool,
    device: str,
    **kwargs,
):

    if model_alias is None:
        model_alias = modelname.split("/")[-1]

    tokenizer = AutoTokenizer.from_pretrained(modelname)
    model = AutoModel.from_pretrained(modelname, output_hidden_states=True)

    if untrained:
        set_seed(42)
        config = AutoConfig.from_pretrained(modelname, output_hidden_states=True)
        model = AutoModel.from_config(config)

    print(
        f"Model : {modelname}"
        f"\nModel class : {type(model)}"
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
            root=f"mats/{model_alias}/{lang}",
            task=f"lpp{lang}",
            # root=f"mats/{model_alias}/ZZ1", task="lppZZ1",
            run="",
            ext="npy",
        )

        transcripts = []
        for run in RUNS:

            transcript_path = f"mats/gpt-translations/{lang}/task-lpp{lang}_run-{run}_desc-uncensored_sentences.csv"
            transcript_df = pd.read_csv(transcript_path, index_col=0)

            # # testing one of our original transcripts in this format of tokenizing and extracting embeddings
            # transcript_path = f"mats/gpt-punctuations/task-lppEN_run-{run}_word.csv"
            # transcript_df = pd.read_csv(transcript_path)
            # transcript_df = transcript_df.groupby("sentence_index")["word"].apply(
            #     lambda x: " ".join(x)
            # )
            # transcript_df = transcript_df.to_frame("sentence")
            # transcript_df.reset_index(drop=True, inplace=True)

            transcript_df.insert(0, "section", run)
            transcripts.append(transcript_df)

        transcript_df = pd.concat(transcripts)
        transcript_df.reset_index(drop=True, inplace=True)
        transcript_df.reset_index(names="sentence_index", inplace=True)

        transcript_df["sentence"] = transcript_df["sentence"].apply(
            lambda x: tokenizer.encode(x)[1:-1]
        )
        transcript_df = transcript_df.explode("sentence", ignore_index=True)
        transcript_df.rename(dict(sentence="token_id"), axis=1, inplace=True)
        transcript_df["hftoken"] = transcript_df["token_id"].apply(
            tokenizer.convert_ids_to_tokens
        )
        transcript_df.insert(0, "word_idx", transcript_df.index.values)

        transcripts = []
        for run in tqdm(RUNS, desc="run ", leave=False, ncols=80):

            # controls:
            # transcript["token_id"] = np.roll(
            #     transcript["token_id"].to_numpy(), len(transcript) // 2
            # )
            # transcript["token_id"] = (
            #     transcript["token_id"].to_numpy().astype(int)
            #     + tokenizer.vocab_size // 2
            # ) % tokenizer.vocab_size

            run_df = transcript_df[transcript_df["section"] == run]

            states = []
            for _, sentence in run_df.groupby("sentence_index"):
                n_sentence_tokens = len(sentence)
                n_context_tokens = 509 - n_sentence_tokens  # 512 - 3 special tokens
                sentence_start_id = sentence.index[0].item()
                context_start_id = max(0, sentence_start_id - n_context_tokens)
                context = run_df.iloc[context_start_id:sentence_start_id]

                example = torch.tensor(
                    [
                        [cls_token_id]
                        + context["token_id"].to_list()
                        + [sep_token_id]
                        + sentence["token_id"].to_list()
                        + [sep_token_id]
                    ]
                )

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

            output_path.update(run=f"{run}")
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
        nargs="+",
    )
    parser.add_argument("-m", "--modelname", default="bert-base-multilingual-cased")
    parser.add_argument("-a", "--model-alias", default="bert-multi")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--untrained", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
