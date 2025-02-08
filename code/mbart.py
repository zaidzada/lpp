import nltk
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from util.constants import LANGS, RUNS
from util.path import Path

torch.set_grad_enabled(False)


def parse_trees_to_dataframe(file_path):
    data = []

    with open(file_path, "r") as file:
        for sentence_index, line in enumerate(file):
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


def get_transcript(lang: str) -> pd.DataFrame:
    transcript_path = f"ds003643/annotation/{lang}/lpp{lang}_word_information.csv"
    parse_tree_path = f"ds003643/annotation/{lang}/lpp{lang}_tree.csv"

    if lang == "FR":
        parse_tree_path = parse_tree_path.replace(".csv", "_fixed.csv")

    df_transcript = pd.read_csv(transcript_path, index_col=0)
    df_parse_tree = parse_trees_to_dataframe(parse_tree_path)
    df_transcript["sentence_index"] = df_parse_tree["sentence_index"]

    empty_mask = (
        (df_transcript.word == " ")
        | (df_transcript.word == "")
        | df_transcript.word.isna()
    )
    if empty_mask.any():
        print(f"{lang} transcript has {empty_mask.sum()} empty word column values.")
        df_transcript.loc[empty_mask, "word"] = df_transcript.loc[empty_mask, "lemma"]

    return df_transcript


def main(language: list[str], modelname: str, device: str, **kwargs):

    model_alias = modelname.split("/")[-1]
    # lang_conv = dict(EN="en_XX", FR="fr_XX", CN="ch")
    output_path = Path(root=f"mats/{model_alias}", task="lppXX", run="X", ext="npy")

    tokenizer = AutoTokenizer.from_pretrained(modelname)
    model = AutoModel.from_pretrained(modelname)
    print(
        f"Model : {modelname}"
        f"Model class : {type(model)}"
        f"\nLayers: {model.config.num_hidden_layers}"
        f"\nEmbDim: {model.config.hidden_size}"
    )
    model = model.eval()
    model = model.to(device)

    for lang in tqdm(language, desc="lang"):
        # lang_token = tokenizer.convert_tokens_to_ids(lang_conv[lang])
        cls_token_id = tokenizer.cls_token_id
        sep_token_id = tokenizer.sep_token_id

        transcript = get_transcript(lang)
        transcript.insert(0, "word_idx", transcript.index.values)
        transcript["hftoken"] = transcript.word.apply(
            lambda x: tokenizer.tokenize(" " + str(x))
        )
        transcript = transcript.explode("hftoken", ignore_index=True)
        transcript["token_id"] = transcript.hftoken.apply(
            tokenizer.convert_tokens_to_ids
        )

        for run, section in tqdm(
            transcript.groupby("section"), desc="run ", leave=False
        ):
            examples = []
            for _, sentence in section.groupby("sentence_index"):
                # # for mBART
                # example = torch.tensor([[lang_token] + sentence.token_id.tolist()])
                # outputs = model.encoder(input_ids=example.to(device))
                # examples.append(outputs.last_hidden_state[0, 1:].numpy(force=True))

                # for BERT
                example = torch.tensor(
                    [[cls_token_id] + sentence.token_id.tolist() + [sep_token_id]]
                )
                outputs = model(input_ids=example.to(device))
                examples.append(outputs.last_hidden_state[0, 1:-1].numpy(force=True))

            embeddings = np.vstack(examples)

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.save(output_path, embeddings)

        transcript_path = output_path.copy().update(ext="csv")
        del transcript_path["run"]
        transcript.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "-m", "--modelname", default="facebook/mbart-large-50-many-to-many-mmt"
    )
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
