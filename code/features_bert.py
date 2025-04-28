import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer, set_seed
from util.constants import LANGS
from util.path import Path
from util.transcript import get_aligned_transcript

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

    output_path = Path(root=f"mats/{model_alias}", task="lppXX", run="X", ext="npy")

    tokenizer = AutoTokenizer.from_pretrained(modelname)

    if untrained:
        set_seed(42)
        config = AutoConfig.from_pretrained(modelname, output_hidden_states=True)
        model = AutoModel.from_config(config)
    else:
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

        transcript_df = get_aligned_transcript(lang)
        transcript_df.insert(0, "word_idx", transcript_df.index.values)
        transcript_df["hftoken"] = transcript_df.word.apply(
            lambda x: tokenizer.tokenize(str(x))
        )
        transcript_df = transcript_df.explode("hftoken", ignore_index=True)
        transcript_df["token_id"] = transcript_df.hftoken.apply(
            tokenizer.convert_tokens_to_ids
        )

        for run, section_df in tqdm(
            transcript_df.groupby("section"), desc="run ", leave=False, ncols=80
        ):
            states = []
            for _, sentence in section_df.groupby("sentence_index"):
                n_sentence_tokens = len(sentence)
                n_context_tokens = 509 - n_sentence_tokens  # 512 - 3 special tokens
                sentence_start_id = sentence.index[0].item()
                context_start_id = max(0, sentence_start_id - n_context_tokens)
                context = section_df.iloc[context_start_id:sentence_start_id]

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
                # breakpoint()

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
        transcript_df.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-m", "--modelname", required=True)
    parser.add_argument("-a", "--model-alias", required=True)
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--untrained", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
