import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator, find_executable_batch_size
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
from util.constants import LANGS
from util.path import Path
from util.transcript import get_aligned_transcript

torch.set_grad_enabled(False)


def transform(
    df: pd.DataFrame, tokenizer, model, context_len: int = 499, device: str = "cpu"
) -> np.ndarray:

    fill_value = 0
    if tokenizer.pad_token_id is not None:
        fill_value = tokenizer.pad_token_id

    token_ids = df["token_id"].tolist()

    cls_id = tokenizer.cls_token_id  # Goldfish: [CLS], same as BOS
    data = torch.full((len(token_ids), context_len + 1), fill_value, dtype=torch.long)
    for i in range(len(token_ids)):
        example_tokens = [cls_id] + token_ids[max(0, i - context_len + 1) : i + 1]
        data[i, -len(example_tokens) :] = torch.tensor(example_tokens)

    accelerator = Accelerator()

    @find_executable_batch_size(starting_batch_size=32)
    def inference_loop(batch_size=32):
        nonlocal accelerator  # Ensure they can be used in our context
        accelerator.free_memory()  # Free all lingering references
        # accelerator.print(f"Trying batch size: {batch_size}")

        data_dl = torch.utils.data.DataLoader(
            data, batch_size=batch_size, shuffle=False
        )

        top_guesses = []
        ranks = []
        true_probs = []
        entropies = []
        embeddings = []

        for batch in data_dl:
            attention_mask = (batch != fill_value).long()
            position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

            output = model(
                batch.to(device),
                attention_mask=attention_mask.to(device),
                position_ids=position_ids.to(device),
                output_hidden_states=True,
            )

            states = output.hidden_states
            batch_embeddings = [state[:, -1, :].numpy(force=True) for state in states]
            embeddings.append(batch_embeddings)

            true_ids = batch[:, -1]
            brange = list(range(len(true_ids)))
            logits = output.logits
            logits_order = logits[:, -2, :].argsort(descending=True)
            batch_top_guesses = logits_order[:, 0]
            batch_ranks = torch.eq(
                logits_order, true_ids.reshape(-1, 1).to(device)
            ).nonzero()[:, 1]
            batch_probs = torch.softmax(logits[:, -2, :], dim=-1)
            batch_true_probs = batch_probs[brange, true_ids]
            batch_entropy = torch.distributions.Categorical(probs=batch_probs).entropy()
            top_guesses.append(batch_top_guesses.numpy(force=True))
            ranks.append(batch_ranks.numpy(force=True))
            true_probs.append(batch_true_probs.numpy(force=True))
            entropies.append(batch_entropy.numpy(force=True))

        return top_guesses, ranks, true_probs, entropies, embeddings

    top_guesses, ranks, true_probs, entropies, embeddings = inference_loop()

    df["rank"] = np.concatenate(ranks)
    df["true_prob"] = np.concatenate(true_probs)
    df["top_pred"] = np.concatenate(top_guesses)
    df["entropy"] = np.concatenate(entropies)

    n_layers = len(embeddings[0])
    all_layers = []
    for i in range(n_layers):
        layer_embeddings = np.vstack([e[i] for e in embeddings])
        all_layers.append(layer_embeddings)

    embeddings = np.stack(all_layers)  # shape: (n_layers, n_words, embedding_dim)

    return embeddings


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

    tokenizer = AutoTokenizer.from_pretrained(modelname, add_prefix_space=True)

    if untrained:
        set_seed(42)
        config = AutoConfig.from_pretrained(modelname, output_hidden_states=True)
        model = AutoModelForCausalLM.from_config(config)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            modelname, output_hidden_states=True
        )

    print(
        f"Model : {modelname}"
        f"Model class : {type(model)}"
        f"\nLayers: {model.config.num_hidden_layers}"
        f"\nEmbDim: {model.config.hidden_size}"
    )
    model = model.eval()
    model = model.to(device)

    for lang in tqdm(language, desc="lang", ncols=80):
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
            embeddings = transform(section_df, tokenizer, model, device=device)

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
