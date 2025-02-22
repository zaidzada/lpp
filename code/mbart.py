import nltk
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from util.constants import LANGS, RUNS
from util.path import Path
from util.transcript import get_transcript

torch.set_grad_enabled(False)


def main(language: list[str], modelname: str, device: str, **kwargs):

    model_alias = modelname.split("/")[-1]  # TODO pass it in, do this if not.

    # lang_conv = dict(EN="en_XX", FR="fr_XX", CN="ch")
    output_path = Path(root=f"mats/{model_alias}", task="lppXX", run="X", ext="npy")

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

    for lang in tqdm(language, desc="lang"):
        # lang_token = tokenizer.convert_tokens_to_ids(lang_conv[lang])
        cls_token_id = tokenizer.cls_token_id
        sep_token_id = tokenizer.sep_token_id

        transcript = get_transcript(lang, add_sentence_index=True)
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
            states = []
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
                hidden_states = torch.vstack(outputs["hidden_states"])[:, 1:-1]
                states.append(hidden_states.numpy(force=True))

            embeddings = np.concatenate(states, axis=1)

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.save(output_path, embeddings)

        transcript_path = output_path.copy().update(ext="csv")
        del transcript_path["run"]
        transcript.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-m", "--modelname", default="bert-base-uncased")
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
