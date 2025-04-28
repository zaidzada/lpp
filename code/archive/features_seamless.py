"""Extract speech embeddings from Whisper's encoder."""

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, SeamlessM4Tv2ForSpeechToText
from util.audio import load_audio
from util.constants import CN, EN, FR, LANGS, RUNS
from util.path import Path
from util.transcript import get_aligned_transcript

torch.set_grad_enabled(False)

LANGUAGE2CODE = dict(EN="eng", CN="cmn", FR="fra")


def seamless(
    model,
    tokenizer,
    processor,
    audio_path: str | Path,
    transcript_df: pd.DataFrame,
    device: str,
    sr: int = 16000,
):

    waveform = load_audio(audio_path)

    encoder_states = []
    decoder_states = []
    for _, sentence_df in tqdm(transcript_df.groupby("sentence_index"), leave=False):
        onset_sec = sentence_df["onset"].iloc[0]
        offset_sec = sentence_df["offset"].iloc[-1]
        context_onset = max(0, offset_sec - 30)
        sentence_waveform = waveform[int(context_onset * sr) : int(offset_sec * sr)]

        encoder_inputs = processor(
            sentence_waveform, return_tensors="pt", sampling_rate=sr
        )
        input_features = encoder_inputs["input_features"].to(device)

        context_df = transcript_df[
            (transcript_df["onset"] >= context_onset)
            & (transcript_df["offset"] < onset_sec)
        ]
        prefix_ids = tokenizer.prefix_tokens
        context_input_ids = context_df["token_id"].tolist()
        sentence_input_ids = sentence_df["token_id"].tolist()
        input_ids = torch.tensor(
            [prefix_ids + context_input_ids + sentence_input_ids], device=device
        )

        outputs = model(input_features=input_features, decoder_input_ids=input_ids)

        # # last_hidden_state != hidden_states[-1] b/c of adapter.
        # last_enc_state = outputs.encoder_last_hidden_state
        # features_len = last_enc_state.shape[1]
        # sentence_secs = sentence_waveform.size / sr
        # rate = features_len / sentence_secs

        # we want to skip context audio states and trim padding
        last_enc_state = outputs["encoder_hidden_states"][-1]
        onset_df = (sentence_df[["onset", "offset"]] - context_onset) * 50
        slices = [
            slice(int(np.floor(row.onset)), int(np.ceil(row.offset)))
            for _, row in onset_df.iterrows()
        ]
        audio_states = torch.vstack([last_enc_state[:, slc].mean(1) for slc in slices])
        if torch.isnan(audio_states).any():
            breakpoint()
        encoder_states.append(audio_states.numpy(force=True))

        # get decoder states
        sentence_states = [
            state[:, -len(sentence_input_ids) :, :]
            for state in outputs["decoder_hidden_states"]
        ]
        decoder_states.append(torch.vstack(sentence_states).numpy(force=True))

    encoder_embeddings = np.vstack(encoder_states)
    decoder_embeddings = np.concatenate(decoder_states, axis=1)

    return dict(
        encoder_embeddings=encoder_embeddings, decoder_embeddings=decoder_embeddings
    )


def main(language: list[str], modelname: str, model_alias: str, device: str, **kwargs):

    if model_alias is None:
        model_alias = modelname.split("/")[-1]

    # Load model
    print("Loading model...")
    processor = AutoProcessor.from_pretrained(modelname)
    tokenizer = AutoTokenizer.from_pretrained(modelname)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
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

    audio_path = Path(root="ds003643/stimuli", task="lppXX", section="X", ext="wav")
    output_path = Path(root=f"mats/{model_alias}", task="lppXX", run="X", ext="npz")

    for lang in tqdm(language, desc="lang"):
        tokenizer.src_lang = LANGUAGE2CODE[lang]
        tokenizer.add_prefix_space = False if lang == CN else True  # NOTE right?

        transcript_df = get_aligned_transcript(lang)
        transcript_df.insert(0, "word_idx", transcript_df.index.values)
        transcript_df["hftoken"] = transcript_df.word.apply(
            lambda x: tokenizer.tokenize(str(x))
        )
        transcript_df = transcript_df.explode("hftoken", ignore_index=True)
        transcript_df["token_id"] = transcript_df.hftoken.apply(
            tokenizer.convert_tokens_to_ids
        )

        for run in tqdm(RUNS, desc="run ", leave=False):
            audio_path.update(task=f"lpp{lang}", section=f"{run}")
            audio_file_path = audio_path.fpath
            if lang != "EN":
                audio_file_path = audio_file_path.replace("section-", "section_")

            transcript_run_df = transcript_df[transcript_df["section"] == run]
            embeddings = seamless(
                model,
                tokenizer,
                processor.feature_extractor,
                audio_file_path,
                transcript_run_df,
                device,
            )

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.savez(output_path, **embeddings)

        transcript_path = output_path.copy().update(ext="csv")
        del transcript_path["run"]
        transcript_df.to_csv(transcript_path)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "-m",
        "--modelname",
        default="facebook/seamless-m4t-v2-large",
        # required=True,
    )
    parser.add_argument("-a", "--model-alias")
    parser.add_argument("-l", "--language", nargs="+", choices=LANGS, default=LANGS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
