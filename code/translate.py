"""Extract speech embeddings from Whisper's encoder.

https://en.wikipedia.org/wiki/List_of_ISO_639-2_codes
https://github.com/huggingface/transformers/blob/7c233980f4a8b8d4a8426e2072cb9dcdfaefc4f7/src/transformers/models/seamless_m4t/convert_fairseq2_to_hf.py#L38
https://github.com/facebookresearch/seamless_communication/blob/90e2b57ac4d82fa2bfaa25caeffe39ceb8b2ebec/docs/m4t/README.md
https://github.com/google-research/bert/blob/master/multilingual.md
"""

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
from util.audio import load_audio
from util.constants import RUNS, SEAMLESS_LANG_CODES
from util.path import Path
from util.transcript import get_aligned_transcript

torch.set_grad_enabled(False)


def translate(
    language: str,
    model,
    processor,
    audio_path: str | Path,
    transcript_df: pd.DataFrame,
    device: str,
    sr: int = 16000,
) -> list[str]:

    waveform = load_audio(audio_path)

    translated_sentences = []
    for _, sentence_df in tqdm(
        transcript_df.groupby("sentence_index"),
        leave=False,
        ncols=80,
        miniters=20,
        desc="sent",
    ):
        onset_sec = sentence_df["onset"].iloc[0]
        offset_sec = sentence_df["offset"].iloc[-1]
        sentence_waveform = waveform[int(onset_sec * sr) : int(offset_sec * sr)]

        encoder_inputs = processor(
            audios=sentence_waveform, return_tensors="pt", sampling_rate=sr
        )
        audio_inputs = encoder_inputs.to(device)

        outputs = model.generate(**audio_inputs, tgt_lang=language)
        output_token_ids = outputs.cpu().numpy().squeeze()[2:-1]
        output_sentence = processor.decode(output_token_ids)
        translated_sentences.append(output_sentence)

    return translated_sentences


def main(languages: list[str], modelname: str, device: str, **kwargs):

    processor = AutoProcessor.from_pretrained(modelname)
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(modelname)
    model = model.eval()
    model = model.to(device)

    audio_path = Path(root="ds003643/stimuli", task="lppEN", section="X", ext="wav")
    output_path = Path(root=f"mats/translations", task="lppXX", run="X", ext="csv")

    transcript_df = get_aligned_transcript("EN")

    for language in tqdm(languages, ncols=80, disable=len(languages) == 1):

        if language not in SEAMLESS_LANG_CODES:
            print("Unknown language code:", language)
            continue

        for run in tqdm(RUNS, desc="run ", leave=False, ncols=80):
            audio_path.update(section=f"{run}")

            transcript_run_df = transcript_df[transcript_df["section"] == run]
            translation = translate(
                language,
                model,
                processor,
                audio_path,
                transcript_run_df,
                device,
            )

            translation_df = pd.DataFrame(translation)

            output_path.update(task=f"lpp{language.upper()}", run=f"{run}")
            output_path.mkdirs()
            translation_df.to_csv(output_path, header=None)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-l", "--languages", nargs="+", required=True)
    parser.add_argument("-m", "--modelname", default="facebook/seamless-m4t-v2-large")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
