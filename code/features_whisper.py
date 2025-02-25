"""Extract speech embeddings from Whisper's encoder.
"""

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor
from util.audio import load_audio
from util.constants import LANGS, RUNS
from util.path import Path

torch.set_grad_enabled(False)


def whisper(model, processor, audio_path, device, sr=16000):

    waveform = load_audio(audio_path)

    # split into chunks
    chunk_length = 30  # seconds
    chunk_num = int(np.ceil(len(waveform) / sr / chunk_length))
    chunk_splits = np.arange(1, chunk_num) * chunk_length * sr
    chunks = np.split(waveform, chunk_splits)

    states = []
    with torch.no_grad():
        for chunk in chunks:
            encoder_inputs = processor.feature_extractor(
                chunk, return_tensors="pt", sampling_rate=sr
            )
            input_features = encoder_inputs["input_features"].to(device)
            outputs = model.encoder(input_features=input_features)
            states.append(outputs.last_hidden_state)
    states = torch.concat(states)
    states = states.reshape(-1, states.shape[-1])
    states = states.numpy(force=True)

    # cut off last chunk if needed
    enc_sample_rate = 50  # Hz
    audio_len_s = waveform.shape[0] / sr
    state_len_s = states.shape[0] / enc_sample_rate
    difference_s = state_len_s - audio_len_s
    assert difference_s > 0
    samples_to_cut = int(np.ceil(difference_s * enc_sample_rate))
    states_cut = states[:-samples_to_cut, :]

    # fMRI sample rate = 1 / TR = 0.5 Hz
    # resample by chunking and averaging. 100 samples = 2 s (TR)
    chunks = np.array_split(states_cut, int(np.ceil(len(states_cut) / 100)))
    ds_states = np.vstack([c.mean(axis=0, keepdims=True) for c in chunks])

    return ds_states


def main(modelname: str, device: str, **kwargs):

    # Load model
    print("Loading model...")
    processor = AutoProcessor.from_pretrained(modelname)
    model = AutoModel.from_pretrained(modelname)

    print(
        f"Model : {modelname}"
        f"Model class : {type(model)}"
        f"\nLayers: {model.config.num_hidden_layers}"
        f"\nEmbDim: {model.config.hidden_size}"
    )
    model = model.eval()
    model = model.to(device)

    model_alias = modelname.split("/")[-1]

    audio_path = Path(root="ds003643/stimuli", task="lppXX", section="X", ext="wav")
    output_path = Path(root=f"mats/{model_alias}", task="lppXX", run="X", ext="npy")

    for lang in tqdm(LANGS, desc="lang"):
        for run in tqdm(RUNS, desc="run ", leave=False):
            audio_path.update(task=f"lpp{lang}", section=f"{run}")
            file_path = audio_path.fpath
            if lang != "EN":
                file_path = file_path.replace("section-", "section_")

            embeddings = whisper(model, processor, file_path, device)

            output_path.update(task=f"lpp{lang}", run=f"{run}")
            output_path.mkdirs()
            np.save(output_path, embeddings)


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("-m", "--modelname", default="openai/whisper-large-v3")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-cpu", action="store_true")
    _args = parser.parse_args()

    if torch.cuda.is_available() and not _args.force_cpu and _args.device == "cpu":
        _args.device = "cuda"
    main(**vars(_args))
