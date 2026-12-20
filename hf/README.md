---
library_name: pytorch
pipeline_tag: audio-to-audio
tags:
- audio
- neural-audio-codec
- dynamic-frame-rate
- arxiv:2606.27320
- doi:10.21437/Interspeech.2026-3031
inference: false
---
# Elastic Time

This repository contains the inference code and checkpoints for [Elastic Time: Dynamic Frame Rate Bottlenecks for Neural Audio Coding](https://www.isca-archive.org/interspeech_2026/bralios26_interspeech.html) (Interspeech 2026).

[arXiv](https://arxiv.org/abs/2606.27320) - [Training code](https://github.com/dbralios/elastic-time)

## Quick start

Elastic Time is an audio autoencoder with a variable frame rate at its bottleneck. With `--keep 0.5`, it retains half of the maximum possible latent frames across a sample, keeping more at some points in time and fewer at others.

You need Python 3.10 or later and a CPU or CUDA GPU. The inference script is standalone and runs independently of the training repository.

### 1. Get the script and access to the weights

- Download [inference.py](./inference.py) and open a terminal in the folder where you saved it. If you cloned the GitHub repository, run `cd hf` from the repository root.
- **Public Elastic Time checkpoints require no token.** Both models also use the Stable Audio Open 1.0 autoencoder (VAE). Stability AI gates this download, so if you need the VAE, sign in to Hugging Face and accept the terms on the [Stable Audio Open 1.0 model page](https://huggingface.co/stabilityai/stable-audio-open-1.0).

The steps below download the weights automatically. If you prefer to manage the files yourself, follow [Manual setup](#manual-setup) instead of step 2.

### 2. Install dependencies and sign in if needed

```bash
python -m pip install "torch>=2.6" numpy soundfile safetensors "huggingface_hub>=0.34"
```

**Already have the VAE?** Skip login and add `--autoencoder /path/to/diffusion_pytorch_model.safetensors` to the command in step 3. The script can still download the public ET checkpoint automatically.

**Need the VAE?** Run the following command and paste a [Hugging Face read token](https://huggingface.co/settings/tokens) from the account you used in step 1 when prompted.

```bash
hf auth login
```

### 3. Run inference on one file

Replace `input.wav` with the path to your audio file.

```bash
python inference.py --input input.wav --output-dir out
```

On the first run, the script downloads ET-greedy (206 MB) and the shared VAE (624 MB) if they are missing locally. Hugging Face caches both files for later runs.


## Choose a model and frame rate

| Model | Option | How it selects frames |
| --- | --- | --- |
| [ET-greedy](https://huggingface.co/dbralios/elastic-time/blob/main/ET-greedy.safetensors) | `--model greedy` (default) | Greedy selection |
| [ET-dp](https://huggingface.co/dbralios/elastic-time/blob/main/ET-dp.safetensors) | `--model dp` | Dynamic programming |

`--keep` sets the fraction of latent frames retained across each padded recording, rounded down to a whole number of frames.

To try ET-dp with 70% of the frames, run

```bash
python inference.py --input input.wav --output-dir out-dp --model dp --keep 0.7
```

## Run inference on a dataset

Point `--dataset` at a folder of audio files. To test the first two files in sorted order, run

```bash
python inference.py --dataset ./audio --output-dir ./preview --limit 2
```

To process the entire folder, omit `--limit`

```bash
python inference.py --dataset ./audio --output-dir ./reconstructed
```

The script scans subfolders recursively.

## Inference options

- **Audio formats.** The dataset scanner accepts WAV, FLAC, MP3, OGG and AIFF files supported by your SoundFile installation. The script duplicates mono channels and uses the first two channels of multichannel recordings.
- **Device.** The script uses CUDA when available. Add `--device cpu` to force CPU inference.
- **Repeatability.** Both variational encoders sample during inference. For comparisons, keep the input order, device and `--seed` (default 2) the same.
- **Output.** The script processes each recording in a single pass and writes reconstructed audio.
- **Hub downloads.** The script looks for local weights first. For missing ET weights, `--hf-repo` defaults to `dbralios/elastic-time` and `--revision` defaults to `main`. The VAE uses a separate pinned revision.

Run `python inference.py --help` for all options.

## Manual setup

If you prefer to download the files in your browser, sign in there for the VAE. You can skip CLI login and token creation. Install the four inference dependencies below.

```bash
python -m pip install "torch>=2.6" numpy soundfile safetensors
```

Save the following files beside `inference.py` and keep their original names. You can also put the weights in a separate folder and pass `--weights-dir /path/to/weights`.

1. **One ET checkpoint.** Download [ET-greedy.safetensors](https://huggingface.co/dbralios/elastic-time/blob/main/ET-greedy.safetensors) for the default examples or [ET-dp.safetensors](https://huggingface.co/dbralios/elastic-time/blob/main/ET-dp.safetensors) for `--model dp`.
2. **The shared autoencoder.** Download [diffusion_pytorch_model.safetensors](https://huggingface.co/stabilityai/stable-audio-open-1.0/blob/f21265c1e2710b3bd2386596943f0007f55f802e/vae/diffusion_pytorch_model.safetensors) (624 MB) from Stability AI after accepting its terms. If you already have the full Stable Audio Open 1.0 checkpoint, pass `--autoencoder /path/to/model.ckpt` instead.

Return to [step 3](#3-run-inference-on-one-file). If you downloaded only ET-dp, add `--model dp` to the command.

## Verify the VAE download (optional)

To check the VAE in the Hugging Face cache, run the following in Bash on Linux after step 2. This retrieves the same revision used by the script and checks its SHA-256 digest.

```bash
VAE=$(hf download stabilityai/stable-audio-open-1.0 vae/diffusion_pytorch_model.safetensors \
    --revision f21265c1e2710b3bd2386596943f0007f55f802e --quiet)
echo "2131cdb52020b2473707465449d8bdb4f6cca61c93150a947baca02bc58ffd7b  $VAE" | sha256sum -c -
```

The check should print `OK`. To check a manually downloaded file, set `VAE=./diffusion_pytorch_model.safetensors` and run only the `echo` line.

## Citation

If you use these checkpoints, please cite the paper.

```bibtex
@inproceedings{bralios26_interspeech,
  title     = {{Elastic Time: Dynamic Frame Rate Bottlenecks for Neural Audio Coding}},
  author    = {Dimitrios Bralios and Paris Smaragdis and Minje Kim},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {4167--4172},
  doi       = {10.21437/Interspeech.2026-3031},
  issn      = {2958-1796},
}

@article{bralios2026elastictime,
  title={Elastic Time: Dynamic Frame Rate Bottlenecks for Neural Audio Coding},
  author={Bralios, Dimitrios and Smaragdis, Paris and Kim, Minje},
  journal={arXiv preprint arXiv:2606.27320},
  year={2026}
}
```
