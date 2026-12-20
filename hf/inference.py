"""Reconstruct a file or audio dataset with ET-greedy or ET-dp.

Place the ET Safetensors checkpoint and Stable Audio Open 1.0 VAE beside this
file, or install huggingface_hub and run hf auth login to download missing weights.

    python -m pip install "torch>=2.6" numpy soundfile safetensors
    python inference.py --input song.wav --output-dir out
    python inference.py --dataset audio --output-dir out-dp --model dp --keep 0.7

The CLI, file handling and reconstruction loop come first. All model layers
are included below so that no repository or training packages are needed.
The Elastic Time layers and frame selectors are from dbralios/elastic-time.
See the copyright and license notices at the end of this file.
"""

from __future__ import annotations

import argparse
import math
import os
from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

SAMPLE_RATE = 44100
DOWNSAMPLE = 2048
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".aif", ".aiff"}
VAE_REPO = "stabilityai/stable-audio-open-1.0"
VAE_FILE = "vae/diffusion_pytorch_model.safetensors"
VAE_REVISION = "f21265c1e2710b3bd2386596943f0007f55f802e"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Reconstruct audio with ET-greedy or ET-dp.",
        epilog="Try python %(prog)s --dataset audio --output-dir out --model dp --keep 0.7",
    )
    parser.add_argument("--input", "--dataset", type=Path, required=True, help="Audio file or directory (recursive)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Destination for reconstructed WAVs")
    parser.add_argument("--model", choices=["greedy", "dp"], default="greedy")
    parser.add_argument(
        "--keep", type=float, default=0.5, help="Fraction of latent frames kept per recording (default 0.5)"
    )
    parser.add_argument(
        "--weights-dir", type=Path, default=Path(__file__).absolute().parent, help="Defaults to the script directory"
    )
    parser.add_argument("--autoencoder", type=Path, help="Stable Audio Open 1.0 VAE .safetensors or full model.ckpt")
    parser.add_argument(
        "--hf-repo",
        default="dbralios/elastic-time",
        metavar="OWNER/REPO",
        help="Hub repo for missing Elastic Time weights (default %(default)s)",
    )
    parser.add_argument("--revision", default="main", help="Hub revision for Elastic Time weights")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Uses CUDA when available, otherwise CPU",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N files in sorted order")
    parser.add_argument("--seed", type=int, default=2, help="Seed for both variational encoders")
    return parser


def run(parser, args, reconstruct_fn):
    if not 0 < args.keep <= 1:
        parser.error("--keep must be in (0, 1]. The models were trained with 0.5 to 0.995.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    if args.device == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(8, torch.get_num_threads()))
    try:
        jobs = output_paths(args.input, args.output_dir, args.limit)
        weights, vae_path = model_paths(args)
    except ValueError as error:
        parser.error(str(error))
    print(f"Loading {weights.name} and {vae_path.name} on {args.device}", flush=True)
    model = load_et(weights, args.model).to(args.device)
    ae = load_autoencoder(vae_path).to(args.device)
    torch.manual_seed(args.seed)
    for index, (destination, source) in enumerate(jobs.items(), 1):
        print(f"[{index}/{len(jobs)}] {source} -> {destination}", flush=True)
        reconstruct_file(source, destination, model, ae, args.keep, reconstruct_fn)
    print(f"Wrote {len(jobs)} reconstructed WAV file(s) to {args.output_dir}")


def model_paths(args):
    """Prefer local files and download only missing weights from the Hub."""
    folder = args.weights_dir
    weights = folder / f"ET-{args.model}.safetensors"
    ae = args.autoencoder
    if ae is not None and not ae.is_file():
        raise ValueError(f"Autoencoder file not found: {ae}")
    if ae is None:
        candidates = (VAE_FILE, Path(VAE_FILE).name, "model.ckpt", "model.safetensors")
        ae = next((folder / name for name in candidates if (folder / name).is_file()), None)
    if ae is None:
        ae = hub_file(VAE_REPO, VAE_FILE, VAE_REVISION)
    if not weights.is_file():
        weights = hub_file(args.hf_repo, weights.name, args.revision)
    return weights, ae


def hub_file(repo, name, revision):
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError
    except ImportError as error:
        raise ValueError(f"Install huggingface_hub to download {name} or provide the file locally.") from error
    try:
        return Path(hf_hub_download(repo, name, revision=revision))
    except GatedRepoError as error:
        raise ValueError(f"Request access at https://huggingface.co/{repo}, then run 'hf auth login'.") from error
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        raise ValueError(f"Could not fetch {name} from {repo} at {revision}. {error}") from error


def output_paths(source, out, limit):
    """Plan the entire run before writing anything. Avoid collisions and recursive processing."""
    # Resolve directory aliases for recursion checks, but keep a symlinked file's own name.
    source = source.resolve() if source.is_dir() else source.absolute()
    out = out.resolve()
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output directory is a file: {out}")
    if source.is_file():
        root, inputs = source.parent, [source]
    elif source.is_dir() and source != out:
        root = source
        exclude_out = out.is_relative_to(root)
        inputs = sorted(
            p
            for p in root.rglob("*")
            if p.suffix.lower() in AUDIO_EXTENSIONS and p.is_file() and not (exclude_out and out in p.parents)
        )[:limit]
    else:
        raise ValueError("Provide an audio file or directory and a separate output directory.")
    if not inputs:
        raise ValueError(f"No supported audio files found in {root}")
    jobs = {}
    for item in inputs:
        destination = out / item.relative_to(root).with_suffix(".wav")
        if destination in jobs or destination.exists():
            raise ValueError(f"Output path already in use: {destination}")
        jobs[destination] = item
    return jobs


def pad_audio(audio):
    """Pad the recording once to a multiple of four SAO frames."""
    if audio.ndim != 2 or audio.shape[0] != 2 or audio.shape[-1] == 0:
        raise ValueError("Expected nonempty stereo audio shaped (2, samples).")
    return F.pad(audio, (0, -audio.shape[-1] % (4 * DOWNSAMPLE)))


@torch.inference_mode()
def reconstruct(audio, model, ae, keep=0.5):
    """Encode, select frames and decode once for the entire 44.1 kHz stereo recording."""
    device = next(model.parameters()).device
    padded = pad_audio(audio).unsqueeze(0).to(device)
    latents = sample_latents(ae.encoder(padded))
    decoded, _ = model(latents, keep)
    return ae.decoder(decoded)[0, :, : audio.size(-1)].to(audio.device)


def reconstruct_file(source, destination, model, ae, keep, reconstruct_fn=reconstruct):
    import soundfile as sf

    samples, rate = sf.read(source, dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError(f"Empty audio file {source}")
    audio = torch.from_numpy(samples[:, :2].T).contiguous()
    stereo = to_44100(audio, rate).clamp(-1, 1).expand(2, -1)
    output = reconstruct_fn(stereo, model, ae, keep)
    if not torch.isfinite(output).all():
        raise ValueError(f"Non-finite reconstruction for {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        sf.write(stream, output.clamp(-1, 1).T.numpy(), SAMPLE_RATE, format="WAV", subtype="PCM_24")


def sample_latents(encoded):
    mean, scale = encoded.chunk(2, dim=1)
    return mean + torch.randn_like(mean) * (F.softplus(scale) + 1e-4)


class ElasticTime(nn.Module):
    """The two released models share an architecture and use different weights."""

    def __init__(self, variant):
        super().__init__()
        self.select = {"dp": dp_h_batched, "greedy": greedy_h_rnn}[variant]
        self.encoder = ConvNeXtStack(64, 6, 1024, 128)
        self.decoder = ConvNeXtStack(64, 6, 1024, 64)
        self.predictor = ElasticTimeAutoregressiveGRU(128, 64, num_layers=3)
        # The trained encoder and decoder are unconditional, so frame selection controls the rate.

    def forward(self, latents, keep):
        """Return reconstructed latents and frame offsets. Zeros mark retained frames."""
        if not 0 < keep <= 1:
            raise ValueError("keep must be in (0, 1].")
        z = sample_latents(self.encoder(latents))
        target = max(1, int(keep * z.shape[-1]))
        if target == z.shape[-1]:
            offsets = torch.zeros((z.shape[0], target), device=z.device, dtype=torch.long)
        else:
            offsets = self.select(z, self.predictor, target_length=target)
            if not ((offsets == 0).sum(1) == target).all():
                raise ValueError("Frame selection could not reach the requested length. Try a higher --keep.")
            predictions = _rollout_predictor_latents_for_predictor(z, self.predictor, int(offsets.max()))
            z = mix_with_elastic_time_segments(z, predictions, offsets)
        return self.decoder(z), offsets


def load_et(path, variant):
    model = ElasticTime(variant)
    weights = load_tensors(path)
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)


def load_tensors(path):
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path), device="cpu")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def load_autoencoder(path):
    weights = load_tensors(path)
    if "state_dict" in weights:
        weights = weights["state_dict"]
    if any(k.startswith("pretransform.model.") for k in weights):
        weights = convert_full_vae(weights)
    ae = AudioVAE()
    ae.load_state_dict(weights, strict=True)
    # Fold weight normalization once, instead of recomputing it for each clip.
    for layer in list(ae.modules()):
        if isinstance(layer, (nn.Conv1d, nn.ConvTranspose1d)):
            nn.utils.parametrize.remove_parametrizations(layer, "weight")
    return ae.eval().requires_grad_(False)


def to_44100(audio, rate):
    """Band-limited resampling on CPU with the evaluation code's Hann-windowed sinc filter."""
    if rate == SAMPLE_RATE:
        return audio
    divisor = math.gcd(rate, SAMPLE_RATE)
    down, up = rate // divisor, SAMPLE_RATE // divisor
    cutoff = 0.99 * min(down, up)
    radius = math.ceil(6 * down / cutoff)
    length = (audio.shape[-1] * up + down - 1) // down

    def sinc_filter(positions):
        angle = (positions * cutoff).clamp(-6, 6) * math.pi
        envelope = torch.cos(angle / 6 / 2).square()
        sinc = torch.where(angle == 0, 1.0, angle.sin() / angle)
        return sinc * (envelope * (cutoff / down))

    # Common sample rates have a compact bank of repeating fractional delays.
    if up * (2 * radius + down) <= 2_000_000:
        taps = torch.arange(-radius, radius + down, dtype=audio.dtype) / down
        phase = torch.arange(up, dtype=audio.dtype) / up
        filters = sinc_filter(taps[None, :] - phase[:, None])
        padded = F.pad(audio, (radius, radius + down))
        result = F.conv1d(padded[:, None, :], filters[:, None, :], stride=down)
        return result.transpose(1, 2).flatten(1)[:, :length]

    # Avoid a large convolution kernel for unusual, relatively prime rates.
    taps = torch.arange(-radius, radius + 1)
    padded = F.pad(audio, (radius, radius))
    result = audio.new_empty(audio.size(0), length)
    step = max(1, 250_000 // taps.numel())
    for start in range(0, length, step):
        stop = min(start + step, length)
        ticks = torch.arange(start, stop) * down
        indices = (ticks // up)[:, None] + taps + radius
        delay = (ticks % up)[:, None] / up
        filters = sinc_filter((taps - delay) / down)
        result[:, start:stop] = (padded[:, indices] * filters).sum(-1)
    return result


# Elastic Time encoder, decoder and recurrent predictor.
class Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int):
        """
        Transpose two dimensions of the input tensor.

        Args:
            dim0 (int): First dimension to swap.
            dim1 (int): Second dimension to swap.
        """
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.transpose(self.dim0, self.dim1)


class GRN(nn.Module):
    """GRN (Global Response Normalization) layer"""

    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Gx = torch.norm(x, p=2, dim=(1,), keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    """ConvNeXtV2 Block.

    Args:
        dim (int): Number of input channels.
    """

    def __init__(self, dim: int):
        super().__init__()

        self.residual_block = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim),
            Transpose(1, 2),
            nn.LayerNorm(dim, eps=1e-6),
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            GRN(2 * dim),
            nn.Linear(2 * dim, dim),
            Transpose(1, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input = x
        x = self.residual_block(x)
        x = input + x
        return x


class ConvNeXtStack(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_blocks: int,
        hidden_dim: int,
        output_dim: int,
    ):
        super(ConvNeXtStack, self).__init__()

        self.blocks = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            *[ConvNeXtV2Block(hidden_dim) for _ in range(num_blocks)],
            nn.Conv1d(hidden_dim, output_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the ConvNeXt stack.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, T).

        Returns:
            torch.Tensor: Output tensor of shape (B, C, T).
        """
        return self.blocks(x)


class SwiGLUFFN(nn.Module):
    """
    SwiGLU feed-forward block with RMSNorm.

    Shapes:
      - x: (N, C) -> (N, C)
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)

        self.norm = nn.RMSNorm(self.dim)
        self.w1a = nn.Linear(self.dim, self.hidden_dim)
        self.w1b = nn.Linear(self.dim, self.hidden_dim)
        self.w2 = nn.Linear(self.hidden_dim, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        gated = F.silu(self.w1a(x_norm)) * self.w1b(x_norm)
        delta = self.w2(gated)
        return x + delta


class ElasticTimeAutoregressiveGRU(nn.Module):
    """
    Single-step autoregressive predictor built from stacked GRUCell layers.

    For each forward call, we perform one recurrent update. The temporal axis `T`
    is treated as batch-like, so each timestep is updated independently within the
    same call.

    Update rule:
        x_0 = in_proj(z)
        h_0_next = GRUCell_0(x_0, h_0)
        h_l_next = GRUCell_l(h_{l-1}_next, h_l), for l = 1..L-1
        z_next = out_proj(h_{L-1}_next)

    Shapes:
      - z: (B, C, T)
      - h: (B, L, H, T), optional
      - out: same shape as z
      - h_next: same shape as h
    """

    def __init__(
        self,
        hidden_dim: int,
        input_dim: int,
        num_layers: int = 2,
    ):
        super().__init__()

        self.hidden_dim = int(hidden_dim)
        self.input_dim = int(input_dim)
        self.num_layers = int(num_layers)

        # Projections
        self.in_proj = nn.Linear(self.input_dim, self.hidden_dim)
        self.out_proj = nn.Sequential(
            SwiGLUFFN(dim=self.hidden_dim, hidden_dim=self.hidden_dim * 4),
            nn.Linear(self.hidden_dim, self.input_dim),
        )

        self.cells = nn.ModuleList(
            [
                nn.GRUCell(input_size=self.hidden_dim, hidden_size=self.hidden_dim)
                for _ in range(self.num_layers)
            ]
        )

        self.h_initial = nn.Parameter(torch.zeros(self.hidden_dim))

    def initial_hidden(
        self,
        batch_size: int,
        time_steps: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Create initial hidden state cache with shape (B, L, H, T)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if time_steps < 1:
            raise ValueError(f"time_steps must be >= 1, got {time_steps}")

        return (
            self.h_initial.view(1, 1, self.hidden_dim, 1)
            .expand(batch_size, self.num_layers, self.hidden_dim, time_steps)
            .to(device=device, dtype=dtype)
        )

    def forward(self, z: torch.Tensor, h: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one autoregressive prediction step.

        Args:
            z (torch.Tensor): Current latent tensor of shape (B, C, T), where C == input_dim.
            h (torch.Tensor | None, optional): Previous hidden state of shape
                (B, L, H, T), where L == num_layers and
                H == hidden_dim. If None, a broadcasted `h_initial` is used.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - out: Predicted next latent with same shape as z.
                - h_next: Updated hidden state with shape (B, L, H, T).
        """

        if z.ndim != 3:
            raise ValueError(f"z must be (B,C,T); got {tuple(z.shape)}")

        B, Cin, T = z.shape
        if Cin != self.input_dim:
            raise ValueError(f"Expected input C={self.input_dim}, got C={Cin}")

        if h is not None and h.shape != (B, self.num_layers, self.hidden_dim, T):
            raise ValueError(f"h must be (B,L,H,T)=({B},{self.num_layers},{self.hidden_dim},{T}), got {tuple(h.shape)}")

        # Treat T as batch-like: reshape (B, Cin, T) -> (B*T, Cin)
        z = z.permute(0, 2, 1).contiguous().view(B * T, self.input_dim)  # (B*T, Cin)
        if h is None:
            h_tensor = self.initial_hidden(B, T, device=z.device, dtype=z.dtype)
        else:
            h_tensor = h
        h_bt = h_tensor.permute(0, 3, 1, 2).contiguous().view(B * T, self.num_layers, self.hidden_dim)

        # Project into hidden dim
        z_proj = self.in_proj(z)  # (B*T, dim)

        h_next = []

        # Apply stacked GRUCells at each timestep independently
        x_l = z_proj
        for l, cell in enumerate(self.cells):
            h_l = cell(x_l, h_bt[:, l, :])
            h_next.append(h_l)
            x_l = h_l

        h_next = torch.stack(h_next, dim=1)  # (B*T, num_layers, hidden_dim)

        # Project back to input dim (if needed) and restore shape
        y = self.out_proj(x_l)  # (B*T, Cin)
        out = y.view(B, T, Cin).permute(0, 2, 1).contiguous()  # (B, Cin, T)
        h_next = (
            h_next.view(B, T, self.num_layers, self.hidden_dim).permute(0, 2, 3, 1).contiguous()
        )  # (B, num_layers, hidden_dim, T)

        return out, h_next


# Greedy and dynamic programming frame selection and reconstruction.
@torch.no_grad()
def greedy_h_rnn(
    z: torch.Tensor,
    predictor: torch.nn.Module,
    target_length: int,
) -> torch.Tensor:
    """
    Compute Elastic Time greedy offset mask ``h`` for recurrent predictors.

    Args:
        z: Latents of shape (B, C, T).
        predictor: Recurrent Elastic Time predictor module. Must expose
            ``initial_hidden(batch_size, time_steps, *, device, dtype)`` and
            return ``(pred, h_next)`` from ``forward``.
        target_length: Integer number of frames to keep in each sample.

    Returns:
        Offset mask ``h`` of shape (B, T) with values in [0..T-1].
    """
    if z.ndim != 3:
        raise ValueError(f"z must be (B, C, T), got {tuple(z.shape)}")

    B, C, T = z.shape

    if type(target_length) is not int:
        raise ValueError("target_length must be an integer")
    target_length = max(1, min(target_length, T))

    inf = float("inf")
    h = torch.zeros(B, T, dtype=torch.long, device=z.device)

    seq = z.detach().clone()

    hidden_states = predictor.initial_hidden(B, T, device=z.device, dtype=z.dtype)
    hidden_states = hidden_states.clone()

    err = torch.full((B, T), inf, device=z.device, dtype=torch.float32)
    pred_all, _ = predictor(seq[:, :, :-1], hidden_states[:, :, :, :-1])
    err[:, 1:] = (seq[:, :, 1:] - pred_all).float().pow(2).mean(dim=1)

    for _ in range(T - target_length):
        cur_err, t = err.min(dim=1)
        active = torch.isfinite(cur_err)
        if not active.any():
            break

        b_idx = active.nonzero(as_tuple=True)[0]
        t_sel = t[b_idx]

        prev = seq[b_idx, :, t_sel - 1].unsqueeze(-1)
        prev_hidden = hidden_states[b_idx, :, :, t_sel - 1].unsqueeze(-1)
        pred_sel, next_hidden = predictor(prev, prev_hidden)
        pred_sel = pred_sel.squeeze(-1)
        next_hidden = next_hidden.squeeze(-1)

        seq[b_idx, :, t_sel] = pred_sel
        hidden_states[b_idx, :, :, t_sel] = next_hidden

        h[b_idx, t_sel] = h[b_idx, t_sel - 1] + 1

        err[b_idx, t_sel] = inf
        err[b_idx, t_sel - 1] = inf

        t_next = t_sel + 1
        has_next = t_next < T
        if has_next.any():
            b2 = b_idx[has_next]
            t_sel2 = t_sel[has_next]
            t_next2 = t_next[has_next]

            finite_next = torch.isfinite(err[b2, t_next2])
            if finite_next.any():
                b3 = b2[finite_next]
                t_sel3 = t_sel2[finite_next]
                t_next3 = t_next2[finite_next]

                cur = seq[b3, :, t_sel3].unsqueeze(-1)
                cur_hidden = hidden_states[b3, :, :, t_sel3].unsqueeze(-1)
                pred_next, _ = predictor(cur, cur_hidden)
                pred_next = pred_next.squeeze(-1)

                nxt = seq[b3, :, t_next3]

                err[b3, t_next3] = (nxt - pred_next).float().pow(2).mean(dim=1)

    return h


def _precompute_segment_costs_batched(
    z: torch.Tensor,
    predictor: torch.nn.Module,
    max_k: int,
) -> torch.Tensor:
    """
    Batched version of ``_precompute_segment_costs``.

    Args:
        z: Latents of shape (B, C, T).
        predictor: Recurrent predictor returning ``(pred, h_next)``.
        max_k: Maximum segment length to evaluate.

    Returns:
        Segment cost tensor of shape (B, T, Lmax + 1), where
        ``Lmax = min(max_k, T - 1)``.
    """
    if z.ndim != 3:
        raise ValueError(f"z must be (B,C,T), got {tuple(z.shape)}")

    B, C, T = z.shape
    max_l = min(max_k, T - 1)

    seg_cost = torch.full((B, T, max_l + 1), float("inf"), device=z.device, dtype=torch.float32)
    seg_cost[:, :, 0] = 0.0

    if max_l == 0:
        return seg_cost

    current = z
    h_state = None
    running = torch.zeros(B, T, device=z.device, dtype=torch.float32)

    for l in range(1, max_l + 1):
        current, h_state = predictor(current, h_state)

        if current.ndim != 3 or current.shape != (B, C, T):
            raise ValueError(f"predictor output shape mismatch: expected {(B, C, T)}, got {tuple(current.shape)}")

        # Valid anchors satisfy a + l <= T - 1  =>  a < T - l.
        valid_len = T - l
        pred_valid = current[:, :, :valid_len]
        target_valid = z[:, :, l:]

        step = (pred_valid.float() - target_valid.float()).pow(2).mean(dim=1)
        running[:, :valid_len] = running[:, :valid_len] + step
        seg_cost[:, :valid_len, l] = running[:, :valid_len]

    return seg_cost


@torch.no_grad()
def dp_h_batched(
    z: torch.Tensor,
    predictor: torch.nn.Module,
    target_length: int,
) -> torch.Tensor:
    """
    Batched DP to compute optimal segment-based replacement mask ``h``.

    Args:
        z: Latents of shape (B, C, T).
        predictor: Recurrent predictor following the step API used in
            ``train_rebottleneck_elastic_time``.
        target_length: Integer number of frames to keep in each sample.

    Returns:
        Offset mask ``h`` of shape (B, T) with values in [0..T-1].
    """

    if z.ndim != 3:
        raise ValueError(f"z must be (B, C, T), got {tuple(z.shape)}")

    B, _, T = z.shape
    device = z.device

    if type(target_length) is not int:
        raise ValueError("target_length must be an integer")
    target_length = max(1, min(target_length, T))
    max_target_k = T - target_length

    if max_target_k == 0:
        return torch.zeros(B, T, device=device, dtype=torch.long)

    predictor = predictor.to(device=device, dtype=z.dtype)
    seg_cost = _precompute_segment_costs_batched(z, predictor, max_target_k)  # (B, T, Lmax + 1)

    _, _, L1 = seg_cost.shape
    max_l = min(L1 - 1, max_target_k, T - 1)

    inf = float("inf")
    dp = torch.full((B, T + 1, max_target_k + 1), inf, device=device, dtype=torch.float32)
    dp[:, 0, 0] = 0.0

    # prev_l is sufficient for backtracking:
    # a_prev = a_cur - l - 1, k_prev = k_cur - l
    prev_l = torch.full((B, T + 1, max_target_k + 1), -1, device=device, dtype=torch.int32)

    kk = torch.arange(max_target_k + 1, device=device, dtype=torch.int64)[None, None, :]  # (1,1,Kmax+1)

    for a in range(T):
        L = min(max_l, T - 1 - a) + 1  # includes l=0
        ll = torch.arange(L, device=device, dtype=torch.int64)[None, :, None]  # (1,L,1)

        row_slice = slice(a + 1, a + 1 + L)
        base = dp[:, a, :].unsqueeze(1)  # (B,1,Kmax+1)

        idx = kk - ll  # (1,L,Kmax+1)
        valid = idx >= 0
        idx_clamped = idx.clamp(min=0).expand(B, L, max_target_k + 1)

        gathered = base.expand(B, L, max_target_k + 1).gather(2, idx_clamped)
        gathered = gathered.masked_fill(~valid.expand(B, L, max_target_k + 1), inf)

        cost = seg_cost[:, a, :L].to(torch.float32).unsqueeze(-1)  # (B,L,1)
        cand = gathered + cost

        old = dp[:, row_slice, :]
        better = cand < old
        dp[:, row_slice, :] = torch.where(better, cand, old)

        old_prev = prev_l[:, row_slice, :]
        l_broadcast = ll.expand(B, L, max_target_k + 1).to(torch.int32)
        prev_l[:, row_slice, :] = torch.where(better, l_broadcast, old_prev)

    h = torch.zeros(B, T, device=device, dtype=torch.long)
    for b in range(B):
        k_target = max_target_k
        if not torch.isfinite(dp[b, T, k_target]):
            raise RuntimeError(
                "No feasible DP solution. "
                f"sample={b}, target_length={target_length}, T={T}."
            )

        a_cur, k_cur = T, k_target
        while not (a_cur == 0 and k_cur == 0):
            l = int(prev_l[b, a_cur, k_cur].item())
            if l < 0:
                raise RuntimeError("Backtracking failed: missing predecessor.")

            a_prev = a_cur - l - 1
            k_prev = k_cur - l
            if a_prev < 0 or k_prev < 0:
                raise RuntimeError("Backtracking failed: invalid predecessor state.")

            if l > 0:
                h[b, a_prev + 1 : a_prev + l + 1] = torch.arange(1, l + 1, device=device, dtype=torch.long)

            a_cur, k_cur = a_prev, k_prev

    return h


def _rollout_predictor_latents_for_predictor(
    z: torch.Tensor,
    predictor: torch.nn.Module,
    max_k: int,
) -> torch.Tensor:
    """
    Roll out predictor for ``k=1..max_k`` and return ``(B, max_k, C, T)``.

    The recurrent predictor returns ``(pred, h_next)``.
    """
    if max_k < 0:
        raise ValueError(f"max_k must be >= 0, got {max_k}")
    if z.ndim != 3:
        raise ValueError(f"z must be (B, C, T), got {tuple(z.shape)}")

    B, C, T = z.shape
    if max_k == 0:
        return torch.zeros(B, 0, C, T, device=z.device, dtype=z.dtype)

    current = z
    h_state = None
    z_preds = torch.zeros(B, max_k, C, T, device=z.device, dtype=z.dtype)

    for k in range(max_k):
        current, h_state = predictor(current, h_state)

        if current.ndim != 3 or current.shape != (B, C, T):
            raise ValueError(f"predictor output shape mismatch: expected {(B, C, T)}, got {tuple(current.shape)}")

        z_preds[:, k, :, :] = current

    return z_preds


def mix_with_elastic_time_segments(z: torch.Tensor, z_preds: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """
    Mix original latents with Elastic Time rollouts using offset mask ``h``.

    Args:
        z: Latents of shape (B, C, T).
        z_preds: Elastic Time rollouts of shape (B, K, C, T), where
            ``z_preds[b, k-1, :, t0] = A^k z[b, :, t0]`` for ``k in [1..K]``.
        h: Offset mask of shape (B, T) with values in [0..K].
            ``h[t] = 0`` keeps ``z_t`` and ``h[t] = k`` uses ``A^k z_{t-k}``.

    Returns:
        Mixed latents of shape (B, C, T).
    """
    if z.ndim != 3:
        raise ValueError(f"z must be (B, C, T), got {tuple(z.shape)}")
    if z_preds.ndim != 4:
        raise ValueError(f"z_preds must be (B, K, C, T), got {tuple(z_preds.shape)}")
    if h.ndim != 2:
        raise ValueError(f"h must be (B, T), got {tuple(h.shape)}")

    device = z.device
    B, C, T = z.shape
    Bp, K, Cp, Tp = z_preds.shape
    if Bp != B or Cp != C or Tp != T:
        raise ValueError(f"z_preds shape mismatch: expected ({B}, K, {C}, {T}), got {tuple(z_preds.shape)}")
    if h.shape != (B, T):
        raise ValueError(f"h shape mismatch: expected {(B, T)}, got {tuple(h.shape)}")

    h = h.to(device=device, dtype=torch.long)
    keep_mask = h == 0
    if K == 0:
        if not bool(keep_mask.all()):
            raise ValueError("h contains non-zero offsets but z_preds has K=0")
        return z

    t = torch.arange(T, device=device).view(1, T).expand(B, T)
    s_idx = t - h

    k_idx = (h - 1).clamp(min=0)
    lin_idx = k_idx * T + s_idx

    z_preds_flat = z_preds.permute(0, 2, 1, 3).reshape(B, C, K * T)
    pred_from_rollouts = z_preds_flat.gather(2, lin_idx.unsqueeze(1).expand(-1, C, -1))

    return torch.where(keep_mask.unsqueeze(1), z, pred_from_rollouts)


# Stable Audio Open 1.0. This is the fixed Oobleck architecture used by Elastic
# Time. Only the VAE is needed, including when the input is a full model.ckpt.
class Snake(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, width, 1))
        self.beta = nn.Parameter(torch.zeros(1, width, 1))

    def forward(self, x):
        return x + (1.0 / (self.beta.exp() + 1e-9)) * torch.sin(x * self.alpha.exp()).square()


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.snake1 = Snake(width)
        self.conv1 = weight_norm(nn.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation))
        self.snake2 = Snake(width)
        self.conv2 = weight_norm(nn.Conv1d(width, width, 1))

    def forward(self, x):
        y = self.conv1(self.snake1(x))
        return x + self.conv2(self.snake2(y))


def audio_stack(*, encoder):
    widths = [128, 128, 256, 512, 1024, 2048]
    strides = [2, 4, 4, 8, 8]
    if not encoder:
        widths.reverse()
        strides.reverse()
    blocks = []
    for current, following, stride in zip(widths[:-1], widths[1:], strides, strict=True):
        width = current if encoder else following
        residuals = {f"res_unit{i}": Residual(width, d) for i, d in enumerate([1, 3, 9], 1)}
        conv = nn.Conv1d if encoder else nn.ConvTranspose1d
        sample = weight_norm(conv(current, following, 2 * stride, stride=stride, padding=stride // 2))
        if encoder:
            layers = dict(**residuals, snake1=Snake(current), conv1=sample)
        else:
            layers = dict(snake1=Snake(current), conv_t1=sample, **residuals)
        blocks.append(nn.Sequential(OrderedDict(layers)))
    last = nn.Conv1d(widths[-1], 128, 3, padding=1) if encoder else nn.Conv1d(widths[-1], 2, 7, padding=3, bias=False)
    return nn.Sequential(
        OrderedDict(
            conv1=weight_norm(nn.Conv1d(2 if encoder else 64, widths[0], 7, padding=3)),
            block=nn.Sequential(*blocks),
            snake1=Snake(widths[-1]),
            conv2=weight_norm(last),
        )
    )


class AudioVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = audio_stack(encoder=True)
        self.decoder = audio_stack(encoder=False)


def convert_full_vae(weights):
    """Map the full Stable Audio Open checkpoint to its standalone VAE names."""
    blocks = {
        "encoder": ("res_unit1", "res_unit2", "res_unit3", "snake1", "conv1"),
        "decoder": ("snake1", "conv_t1", "res_unit1", "res_unit2", "res_unit3"),
    }
    converted = {}
    prefix = "pretransform.model."
    for key, tensor in weights.items():
        if not key.startswith(prefix):
            continue
        side, _, layer, *tail = key.removeprefix(prefix).split(".")
        if layer in ("0", "6", "7"):
            part = {"0": "conv1", "6": "snake1", "7": "conv2"}[layer]
        else:
            part = f"block.{int(layer) - 1}." + blocks[side][int(tail[1])]
            tail = tail[2:]
            if tail[0] == "layers":
                part += "." + ("snake1", "conv1", "snake2", "conv2")[int(tail[1])]
                tail = tail[2:]
        if "snake" in part:
            tensor = tensor.reshape(1, -1, 1)
        converted[".".join([side, part, *tail])] = tensor
    if not converted:
        raise ValueError("No Stable Audio Open autoencoder tensors found in the checkpoint.")
    return converted


def main():
    parser = build_parser()
    run(parser, parser.parse_args(), reconstruct)


if __name__ == "__main__":
    main()


# MIT License
#
# Copyright (c) 2026 Dimitrios Bralios (Elastic Time)
# Copyright (c) 2023 Stability AI (Stable Audio Tools)
# Copyright (c) 2022 NVIDIA CORPORATION. (Snake activation)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Resampling adapted from torchaudio.functional.resample.
# BSD 2-Clause License
#
# Copyright (c) 2017 Facebook Inc. (Soumith Chintala),
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
