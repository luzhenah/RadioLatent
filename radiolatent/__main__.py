"""Command-line tools for the RadioLatent workflow."""

import argparse
import json
from pathlib import Path
import re

from . import DEFAULT_WEIGHTS, VAE_ID


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("Expected a positive finite number.")
    return number


def cuda_device(value):
    if not re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", value):
        raise argparse.ArgumentTypeError("Select cuda or cuda:N, such as cuda:0.")
    return value


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("inject", "Embed the watermark in an image directory."),
        ("score", "Extract a cosine score from each image."),
        ("train", "Train the watermark modules on original images."),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
        command.add_argument("--vae", default=VAE_ID, help="VAE model ID or local Diffusers directory.")
        command.add_argument("--device", type=cuda_device, default="cuda",
                             help="CUDA device. Use cuda:N to select a GPU.")
        command.add_argument("--batch-size", type=positive_int, default=2)
        if name == "train":
            command.add_argument("--from-scratch", action="store_true")
            command.add_argument("--epochs", type=positive_int, help="Training epochs")
            command.add_argument("--lr-unet", type=positive_float, default=1e-5)
            command.add_argument("--lr-signature", type=positive_float, default=5e-6)
            command.add_argument("--seed", type=int, default=2026)

    verify = commands.add_parser("verify", help="Compare suspect and benign reference score files.")
    verify.add_argument("--suspect-scores", type=Path, required=True)
    verify.add_argument("--reference-scores", type=Path, required=True)
    verify.add_argument("--clean-scores", type=Path, help="Independent clean comparison pool for FPR.")
    verify.add_argument("--output", type=Path, help="Optional path for the JSON result.")
    verify.add_argument("--alpha", type=float, default=0.001)
    verify.add_argument("--queries", type=positive_int, help="Images per group in each query set.")
    verify.add_argument("--trials", type=positive_int, default=1)
    verify.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.command == "train" and args.epochs is None:
        args.epochs = 20 if args.from_scratch else 5
    return parser, args


def run(args):
    if args.command == "verify":
        from .verify import verify

        result = json.dumps(verify(args), indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(result + "\n", encoding="utf-8")
        print(result)
        return

    import torch

    if not torch.cuda.is_available():
        raise ValueError("This command requires a CUDA-enabled GPU and PyTorch build.")
    _, _, index = args.device.partition(":")
    if index and int(index) >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {args.device} is not available.")
    device = torch.device(args.device)
    if args.command == "train":
        from .train import train

        train(args, device)
        print(f"Saved watermark weights to {args.output}")
        return

    from .images import inject_directory, score_directory
    from .model import load_vae, load_weights

    model = load_weights(args.weights, device).eval()
    vae = load_vae(args.vae, device)
    action = inject_directory if args.command == "inject" else score_directory
    count = action(model, vae, args.input, args.output, args.batch_size, device)
    print(f"Processed {count} images. Output saved to {args.output}")


def main():
    parser, args = parse_args()
    try:
        run(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
