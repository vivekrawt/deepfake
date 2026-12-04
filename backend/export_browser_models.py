from pathlib import Path
import argparse

import onnx
import torch
from transformers import AutoConfig, AutoModelForImageClassification


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "frontend" / "public" / "models"
MODEL_SPECS = {
    "swin": {
        "model_id": "umm-maybe/AI-image-detector",
        "weights": ROOT / "pytorch_model.bin",
        "output": "swin-ai-image-detector.onnx",
        "image_size": 224,
    },
}


class LogitsOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).logits


def export_model(name: str) -> None:
    spec = MODEL_SPECS[name]
    weights_path = spec["weights"]
    if not weights_path.is_file() or weights_path.stat().st_size < 1024 * 1024:
        raise FileNotFoundError(
            f"Model weights are missing or still a Git LFS pointer: {weights_path}. "
            "Run `git lfs pull` from the repository root."
        )

    try:
        config = AutoConfig.from_pretrained(spec["model_id"], local_files_only=True)
    except OSError as error:
        raise RuntimeError(
            f"The local Hugging Face config for {spec['model_id']} is not cached. "
            "The exporter does not access the network; cache this model config first."
        ) from error

    model = AutoModelForImageClassification.from_config(config)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    wrapped_model = LogitsOnly(model)

    wrapped_model.eval()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / spec["output"]
    sample = torch.zeros(
        (1, 3, spec["image_size"], spec["image_size"]),
        dtype=torch.float32,
    )
    torch.onnx.export(
        wrapped_model,
        sample,
        str(output_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(str(output_path))
    print(f"Exported {name}: {output_path} ({output_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export the local AI-image detectors for browser inference."
    )
    parser.add_argument(
        "--model",
        choices=["all", *MODEL_SPECS],
        default="all",
        help="Export all configured models or one model at a time.",
    )
    args = parser.parse_args()

    torch.set_num_threads(1)
    model_names = MODEL_SPECS if args.model == "all" else [args.model]
    for name in model_names:
        export_model(name)


if __name__ == "__main__":
    main()
