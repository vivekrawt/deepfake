import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


@dataclass
class ModelSpec:
	name: str
	model_id: str
	weight: float
	reported_accuracy: float
	source_url: str
	note: str


# five models
MODEL_COUNCIL: List[ModelSpec] = [
	ModelSpec(
		name="DIMA Deepfake vs Real",
		model_id="dima806/deepfake_vs_real_image_detection",
		weight=0.9927,
		reported_accuracy=0.9927,
		source_url="https://huggingface.co/dima806/deepfake_vs_real_image_detection",
		note="Very popular baseline for fake-vs-real image detection.",
	),
	ModelSpec(
		name="Ateeqq AI vs Human",
		model_id="Ateeqq/ai-vs-human-image-detector",
		weight=0.9923,
		reported_accuracy=0.9923,
		source_url="https://huggingface.co/Ateeqq/ai-vs-human-image-detector",
		note="SigLIP classifier trained on 120k images (AI + human).",
	),
	ModelSpec(
		name="Organika SDXL Detector",
		model_id="Organika/sdxl-detector",
		weight=0.9813,
		reported_accuracy=0.9813,
		source_url="https://huggingface.co/Organika/sdxl-detector",
		note="Strong on modern diffusion outputs; non-commercial license caveat.",
	),
	ModelSpec(
		name="DIMA AI vs Real",
		model_id="dima806/ai_vs_real_image_detection",
		weight=0.9825,
		reported_accuracy=0.9825,
		source_url="https://huggingface.co/dima806/ai_vs_real_image_detection",
		note="General AI-generated vs real image classifier.",
	),
	ModelSpec(
		name="NYUAD AI-Generated Detector",
		model_id="NYUAD-ComNets/NYUAD_AI-generated_images_detector",
		weight=0.973,
		reported_accuracy=0.9736,
		source_url="https://huggingface.co/NYUAD-ComNets/NYUAD_AI-generated_images_detector",
		note="Academic ViT detector with published citation details.",
	),
]


FAKE_HINTS = [
	"fake",
	"ai",
	"generated",
	"synth",
	"deepfake",
	"midjourney",
	"dalle",
	"stable_diffusion",
	"sdxl",
	"other_ai",
]

REAL_HINTS = ["real", "human", "hum", "authentic", "natural", "photo", "photograph"]


def _normalize_label(label: str) -> str:
	return label.lower().strip().replace("-", "_").replace(" ", "_")


def _to_fake_probability(probs: torch.Tensor, id2label: Dict[int, str]) -> float:
	fake_sum = 0.0
	real_sum = 0.0

	for idx, prob in enumerate(probs.tolist()):
		raw = id2label.get(idx, f"label_{idx}")
		label = _normalize_label(str(raw))

		if any(h in label for h in FAKE_HINTS):
			fake_sum += prob
		elif any(h in label for h in REAL_HINTS):
			real_sum += prob

	if fake_sum == 0.0 and real_sum == 0.0:
		if len(probs) == 2:
			return float(probs[1].item())
		return float(torch.max(probs).item())

	total = fake_sum + real_sum
	if total <= 1e-8:
		return 0.5

	return fake_sum / total


def _load_image(image_path: str) -> Image.Image:
	if not os.path.exists(image_path):
		raise FileNotFoundError(f"Image not found: {image_path}")
	return Image.open(image_path).convert("RGB")


def _predict_one(
	image: Image.Image,
	model_spec: ModelSpec,
	device: torch.device,
) -> Tuple[float, str]:
	processor = AutoImageProcessor.from_pretrained(model_spec.model_id)
	model = AutoModelForImageClassification.from_pretrained(model_spec.model_id).to(device)
	model.eval()

	inputs = processor(images=image, return_tensors="pt").to(device)
	with torch.no_grad():
		logits = model(**inputs).logits
		probs = torch.nn.functional.softmax(logits, dim=-1)[0].detach().cpu()

	id2label = {int(k): str(v) for k, v in model.config.id2label.items()} if model.config.id2label else {}
	fake_probability = _to_fake_probability(probs, id2label)
	top_idx = int(torch.argmax(probs).item())
	top_label = id2label.get(top_idx, f"label_{top_idx}")

	del model
	if torch.cuda.is_available():
		torch.cuda.empty_cache()

	return fake_probability, top_label


def run_council(image_path: str, threshold: float = 0.5) -> Dict:
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	image = _load_image(image_path)

	print(f"Using device: {device}")
	print(f"Running council on image: {image_path}\n")

	per_model = []
	weighted_sum = 0.0
	total_weight = 0.0

	for spec in MODEL_COUNCIL:
		try:
			print(f"Loading {spec.name} ({spec.model_id})")
			fake_prob, top_label = _predict_one(image, spec, device)
			weighted_sum += fake_prob * spec.weight
			total_weight += spec.weight

			per_model.append(
				{
					"name": spec.name,
					"model_id": spec.model_id,
					"weight": spec.weight,
					"reported_accuracy": spec.reported_accuracy,
					"fake_probability": fake_prob,
					"real_probability": 1.0 - fake_prob,
					"top_label": top_label,
					"status": "ok",
					"source_url": spec.source_url,
					"note": spec.note,
				}
			)
		except Exception as exc:
			per_model.append(
				{
					"name": spec.name,
					"model_id": spec.model_id,
					"weight": spec.weight,
					"reported_accuracy": spec.reported_accuracy,
					"status": "failed",
					"error": str(exc),
					"source_url": spec.source_url,
					"note": spec.note,
				}
			)

	if total_weight <= 1e-8:
		raise RuntimeError("All models failed. No ensemble prediction can be produced.")

	ensemble_fake_probability = weighted_sum / total_weight
	ensemble_real_probability = 1.0 - ensemble_fake_probability
	verdict = "AI_GENERATED_OR_FAKE" if ensemble_fake_probability >= threshold else "REAL_OR_HUMAN_CAPTURED"
	confidence = abs(ensemble_fake_probability - 0.5) * 2.0

	return {
		"image_path": image_path,
		"device": str(device),
		"threshold": threshold,
		"models_total": len(MODEL_COUNCIL),
		"models_successful": sum(1 for row in per_model if row.get("status") == "ok"),
		"models_failed": sum(1 for row in per_model if row.get("status") == "failed"),
		"ensemble": {
			"verdict": verdict,
			"fake_probability": ensemble_fake_probability,
			"real_probability": ensemble_real_probability,
			"confidence": confidence,
		},
		"per_model": per_model,
	}


def _format_report(result: Dict) -> str:
	lines = []
	lines.append("=" * 68)
	lines.append("Multi-Model AI Image Detector (Weighted Agent Council)")
	lines.append("=" * 68)
	lines.append(f"Image: {result['image_path']}")
	lines.append(f"Device: {result['device']}")
	lines.append(
		f"Models: {result['models_successful']}/{result['models_total']} successful, "
		f"{result['models_failed']} failed"
	)
	lines.append("-" * 68)

	ensemble = result["ensemble"]
	lines.append(f"Final Verdict: {ensemble['verdict']}")
	lines.append(f"Fake Probability: {ensemble['fake_probability'] * 100:.2f}%")
	lines.append(f"Real Probability: {ensemble['real_probability'] * 100:.2f}%")
	lines.append(f"Confidence: {ensemble['confidence'] * 100:.2f}%")
	lines.append("-" * 68)

	for row in result["per_model"]:
		if row["status"] == "ok":
			lines.append(
				f"[OK] {row['name']}: fake={row['fake_probability']:.4f}, "
				f"real={row['real_probability']:.4f}, weight={row['weight']:.4f}, "
				f"top_label={row['top_label']}"
			)
		else:
			lines.append(f"[FAILED] {row['name']}: {row.get('error', 'unknown error')}")

	lines.append("=" * 68)
	return "\n".join(lines)


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Weighted council of 5 open-source pretrained models for AI-generated vs real image detection"
	)
	parser.add_argument("image", nargs="?", default="", help="Path to the input image")
	parser.add_argument("--threshold", type=float, default=0.5, help="Fake probability threshold (default: 0.5)")
	parser.add_argument(
		"--json-out",
		type=str,
		default="",
		help="Optional path to save raw JSON output",
	)

	args = parser.parse_args()
	image_path = args.image.strip('"').strip("'")
	if not image_path:
		user_input = input("Enter the full path to the image you want to test: ")
		image_path = user_input.strip().strip('"').strip("'")

	if not image_path:
		raise ValueError("No image path provided.")

	result = run_council(image_path=image_path, threshold=args.threshold)
	print(_format_report(result))

	if args.json_out:
		with open(args.json_out, "w", encoding="utf-8") as fp:
			json.dump(result, fp, indent=2)
		print(f"Saved JSON report to: {args.json_out}")


if __name__ == "__main__":
	main()
