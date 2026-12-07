"""Build or load the four-channel HyperDet detector."""

import argparse
from pathlib import Path

import torch
import yaml


MODEL_CFG = Path(__file__).with_name("HyperDet.yaml")


def load_hyperdet(weights=None, *, scale=None, num_classes=None):
    """Return a freshly initialized detector or a strict copy of released weights."""
    from ultralytics.nn.tasks import DetectionModel

    settings = yaml.safe_load(MODEL_CFG.read_text(encoding="utf-8"))
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True) if weights else None
    if checkpoint is not None:
        if scale is not None and scale != checkpoint["scale"]:
            raise ValueError(f"Checkpoint scale is {checkpoint['scale']!r}, received {scale!r}")
        if num_classes is not None and num_classes != len(checkpoint["class_names"]):
            raise ValueError("The requested class count differs from the checkpoint")
        settings["scale"] = checkpoint["scale"]
        settings["nc"] = len(checkpoint["class_names"])
    else:
        if scale is not None:
            settings["scale"] = scale
        if num_classes is not None:
            settings["nc"] = num_classes
    model = DetectionModel(settings, ch=4, verbose=False)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.names = dict(enumerate(checkpoint["class_names"]))
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description="Evaluate HyperDet or run a synthetic forward pass.")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--scale", choices=("n","s","m","l","x"))
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--data", type=Path, help="Evaluate on the paired dataset in this YAML")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.size < 32 or args.size % 32:
        parser.error("--size must be a positive multiple of 32")
    torch.set_num_threads(2)
    model = load_hyperdet(args.weights, scale=args.scale)
    if args.data:
        if args.weights is None:
            parser.error("--data requires --weights")
        from ultralytics.models.yolo.detect import DetectionValidator

        evaluator = DetectionValidator(args=dict(data=str(args.data), split=args.split, imgsz=args.size,
                                                  device=args.device, task="detect", mode="val",
                                                  use_simotm="RGBT", channels=4,
                                                  pairs_rgb_ir=["visible", "infrared"], plots=False))
        model.args = {}
        evaluator(model=model)
        return
    device = torch.device(f"cuda:{args.device}" if args.device.isdecimal() else args.device)
    model.to(device)
    with torch.inference_mode():
        predictions, _ = model(torch.zeros(1, 4, args.size, args.size, device=device))
    if not torch.isfinite(predictions).all():
        raise RuntimeError("HyperDet returned non-finite predictions")
    print(f"strides={model.stride.tolist()} prediction_shape={tuple(predictions.shape)}")


if __name__ == "__main__":
    main()
