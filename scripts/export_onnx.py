"""Convert the trained PyTorch checkpoints (.pth) to ONNX and check they match.

Usage:
    pip install torch segmentation-models-pytorch onnx onnxruntime
    python scripts/export_onnx.py --b3 best_efficientnet-b3.pth --b4 best_efficientnet-b4.pth
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch


def export(name: str, ckpt: str, out_dir: Path) -> None:
    model = smp.Unet(encoder_name=f"efficientnet-{name}", encoder_weights=None, in_channels=3, classes=4)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    out = out_dir / f"unet_{name}.onnx"
    torch.onnx.export(model, torch.randn(1, 3, 128, 800), out, input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)

    x = torch.randn(2, 3, 128, 800)
    with torch.no_grad():
        ref = torch.sigmoid(model(x)).numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = 1 / (1 + np.exp(-sess.run(None, {"image": x.numpy()})[0]))
    print(f"{out}: max probability difference vs PyTorch = {np.abs(ref - got).max():.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--b3", required=True)
    ap.add_argument("--b4", required=True)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    export("b3", args.b3, out_dir)
    export("b4", args.b4, out_dir)
