import inspect
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
for p in (BACKEND_DIR, BASE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from mangrove_core import MangroveProNet


class MangroveOnnxWrapper(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor):
        return self.net(x, labels=None)


def to_np(x, dtype):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy().astype(dtype)
    return np.asarray(x, dtype=dtype)


def main():
    models_dir = os.path.join(BASE_DIR, "models")
    bundle_path = os.path.join(models_dir, "mangrove_pro_bundle.pt")
    fp32_path = os.path.join(models_dir, "mangrove_pro_fp32_tmp.onnx")
    int8_path = os.path.join(models_dir, "mangrove_pro_int8.onnx")
    meta_path = os.path.join(models_dir, "mangrove_pro_meta.npz")

    if not os.path.exists(bundle_path):
        raise FileNotFoundError(f"File tidak ditemukan: {bundle_path}")

    print("1/4 Memuat bundel PyTorch dan mengekspor ke ONNX FP32...")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    img_size = int(bundle["img_size"])

    model = MangroveProNet(
        num_classes=len(bundle["class_names"]),
        embed_dim=int(bundle["embed_dim"]),
        pretrained=False,
    )
    model.load_state_dict(bundle["model_state"])
    model.eval()

    wrapper = MangroveOnnxWrapper(model).eval()
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits", "cosine", "emb_norm", "ood_logit"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
            "cosine": {0: "batch"},
            "emb_norm": {0: "batch"},
            "ood_logit": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        pt_logits, pt_cos, pt_emb, pt_ood = wrapper(dummy_input)
        torch.onnx.export(wrapper, dummy_input, fp32_path, **export_kwargs)

    print("2/4 Mengompresi model ke INT8 (agar aman di RAM 512 MB Render)...")
    try:
        quantize_dynamic(
            model_input=fp32_path,
            model_output=int8_path,
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QUInt8,
        )
    finally:
        if os.path.exists(fp32_path):
            os.remove(fp32_path)

    print("3/4 Menyimpan data referensi & ambang batas OOD ke mangrove_pro_meta.npz...")
    config = {
        "class_names": list(bundle["class_names"]),
        "img_size": img_size,
        "has_ood_gate": bool(bundle["has_ood_gate"]),
        "thresholds": {k: float(v) for k, v in bundle["thresholds"].items()},
        "dataset_sha_map": {str(k): int(v) for k, v in bundle["dataset_sha_map"].items()},
    }
    np.savez_compressed(
        meta_path,
        config_json=np.array(json.dumps(config)),
        dataset_embs=to_np(bundle["dataset_embs"], np.float32),
        dataset_labels=to_np(bundle["dataset_labels"], np.int64),
        dataset_phashes=to_np(bundle["dataset_phashes"], np.uint8),
        dataset_dhashes=to_np(bundle["dataset_dhashes"], np.uint8),
        maha_means=to_np(bundle["maha_means"], np.float32),
        maha_precision=to_np(bundle["maha_precision"], np.float32),
    )

    print("4/4 Memverifikasi kesesuaian hasil ONNX vs PyTorch...")
    sess = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy_input.numpy()})
    ort_emb = ort_out[2][0]
    pt_emb_np = pt_emb.numpy()[0]
    cos_sim = float(
        np.dot(pt_emb_np, ort_emb)
        / (np.linalg.norm(pt_emb_np) * np.linalg.norm(ort_emb) + 1e-8)
    )

    int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
    meta_mb = os.path.getsize(meta_path) / (1024 * 1024)

    print("\n=== KONVERSI BERHASIL ===")
    print(f"File model ONNX  : models/mangrove_pro_int8.onnx ({int8_mb:.2f} MB)")
    print(f"File metadata    : models/mangrove_pro_meta.npz  ({meta_mb:.2f} MB)")
    print(f"Kemiripan output : {cos_sim * 100:.2f}%")


if __name__ == "__main__":
    main()