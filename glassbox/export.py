"""Write the files the web page loads: weights, manifest and test fixtures."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from glassbox.constants import MEAN, STD
from glassbox.data import normalise
from glassbox.model import GlassBoxNet
from glassbox.prepare import mnist_prepare

LAYERS = [("fc1", 784, 128), ("fc2", 128, 64), ("fc3", 64, 10)]
ORDER = ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "fc3.weight", "fc3.bias"]


def write_snapshot(state: dict[str, Tensor], path: Path) -> None:
    """Raw little-endian float32, tensors in ORDER, each row-major ([out][in] for weights)."""
    parts = [state[k].detach().cpu().numpy().astype("<f4").tobytes() for k in ORDER]
    Path(path).write_bytes(b"".join(parts))


def read_snapshot(path: Path) -> dict[str, Tensor]:
    flat = np.fromfile(path, dtype="<f4")
    template = GlassBoxNet().state_dict()
    out, pos = {}, 0
    for k in ORDER:
        n = template[k].numel()
        out[k] = torch.from_numpy(flat[pos:pos + n].copy()).reshape(template[k].shape)
        pos += n
    return out


def write_manifest(snapshots, out_dir: Path) -> None:
    """Write every snapshot's weights plus manifest.json. `threshold` is the final snapshot's."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for s in snapshots:
        name = f"snap_{s.step:05d}.bin"
        write_snapshot(s.state, out_dir / name)
        entries.append({
            "step": s.step,
            "file": name,
            "digit_accuracy": s.digit_accuracy,
            "threshold": s.threshold,
            "junk_caught": s.junk_caught,
        })
    manifest = {
        "layers": [{"name": n, "in": i, "out": o} for n, i, o in LAYERS],
        "mean": MEAN,
        "std": STD,
        "threshold": snapshots[-1].threshold,
        "snapshots": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def _floats(t: Tensor) -> list[float]:
    """Shortest text that round-trips float32, kept as a float."""
    return [float(str(np.float32(v))) for v in t.reshape(-1).tolist()]


@torch.no_grad()
def write_fixtures(model: GlassBoxNet, pixels: Tensor, labels: Tensor, out_dir: Path) -> None:
    """Inputs with the network's exact outputs, so the browser can check its own maths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x = normalise(pixels)
    acts = model.activations(x)
    items = []
    for i in range(len(pixels)):
        items.append({
            "pixels": _floats(pixels[i]),
            "input": _floats(x[i]),
            "h1": _floats(acts["h1"][i]),
            "h2": _floats(acts["h2"][i]),
            "logits": _floats(acts["logits"][i]),
            "probs": _floats(acts["probs"][i]),
            "label": int(labels[i]),
        })
    (out_dir / "fixtures.json").write_text(json.dumps(items))


def _prepare_cases() -> list[tuple[str, Tensor]]:
    blank = torch.zeros(56, 56)
    stroke = torch.zeros(84, 84)
    for t in range(30):  # diagonal stroke, off centre, soft edges
        r, c = 8 + t, 50 + t // 2
        stroke[r, c:c + 4] = 1.0
        stroke[r, c + 4] = 0.4
    bar = torch.zeros(84, 84)
    bar[5:80, 40:44] = 1.0
    wide = torch.zeros(56, 56)  # 37 x 11 crop: 20/37 is not a whole ratio
    wide[20:31, 9:46] = torch.linspace(0.3, 1.0, 37)
    half = torch.zeros(56, 56)  # centre of mass lands exactly on x.5 before rounding
    half[10:30, 10:29] = 1.0
    return [
        ("blank", blank),
        ("off-centre stroke", stroke),
        ("tall thin bar", bar),
        ("wide shape, non-integer resize", wide),
        ("half-pixel shift", half),
    ]


def write_prepare_fixtures(out_path: Path) -> None:
    """Inputs and expected outputs of mnist_prepare, for the browser's copy to match."""
    cases = []
    for name, img in _prepare_cases():
        prepared = mnist_prepare(img)
        cases.append({
            "name": name,
            "height": img.shape[0],
            "width": img.shape[1],
            "ink": _floats(img),
            "expected": None if prepared is None else _floats(prepared),
        })
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cases))
