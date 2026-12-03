import json

import torch

from glassbox.export import (
    read_snapshot,
    write_fixtures,
    write_manifest,
    write_prepare_fixtures,
    write_snapshot,
)
from glassbox.model import GlassBoxNet
from glassbox.train import Snapshot


def test_snapshot_round_trip(tmp_path):
    torch.manual_seed(1)
    state = GlassBoxNet().state_dict()
    path = tmp_path / "snap.bin"
    write_snapshot(state, path)
    assert path.stat().st_size == 4 * 109_386
    back = read_snapshot(path)
    assert list(back) == list(state)
    for name in state:
        assert torch.equal(back[name], state[name])


def test_manifest_shape(tmp_path):
    state = GlassBoxNet().state_dict()
    snaps = [Snapshot(0, state, 0.1, 0.2, 0.3), Snapshot(50, state, 0.9, 0.8, 0.7)]
    write_manifest(snaps, tmp_path)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert [l["name"] for l in m["layers"]] == ["fc1", "fc2", "fc3"]
    assert m["layers"][0] == {"name": "fc1", "in": 784, "out": 128}
    assert m["mean"] == 0.1307 and m["std"] == 0.3081
    assert m["threshold"] == 0.8
    assert len(m["snapshots"]) == 2
    for s in m["snapshots"]:
        assert set(s) == {"step", "file", "digit_accuracy", "threshold", "junk_caught"}
    assert m["snapshots"][1]["file"] == "snap_00050.bin"
    assert (tmp_path / "snap_00050.bin").exists()


def test_fixtures(tmp_path):
    torch.manual_seed(2)
    model = GlassBoxNet()
    pixels = torch.rand(4, 784)
    write_fixtures(model, pixels, torch.tensor([3, 5, -1, -1]), tmp_path)
    items = json.loads((tmp_path / "fixtures.json").read_text())
    assert len(items) == 4
    assert set(items[0]) == {"pixels", "input", "h1", "h2", "logits", "probs", "label"}
    assert items[2]["label"] == -1
    assert len(items[0]["pixels"]) == 784 and len(items[0]["h1"]) == 128
    assert abs(sum(items[0]["probs"]) - 1) < 1e-5


def test_prepare_fixtures(tmp_path):
    from glassbox.prepare import mnist_prepare

    path = tmp_path / "prepare_fixtures.json"
    write_prepare_fixtures(path)
    cases = json.loads(path.read_text())
    assert len(cases) == 5
    assert cases[0]["expected"] is None
    for c in cases[1:]:
        assert len(c["ink"]) == c["height"] * c["width"]
        want = mnist_prepare(torch.tensor(c["ink"]).reshape(c["height"], c["width"]))
        assert torch.allclose(torch.tensor(c["expected"]), want, atol=1e-6)
