import torch

from glassbox.model import GlassBoxNet


def _setup():
    torch.manual_seed(0)
    return GlassBoxNet(), torch.randn(4, 784)


def test_output_shapes():
    model, x = _setup()
    a = model.activations(x)
    assert a["h1"].shape == (4, 128)
    assert a["h2"].shape == (4, 64)
    assert a["logits"].shape == (4, 10)
    assert a["probs"].shape == (4, 10)
    assert model(x).shape == (4, 10)


def test_hidden_layers_nonnegative():
    model, x = _setup()
    a = model.activations(x)
    assert (a["h1"] >= 0).all()
    assert (a["h2"] >= 0).all()


def test_probs_sum_to_one():
    model, x = _setup()
    a = model.activations(x)
    assert torch.allclose(a["probs"].sum(1), torch.ones(4), atol=1e-6)


def test_forward_matches_activations():
    model, x = _setup()
    assert torch.equal(model(x), model.activations(x)["logits"])
