import pytest
torch = pytest.importorskip("torch")
from pulsedb_afe.models.resnet18_architecture import PulseDBResNet1D


def _count(model):
    return sum(p.numel() for p in model.parameters())


def test_forward_shape():
    m = PulseDBResNet1D(in_channels=1, num_outputs=1).eval()
    with torch.inference_mode():
        assert m(torch.randn(4, 1, 1250)).shape == (4, 1)


def test_param_count_is_1d_resnet18():
    # Hand count: 1-D ResNet18 with k=3 convs, 7-tap stem, 1x1 downsample, fc 512->1  =  3,844,417.
    # (11.17 M is the 2-D ResNet18 figure and must NOT be used for this network.)
    n = _count(PulseDBResNet1D(in_channels=1, num_outputs=1))
    assert n == 3_844_417, f"unexpected param count: {n}"
