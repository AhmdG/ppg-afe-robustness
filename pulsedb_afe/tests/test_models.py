import numpy as np
import pytest
torch = pytest.importorskip("torch")
from pulsedb_afe.models.resnet18_architecture import PulseDBResNet1D
from pulsedb_afe.models.checkpoint_loader import load_frozen, sha256
from pulsedb_afe.models.predict import predict
from pulsedb_afe.models.runtime import configure_runtime

CPU = torch.device("cpu")


@pytest.fixture()
def ckpt(tmp_path):
    torch.manual_seed(0)
    m = PulseDBResNet1D(in_channels=1, num_outputs=1)
    p = tmp_path / "m.pt"
    torch.save({"input_channels": 1, "state_dict": m.state_dict()}, p)
    return p


def test_load_frozen_is_eval_and_frozen(ckpt):
    m = load_frozen("SBP", ckpt, CPU)
    assert not m.training and all(not p.requires_grad for p in m.parameters())


def test_fingerprint_deterministic(ckpt):
    assert sha256(ckpt) == sha256(ckpt)


def test_bad_schema_rejected(tmp_path):
    for payload in ({"input_channels": 2, "state_dict": {}}, {"input_channels": 1}):
        p = tmp_path / "bad.pt"; torch.save(payload, p)
        with pytest.raises(ValueError):
            load_frozen("SBP", p, CPU)
    with pytest.raises(ValueError):
        load_frozen("MAP", p, CPU)


def test_strict_key_mismatch_raises(tmp_path):
    sd = PulseDBResNet1D(in_channels=1, num_outputs=1).state_dict(); sd.pop(next(iter(sd)))
    p = tmp_path / "k.pt"; torch.save({"input_channels": 1, "state_dict": sd}, p)
    with pytest.raises(RuntimeError):
        load_frozen("SBP", p, CPU)


def test_predict_shape_batching_determinism_and_eval_guard(ckpt):
    m = load_frozen("DBP", ckpt, CPU)
    x = np.random.default_rng(0).random((70, 1250))
    a = predict(m, x, 64, CPU); b = predict(m, x, 16, CPU)
    assert a.shape == (70,) and np.allclose(a, b, atol=1e-5)
    assert np.array_equal(a, predict(m, x, 64, CPU))
    with pytest.raises(ValueError):
        predict(m, x[:, :100], 64, CPU)
    m.train()
    with pytest.raises(RuntimeError):
        predict(m, x, 64, CPU)


def test_configure_runtime_disables_tf32():
    configure_runtime(1, 1)
    assert torch.backends.cudnn.allow_tf32 is False and torch.backends.cuda.matmul.allow_tf32 is False
