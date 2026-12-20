import pytest
import torch

from fashionrec.models import ConvAutoencoder


@pytest.mark.parametrize("size", [32, 64])
@pytest.mark.parametrize("upsample", ["nearest", "transpose"])
@pytest.mark.parametrize("gate", [True, False])
def test_reconstruction_has_input_shape_and_range(size, upsample, gate):
    model = ConvAutoencoder(
        image_size=size, base_channels=8, latent_dim=24, use_latent_gate=gate, upsample=upsample
    )
    x = torch.rand(3, 3, size, size)
    recon, z = model(x)
    assert recon.shape == x.shape
    assert z.shape == (3, 24)
    assert recon.min() >= 0 and recon.max() <= 1  # sigmoid output, like the [0,1] input


def test_embeddings_are_unit_length_and_deterministic_in_eval():
    model = ConvAutoencoder(image_size=32, base_channels=8, latent_dim=16).eval()
    x = torch.rand(5, 3, 32, 32)
    e1, e2 = model.embed(x), model.embed(x)
    torch.testing.assert_close(e1.norm(dim=1), torch.ones(5))
    torch.testing.assert_close(e1, e2)


def test_every_parameter_receives_gradient():
    """v1 defined metadata/fusion networks that were never trained; make sure nothing is dead now."""
    model = ConvAutoencoder(image_size=32, base_channels=8, latent_dim=16)
    x = torch.rand(4, 3, 32, 32)
    recon, _ = model(x)
    torch.nn.functional.mse_loss(recon, x).backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or p.grad.abs().sum() == 0]
    assert dead == []


def test_a_few_steps_reduce_loss():
    torch.manual_seed(0)
    model = ConvAutoencoder(image_size=32, base_channels=8, latent_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    x = torch.rand(16, 3, 32, 32)
    losses = []
    for _ in range(25):
        recon, _ = model(x)
        loss = torch.nn.functional.mse_loss(recon, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_rejects_bad_image_size():
    with pytest.raises(ValueError):
        ConvAutoencoder(image_size=60)


def test_pretrained_encoder_pipeline_without_downloading_weights():
    """Same code path as the ResNet-50 baseline, but random weights so no download is needed."""
    from fashionrec.models import PretrainedEncoder

    enc = PretrainedEncoder("resnet18", image_size=64, weights=None)
    x = torch.rand(2, 3, 40, 40)  # any input size is resized inside
    emb = enc.embed(x)
    assert emb.shape == (2, 512)
    torch.testing.assert_close(emb.norm(dim=1), torch.ones(2))
