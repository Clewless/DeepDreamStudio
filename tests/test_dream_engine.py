"""Numerical regression checks using a deterministic, download-free model."""

import math
import random
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from app import deepdream as cli
from app import dream_engine
from app.media_io import tensor_to_np
from app.protocol import EV_ITERATION, EV_OCTAVE, EV_PREVIEW, parse_event


class NumericalModel(nn.Module):
    """Fixed spatial features and classifier, independent of model weights/RNG."""

    def __init__(self) -> None:
        super().__init__()
        conv = nn.Conv2d(3, 2, 3, padding=1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            conv.weight.copy_(
                torch.linspace(-0.2, 0.3, 54, dtype=torch.float64).reshape(2, 3, 3, 3)
            )
        self.features = nn.Sequential(conv, nn.Tanh())
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.features(x).mean(dim=(2, 3)))


def numerical_input() -> torch.Tensor:
    return torch.linspace(-0.7, 0.9, 3 * 48 * 64, dtype=torch.float64).reshape(1, 3, 48, 64)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chunked_guide_loss_and_gradients_match_dense(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype
) -> None:
    monkeypatch.setattr(dream_engine, "GUIDE_MATCH_BLOCK_SIZE", 4)
    generator = torch.Generator().manual_seed(318)
    acts = {
        "first": torch.randn(1, 3, 3, 5, generator=generator, dtype=dtype, requires_grad=True),
        "second": torch.randn(1, 2, 2, 3, generator=generator, dtype=dtype, requires_grad=True),
    }
    guides = {
        name: torch.randn(a.shape[1], 11, generator=generator, dtype=dtype, requires_grad=True)
        for name, a in acts.items()
    }
    expected = torch.zeros((), dtype=dtype)
    for name, a in acts.items():
        features = a[0].flatten(1)
        normalized = features / (features.norm(dim=0, keepdim=True) + 1e-7)
        expected = expected + (normalized.t() @ guides[name]).max(dim=1).values.sum()
    inputs = [*acts.values(), *guides.values()]
    expected_grads = torch.autograd.grad(expected, inputs)
    actual = dream_engine.activation_loss(acts, guides)
    actual_grads = torch.autograd.grad(actual, inputs)
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_chunked_guide_matching_keeps_first_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dream_engine, "GUIDE_MATCH_BLOCK_SIZE", 2)
    features = torch.tensor([[1.0], [0.0]], requires_grad=True)
    # Equal scores but distinct gradients, including a tie across block boundaries.
    guide = torch.tensor([[1.0, 0.0, 1.0], [2.0, 0.0, 9.0]], requires_grad=True)
    expected = (features.t() @ guide).max(dim=1).values.sum()
    expected_grads = torch.autograd.grad(expected, (features, guide))
    actual = dream_engine._guide_match_loss(features, guide)
    actual_grads = torch.autograd.grad(actual, (features, guide))
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_chunked_guide_matching_rejects_nonfinite_guide_features() -> None:
    features = torch.tensor([[1.0], [0.0]], requires_grad=True)
    # NaN never wins the strict `>` winner comparison. Without the finiteness
    # check, this query would silently fall back to guide column 0.
    guide = torch.tensor([[1.0, float("nan")], [0.0, 0.0]])
    with pytest.raises(ValueError, match="Guide features must contain only finite values"):
        dream_engine._guide_match_loss(features, guide)


def test_guide_matching_bounds_matrices_without_autograd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dream_engine, "GUIDE_MATCH_BLOCK_SIZE", 4)
    original_mm = torch.mm
    shapes = []

    def checked_mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        result = original_mm(left, right)
        shapes.append(tuple(result.shape))
        assert result.shape[0] <= 4 and result.shape[1] <= 4
        return result

    monkeypatch.setattr(torch, "mm", checked_mm)
    features = torch.randn(3, 9, requires_grad=True)
    guide = torch.randn(3, 11)
    dream_engine._guide_match_loss(features, guide).backward()
    assert len(shapes) == 9
    assert shapes[-1] == (1, 3)
    assert features.grad is not None


@pytest.mark.parametrize("adapter", [False, True], ids=["core", "cli-adapter"])
def test_guided_deepdream_validates_features_once_per_run(
    monkeypatch: pytest.MonkeyPatch, adapter: bool
) -> None:
    original_validate = dream_engine._validate_guide_features
    validation_calls = 0

    def counted_validate(
        guide_features: dream_engine.GuideFeatures | None, layers: Collection[str]
    ) -> None:
        nonlocal validation_calls
        validation_calls += 1
        original_validate(guide_features, layers)

    monkeypatch.setattr(dream_engine, "_validate_guide_features", counted_validate)
    run = cli.deepdream if adapter else dream_engine.deepdream
    run(
        NumericalModel(),
        "vgg16",
        numerical_input(),
        ["features.0"],
        2,
        0.025,
        1.4,
        1,
        0,
        "cpu",
        guide_features={
            "features.0": torch.linspace(-0.5, 0.8, 14, dtype=torch.float64).reshape(2, 7)
        },
    )
    assert validation_calls == 1


@pytest.fixture(autouse=True)
def preserve_random_streams() -> Iterator[None]:
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    yield
    random.setstate(python_state)
    torch.set_rng_state(torch_state)


# Captured BEFORE extraction from the previous CLI engine with this fixed model,
# float64 input, seed=731, two octaves, two iterations, and jitter=3. These values
# are an independent regression oracle, not recomputed by the implementation.
BASELINES = {
    "layer": (
        [
            -0.7093822562932369,
            -0.583118211251976,
            -0.38068317806161106,
            -0.17627615796258148,
            -0.13614078694139808,
            0.08561917716074066,
            0.30812204346849326,
            0.4966512106889583,
            0.5278587551028857,
            0.7684029787100793,
            1.0088214231491572,
            1.0505142009662611,
        ],
        1742.570690217563,
        3017.610687630292,
    ),
    "guide": (
        [
            -0.5461649382342492,
            -0.3620389682188407,
            -0.33324428137330603,
            -0.2646022993682785,
            0.15138008739078174,
            0.1553296167242404,
            0.20079366219629102,
            0.30851023956927864,
            0.6746800424279693,
            0.6699078886910436,
            0.7581720839959516,
            0.9373240551787834,
        ],
        1826.8872949286663,
        2103.5072498620398,
    ),
    "class": (
        [
            -0.6272034473876203,
            -0.4753514169099313,
            -0.37333418976795113,
            -0.25199613664534676,
            0.11841731607060368,
            0.14862354770594655,
            0.22093786851681146,
            0.3428715088153489,
            0.7399302157381666,
            0.7457425575049613,
            0.8033075421928118,
            1.0044624928460466,
        ],
        1843.4226623787533,
        2528.9449897172917,
    ),
    "combined": (
        [
            -0.6648315146728733,
            -0.5212369015876921,
            -0.380213249899202,
            -0.21829067775017444,
            0.025897118040587974,
            0.12248557791818017,
            0.2586909920139915,
            0.41656575965049836,
            0.6719780506382589,
            0.7562654901163426,
            0.898496311358814,
            1.0322904505214596,
        ],
        1843.307261441574,
        2744.5235870555116,
    ),
}


@pytest.mark.parametrize("mode", BASELINES)
@pytest.mark.parametrize("adapter", [False, True], ids=["core", "cli-adapter"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
        ),
    ],
)
def test_seeded_multioctave_results_match_pre_extraction_baseline(
    mode: str, adapter: bool, device: str
) -> None:
    model = NumericalModel().to(device)
    img = numerical_input().requires_grad_(True)
    original = img.detach().clone()
    guide = (
        {
            "features.0": torch.linspace(-0.5, 0.8, 14, dtype=torch.float64, device=device).reshape(
                2, 7
            )
        }
        if mode == "guide"
        else None
    )
    targets = [] if mode == "class" else ["features.0"]
    target_class = 1 if mode in ("class", "combined") else None
    random.seed(731)
    run = cli.deepdream if adapter else dream_engine.deepdream
    out = run(
        model,
        "vgg16",
        img,
        targets,
        2,
        0.025,
        1.4,
        2,
        3,
        device,
        guide_features=guide,
        target_class=target_class,
    )
    samples, total, square_total = BASELINES[mode]
    flat = out.flatten()
    actual_samples = flat[torch.linspace(0, flat.numel() - 1, 12).long()]
    torch.testing.assert_close(
        actual_samples,
        torch.tensor(samples, dtype=torch.float64, device=device),
        rtol=1e-8,
        atol=1e-9,
    )
    assert out.sum().item() == pytest.approx(total, rel=1e-8, abs=1e-8)
    assert out.square().sum().item() == pytest.approx(square_total, rel=1e-8, abs=1e-8)
    assert random.randint(-1000, 1000) == -94
    torch.testing.assert_close(img.detach(), original, rtol=0, atol=0)
    assert img.grad is None
    assert not out.requires_grad
    assert out.device.type == device
    assert tuple(out.shape) == tuple(img.shape)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(not module._forward_hooks for module in model.modules())


def test_ascent_matches_analytic_identity_gradient_with_jitter() -> None:
    model = nn.Module()
    model.features = nn.Sequential(nn.Identity())
    img = numerical_input()
    # For 0.5*sum(x**2), the derivative is exactly x. Spatial rolls preserve
    # its mean magnitude, and undoing the roll must recover this same update.
    expected = img + 0.025 * img / (img.abs().mean() + 1e-8)
    out, loss = dream_engine.gradient_ascent(model, "vgg16", img, ["features.0"], 0.025, 3)
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
    assert loss == pytest.approx(0.5 * img.square().sum().item(), rel=1e-12)


def test_octaves_carry_detail_and_observers_run_in_order(
    capsys: pytest.CaptureFixture[str],
) -> None:
    img = numerical_input()
    events: list[tuple[str, int, int]] = []
    callbacks = dream_engine.DreamCallbacks(
        start=lambda: events.append(("start", 0, 0)),
        octave=lambda index, total, current: events.append(("octave", index, total)),
        iteration=lambda octave, index, total, current, loss: events.append(
            ("iteration", octave, index)
        ),
        octave_end=lambda current: events.append(("end", current.shape[2], current.shape[3])),
    )
    out = dream_engine.deepdream(
        None,
        "vgg16",
        img,
        ["features.0"],
        2,
        0.025,
        1.4,
        2,
        0,
        "cpu",
        callbacks=callbacks,
        step=lambda current: (current + 0.125, 0.0),
    )
    torch.testing.assert_close(out, img + 0.5, rtol=1e-12, atol=1e-12)
    assert events == [
        ("start", 0, 0),
        ("octave", 1, 2),
        ("iteration", 1, 1),
        ("iteration", 1, 2),
        ("end", 34, 46),
        ("octave", 2, 2),
        ("iteration", 2, 1),
        ("iteration", 2, 2),
        ("end", 48, 64),
    ]
    assert capsys.readouterr().out == ""


def test_validation_precedes_start_observer() -> None:
    started: list[bool] = []
    with pytest.raises(ValueError, match="octave_scale must be >"):
        dream_engine.deepdream(
            None,
            "vgg16",
            numerical_input(),
            ["features.0"],
            2,
            0.025,
            1.0,
            2,
            0,
            "cpu",
            callbacks=dream_engine.DreamCallbacks(start=lambda: started.append(True)),
        )
    assert not started


def test_cli_progress_and_frame_output_follow_engine_callbacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frames = tmp_path / "frames"
    preview = tmp_path / "preview.png"
    random.seed(731)
    out = cli.deepdream(
        NumericalModel(),
        "vgg16",
        numerical_input(),
        ["features.0"],
        2,
        0.025,
        1.4,
        2,
        3,
        "cpu",
        frames_dir=frames,
        preview_file=preview,
    )
    assert {path.name for path in frames.iterdir()} == {
        "o1_i1.png",
        "o1_i2.png",
        "o2_i1.png",
        "o2_i2.png",
    }
    with Image.open(frames / "o1_i2.png") as image:
        assert image.size == (46, 34)
    expected = tensor_to_np(out)
    for path in (frames / "o2_i2.png", preview):
        with Image.open(path) as image:
            np.testing.assert_array_equal(np.asarray(image), expected)
    events = [parse_event(line) for line in capsys.readouterr().out.splitlines()]
    structured = [event for event in events if event is not None]
    assert [event["event"] for event in structured] == [
        EV_OCTAVE,
        EV_ITERATION,
        EV_ITERATION,
        EV_PREVIEW,
        EV_OCTAVE,
        EV_ITERATION,
        EV_ITERATION,
        EV_PREVIEW,
    ]
    assert all(
        event["path"] == str(preview) for event in structured if event["event"] == EV_PREVIEW
    )


def test_invalid_run_cannot_clear_existing_frames(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    existing = frames / "o1_i1.png"
    existing.write_bytes(b"previous result")
    with pytest.raises(SystemExit, match="lr must be >"):
        cli.deepdream(
            NumericalModel(),
            "vgg16",
            numerical_input(),
            ["features.0"],
            2,
            -0.025,
            1.4,
            2,
            0,
            "cpu",
            frames_dir=frames,
            clear_frames=True,
        )
    assert existing.read_bytes() == b"previous result"


def test_nonfinite_guide_cannot_clear_existing_frames(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    frames.mkdir()
    existing = frames / "o1_i1.png"
    existing.write_bytes(b"previous result")
    guide = {"features.0": torch.full((2, 7), float("nan"), dtype=torch.float64)}
    with pytest.raises(ValueError, match="Guide features must contain only finite values"):
        cli.deepdream(
            NumericalModel(),
            "vgg16",
            numerical_input(),
            ["features.0"],
            2,
            0.025,
            1.4,
            1,
            0,
            "cpu",
            frames_dir=frames,
            guide_features=guide,
            clear_frames=True,
        )
    assert existing.read_bytes() == b"previous result"


def test_observer_failure_stops_before_another_ascent_step() -> None:
    steps: list[int] = []

    def step(current: torch.Tensor) -> tuple[torch.Tensor, float]:
        steps.append(1)
        return current + 0.125, 0.0

    def fail(oi: int, it: int, total: int, current: torch.Tensor, loss: float) -> None:
        raise OSError("frame write failed")

    with pytest.raises(OSError, match="frame write failed"):
        dream_engine.deepdream(
            None,
            "vgg16",
            numerical_input(),
            ["features.0"],
            2,
            0.025,
            1.4,
            2,
            0,
            "cpu",
            step=step,
            callbacks=dream_engine.DreamCallbacks(iteration=fail),
        )
    assert steps == [1]


def test_tile_coords_coverage() -> None:
    # Single tile when dimension fits
    assert dream_engine.tile_coords(48, 48, overlap=16) == [0]
    assert dream_engine.tile_coords(30, 48, overlap=16) == [0]

    # Multiple tiles with overlap
    coords = dream_engine.tile_coords(100, 48, overlap=16)
    assert coords == [0, 32, 52]

    # Verify complete coverage: every index in [0, length-1] is covered
    length = 100
    tile_size = 48
    covered = [False] * length
    for c in coords:
        for i in range(c, c + tile_size):
            covered[i] = True
    assert all(covered)


def test_cosine_taper_1d_symmetry_and_bounds() -> None:
    length = 48
    ramp = 16
    w = dream_engine._cosine_taper_1d(
        length, ramp, dtype=torch.float64, device="cpu", min_weight=0.05
    )
    assert w.shape == (length,)
    assert w.dtype == torch.float64
    assert float(w.min()) >= 0.05
    assert float(w.max()) <= 1.0000001
    # Check symmetry
    torch.testing.assert_close(w, torch.flip(w, dims=(0,)))
    # Flat top in center
    assert float(w[ramp]) == pytest.approx(1.0)
    assert float(w[length - ramp - 1]) == pytest.approx(1.0)

    # Edge cases: ramp <= 0 gives all ones
    w_flat = dream_engine._cosine_taper_1d(length, 0)
    torch.testing.assert_close(w_flat, torch.ones(length))


def test_make_tile_window_dimensions_and_taper_flags() -> None:
    th, tw = 40, 50
    w_both = dream_engine.make_tile_window(th, tw, overlap=10, taper_y=True, taper_x=True)
    assert w_both.shape == (1, 1, th, tw)

    # When taper_y is False, columns are constant along y
    w_notaper_y = dream_engine.make_tile_window(th, tw, overlap=10, taper_y=False, taper_x=True)
    torch.testing.assert_close(w_notaper_y[0, 0, 0, :], w_notaper_y[0, 0, -1, :])

    # When taper_x is False, rows are constant along x
    w_notaper_x = dream_engine.make_tile_window(th, tw, overlap=10, taper_y=True, taper_x=False)
    torch.testing.assert_close(w_notaper_x[0, 0, :, 0], w_notaper_x[0, 0, :, -1])


def test_tiled_gradient_ascent_validation() -> None:
    model = NumericalModel()
    img = numerical_input()

    with pytest.raises(ValueError, match="tile_size must be > 0"):
        dream_engine.tiled_gradient_ascent(
            model, "vgg16", img, ["features.0"], lr=0.01, jitter=0, tile_size=0
        )

    with pytest.raises(ValueError, match="overlap must be >= 0"):
        dream_engine.tiled_gradient_ascent(
            model, "vgg16", img, ["features.0"], lr=0.01, jitter=0, tile_size=48, overlap=-1
        )

    with pytest.raises(ValueError, match=r"overlap .* must be less than tile_size"):
        dream_engine.tiled_gradient_ascent(
            model, "vgg16", img, ["features.0"], lr=0.01, jitter=0, tile_size=48, overlap=48
        )

    # tile_size smaller than model's min_size (vgg16 needs 32)
    with pytest.raises(ValueError, match="Tile size is too small"):
        dream_engine.tiled_gradient_ascent(
            model, "vgg16", img, ["features.0"], lr=0.01, jitter=0, tile_size=20, overlap=5
        )


def test_tiled_gradient_ascent_matches_single_pass_when_small() -> None:
    model = NumericalModel()
    img = numerical_input()

    # When img fits within tile_size, tiled_gradient_ascent delegates directly
    out_single, loss_single = dream_engine.gradient_ascent(
        model, "vgg16", img, ["features.0"], lr=0.02, jitter=0
    )
    out_tiled, loss_tiled = dream_engine.tiled_gradient_ascent(
        model, "vgg16", img, ["features.0"], lr=0.02, jitter=0, tile_size=100, overlap=16
    )

    torch.testing.assert_close(out_single, out_tiled)
    assert loss_single == pytest.approx(loss_tiled)


def test_tiled_gradient_ascent_execution_and_boundedness() -> None:
    model = NumericalModel()
    large_img = torch.linspace(-0.5, 0.7, 3 * 80 * 100, dtype=torch.float64).reshape(1, 3, 80, 100)

    out, loss = dream_engine.tiled_gradient_ascent(
        model, "vgg16", large_img, ["features.0"], lr=0.02, jitter=4, tile_size=48, overlap=16
    )

    assert out.shape == (1, 3, 80, 100)
    assert bool(torch.isfinite(out).all())
    assert math.isfinite(loss)
    assert loss > 0.0


def test_tiled_gradient_ascent_loss_stays_on_full_image_scale() -> None:
    model = NumericalModel()
    img = torch.linspace(-0.5, 0.7, 3 * 80 * 100, dtype=torch.float64).reshape(1, 3, 80, 100)

    _, full_loss = dream_engine.gradient_ascent(
        model, "vgg16", img, ["features.0"], lr=0.02, jitter=0
    )
    _, tiled_loss = dream_engine.tiled_gradient_ascent(
        model, "vgg16", img, ["features.0"], lr=0.02, jitter=0, tile_size=48, overlap=16
    )

    # Tiles overlap; the reported loss must not scale with the tile count.
    assert tiled_loss == pytest.approx(full_loss, rel=0.25)


def test_deepdream_with_tiling_emits_note() -> None:
    model = NumericalModel()
    large_img = torch.linspace(-0.5, 0.7, 3 * 80 * 100, dtype=torch.float64).reshape(1, 3, 80, 100)
    notes: list[str] = []

    out = dream_engine.deepdream(
        model,
        "vgg16",
        large_img,
        ["features.0"],
        iterations=1,
        lr=0.02,
        octave_scale=1.4,
        num_octaves=2,
        jitter=0,
        device="cpu",
        tile_size=48,
        overlap=16,
        callbacks=dream_engine.DreamCallbacks(note=notes.append),
    )

    assert out.shape == (1, 3, 80, 100)
    assert bool(torch.isfinite(out).all())
    assert any("tiling enabled" in n for n in notes)


def test_resize_mps_falls_back_to_cpu_on_not_implemented(monkeypatch: pytest.MonkeyPatch) -> None:
    real_interpolate = dream_engine.F.interpolate
    cpu_tensor = torch.linspace(-0.5, 0.7, 3 * 16 * 20).reshape(1, 3, 16, 20)
    expected = real_interpolate(
        cpu_tensor, size=[24, 30], mode="bilinear", align_corners=False, antialias=True
    )

    class FakeMPSTensor:
        device = torch.device("mps")

        def cpu(self) -> torch.Tensor:
            return cpu_tensor

    class ReturnedTensor:
        def __init__(self, inner: torch.Tensor) -> None:
            self.inner = inner
            self.moved_to: torch.device | None = None

        def to(self, device: torch.device) -> torch.Tensor:
            self.moved_to = device
            return self.inner

    calls = {"mps": 0, "cpu": 0}
    moved: list[ReturnedTensor] = []

    def fake_interpolate(tensor, *args, **kwargs):
        if isinstance(tensor, FakeMPSTensor):
            calls["mps"] += 1
            raise NotImplementedError("aten::_upsample_bilinear2d_aa.out not implemented on MPS")
        calls["cpu"] += 1
        wrapped = ReturnedTensor(real_interpolate(tensor, *args, **kwargs))
        moved.append(wrapped)
        return wrapped

    monkeypatch.setattr(dream_engine.F, "interpolate", fake_interpolate)
    result = dream_engine.resize(FakeMPSTensor(), [24, 30])  # type: ignore[arg-type]

    assert calls == {"mps": 1, "cpu": 1}
    assert moved[0].moved_to == torch.device("mps")
    assert torch.allclose(result, expected)
