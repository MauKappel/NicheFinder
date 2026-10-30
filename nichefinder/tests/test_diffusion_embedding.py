import io
import csv
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from nichefinder.visualization import _nearest_real_embedding_matches, _save_diffusion_matched_image_figure, save_diffusion_embedding_projection
from nichefinder.diffusion import StableDiffusionMILBalancer
from nichefinder.models import ImageABMILModel, AGPMILModel


def test_save_diffusion_embedding_projection_creates_plot(tmp_path):
    plot_path = save_diffusion_embedding_projection(
        real_embeddings=torch.randn(8, 16),
        synthetic_embeddings=torch.randn(8, 16),
        output_path=tmp_path / "diffusion_embedding.png",
        perplexity=3,
    )
    assert Path(plot_path).is_file()


def test_projection_supports_two_samples(tmp_path):
    path = save_diffusion_embedding_projection(
        np.zeros((1, 4)), np.ones((1, 4)), tmp_path / "two.png"
    )
    assert Path(path).is_file()


def test_all_sample_projection_preserves_labels_coordinates_and_log_attention(tmp_path, monkeypatch):
    import nichefinder.visualization as visualization
    from matplotlib.colors import LogNorm

    projections, figures = [], []
    points = np.arange(12).reshape(6, 2)

    class Projection:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, matrix):
            projections.append(matrix)
            return points

    subplots = visualization.plt.subplots

    def capture_plot(*args, **kwargs):
        fig, ax = subplots(*args, **kwargs)
        figures.append((fig, ax))
        return fig, ax

    monkeypatch.setattr(visualization, "TSNE", Projection)
    monkeypatch.setattr(visualization.plt, "subplots", capture_plot)
    metadata = lambda weights: [
        {"label": label, "attention_weight": weight, "exam_id": str(label)}
        for label, weight in enumerate(weights)
    ]
    path = tmp_path / "all.png"
    save_diffusion_embedding_projection(
        np.array([[1., 0], [0, 1.]]), np.array([[1., 0], [0, 1.]]), path,
        test_embeddings=np.array([[1., 0], [0, 1.]]),
        real_metadata=metadata([0, 0.1]), real_attention=np.array([0, 0.1]),
        synthetic_metadata=metadata([0.001, 1]), test_metadata=metadata([0.01, 0.5]),
    )
    assert len(projections) == 1 and projections[0].shape == (6, 2)
    all_ax, attention_ax = figures[-2][1], figures[-1][1]
    assert len(all_ax.collections) == len(attention_ax.collections) == 6
    all_markers = {collection.get_paths()[0].vertices.tobytes() for collection in attention_ax.collections}
    assert len(all_markers) == 6
    for plain, colored in zip(all_ax.collections, attention_ax.collections):
        np.testing.assert_array_equal(plain.get_offsets(), colored.get_offsets())
        assert isinstance(colored.norm, LogNorm)
        assert colored.norm is attention_ax.collections[0].norm
        assert np.isfinite(colored.norm(colored.get_array())).all()
    assert attention_ax.collections[0].get_array()[0] > 0  # Zero shown at log floor.
    with path.with_name("all_all_samples.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6 and float(rows[0]["attention_weight"]) == 0
    assert {(r["split"], r["label"]) for r in rows if r["origin"] == "real"} == {
        ("train", "0"), ("train", "1"), ("test", "0"), ("test", "1"),
    }
    np.testing.assert_allclose(np.array([[r["tsne_1"], r["tsne_2"]] for r in rows], dtype=float), points)
    with path.with_name("all_nearest_real_matches.csv").open() as handle:
        matches = list(csv.DictReader(handle))
    assert matches[0]["status"] == "matched"
    assert matches[1]["status"] == "excluded_niche"


@pytest.mark.parametrize("weights", [[0, 0], [0.1, 0.1], [0, 1e-12, 1]])
def test_log_attention_handles_zeros_and_constant_weights(weights):
    from nichefinder.visualization import _attention_log_norm
    values = np.array(weights)
    norm = _attention_log_norm(values)
    assert 0 < norm.vmin < norm.vmax
    assert np.isfinite(norm(np.maximum(values, norm.vmin))).all()


def test_cam_overlay_flips_image_and_heatmap_together(monkeypatch):
    import nichefinder.visualization as visualization
    image = np.arange(18).reshape(3, 2, 3) / 18
    heatmap = np.arange(6).reshape(3, 2) / 6

    class Cam:
        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return heatmap

    def overlay(rgb, mask, use_rgb):
        assert use_rgb
        return rgb + mask[..., None]

    monkeypatch.setattr(visualization, "show_cam_on_image", overlay)
    result = visualization._save_cam_overlay(image, Cam())
    np.testing.assert_allclose(result, np.flipud(image + heatmap[..., None]))
    np.testing.assert_allclose(image, np.arange(18).reshape(3, 2, 3) / 18)


def test_generated_previews_flip_without_changing_training_images(tmp_path, monkeypatch):
    import nichefinder.diffusion as diffusion
    pixels = np.zeros((3, 4, 3), dtype=np.uint8)
    pixels[0] = 20
    pixels[-1] = 200
    image = Image.fromarray(pixels)
    axes_seen = []
    subplots = diffusion.plt.subplots

    def capture(*args, **kwargs):
        fig, axes = subplots(*args, **kwargs)
        axes_seen.extend(np.asarray(axes).reshape(-1))
        return fig, axes

    monkeypatch.setattr(diffusion.plt, "subplots", capture)
    diffusion._save_generated_epoch_images([image], str(tmp_path), 1)
    with Image.open(tmp_path / "epoch_001/generated_epoch_001_1.png") as saved:
        np.testing.assert_array_equal(np.asarray(saved), np.flipud(pixels))
    np.testing.assert_array_equal(axes_seen[0].images[0].get_array(), np.flipud(pixels))
    np.testing.assert_array_equal(np.asarray(image), pixels)


def test_projection_rejects_pixels(tmp_path):
    with pytest.raises(ValueError, match="2D embedding"):
        save_diffusion_embedding_projection(
            torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32), tmp_path / "bad.png"
        )


class RealExamDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.phase = "train"
        self.exam_ids = ["real_zero", "real_one", "real_niche"]

    def set_phase(self, phase):
        self.phase = phase

    def get_phase(self):
        return self.phase

    def __len__(self):
        return 3

    def __getitem__(self, index):
        assert self.phase == "eval"
        return {
            "Y": torch.tensor(float(index == 2)),
            "images": torch.full((40, 3, 8, 8), float(index)),
            "scales": torch.ones(40, 1),
            "mask": torch.tensor([1] * 39 + [0]),
        }


class HeldOutExamDataset(RealExamDataset):
    def __init__(self):
        super().__init__()
        self.exam_ids = ["test_no_niche", "test_niche_one", "test_niche_two"]

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["Y"] = torch.tensor(float(index != 0))
        item["images"] += 10
        return item


def make_balancer(tmp_path):
    balancer = object.__new__(StableDiffusionMILBalancer)
    balancer.device = torch.device("cpu")
    balancer.last_epoch = 2
    balancer.last_generation_epoch = None
    balancer.generated_exam_images = {}
    balancer.generate_per_epoch = 4
    balancer.output_dir = str(tmp_path)
    balancer.base_label_counts = {0: 1, 1: 4}
    balancer.cached_candidates = {0: [{"image": torch.zeros(3, 8, 8), "scale": torch.ones(1)}]}
    balancer.synthetic_instances_per_exam = 3
    balancer.random_seed = 42
    balancer.generate_images_for_label = lambda label, count, epoch: [
        Image.new("RGB", (8, 8), (index * 70, epoch, 200)) for index in range(count)
    ]
    return balancer


def test_final_projection_uses_all_images_and_restores_state(tmp_path, monkeypatch):
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dropout = torch.nn.Dropout()
            self.dropout.eval()

        def forward(self, images, scales):
            assert not self.training
            assert not torch.is_grad_enabled()
            assert images.shape[1] <= 16
            return images.mean(dim=(-2, -1))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()

        def instance_attention_weights(self, embeddings, aux):
            assert not self.training
            assert not torch.is_grad_enabled()
            count = embeddings.size(1)
            assert count in (3, 7, 39)
            weights = torch.arange(1, count + 1, device=embeddings.device, dtype=torch.float32)
            return (weights / weights.sum()).unsqueeze(0)

    model = Model()
    balancer = make_balancer(tmp_path)
    synthetic_items = balancer.make_synthetic_items(epoch=2)
    synthetic_items.append({
        "Y": torch.tensor(1.0),
        "images": torch.full((7, 3, 8, 8), 99.0),
        "scales": torch.ones(7, 1),
    })
    dataset = RealExamDataset()
    test_dataset = HeldOutExamDataset()
    captured = {}

    def capture(real, synthetic, path, **metadata):
        captured["real"] = real
        captured["synthetic"] = synthetic
        captured.update(metadata)
        if len(real):
            assert metadata["real_image_loader"](39).mean() == 1
        if len(synthetic) >= 9:
            original = metadata["synthetic_image_loader"](8)
            assert original.getpixel((0, 0)) == (140, 4, 200)

    monkeypatch.setattr("nichefinder.diffusion.save_diffusion_embedding_projection", capture)
    # Finalization must reuse the training images rather than generating a preview.
    balancer.generate_images_for_label = lambda *args: pytest.fail("Unexpected generation")
    balancer.save_final_projection(model, dataset, synthetic_items, test_dataset=test_dataset)
    assert captured["real"].shape == (117, 3)
    assert captured["real"].max() == 2
    assert captured["synthetic"].shape == (16, 3)
    assert captured["test_embeddings"].shape == (117, 3)
    assert (captured["test_embeddings"][:39] == 10).all()
    assert (captured["test_embeddings"][78:] == 12).all()
    assert len(captured["test_metadata"]) == 117
    assert {item["label"] for item in captured["test_metadata"]} == {0, 1}
    assert all("attention_weight" in item for item in captured["test_metadata"] + captured["synthetic_metadata"])
    assert captured["test_metadata"][0]["exam_id"] == "test_no_niche"
    assert test_dataset.phase == "train"
    assert captured["real_metadata"][0] == {
        "exam_id": "real_zero", "dataset_index": 0, "image_number": 1, "label": 0,
        "attention_weight": float(captured["real_attention"][0]),
    }
    assert captured["real_metadata"][38]["image_number"] == 39
    assert captured["real_metadata"][39]["exam_id"] == "real_one"
    assert captured["synthetic_metadata"][0]["exam_id"] == synthetic_items[0]["exam_id"]
    assert captured["synthetic_metadata"][8]["image_number"] == 3
    expected_attention = torch.arange(1, 40, dtype=torch.float32) / 780
    torch.testing.assert_close(captured["real_attention"], expected_attention.repeat(3))
    expected_synthetic = torch.cat([
        item["images"].mean(dim=(-2, -1)) for item in synthetic_items
    ])
    torch.testing.assert_close(captured["synthetic"], expected_synthetic)
    assert dataset.phase == "train"
    assert model.encoder.training
    assert model.training
    assert not model.encoder.dropout.training
    balancer.save_final_projection(model, dataset, [synthetic_items[-1]])
    assert captured["real"].shape == (117, 3)
    assert captured["synthetic"].shape == (7, 3)


def test_final_zip_preserves_every_generated_image_by_exam(tmp_path):
    balancer = make_balancer(tmp_path)
    items = balancer.make_synthetic_items(epoch=2)
    archive_path = balancer.save_final_generated_images(items)
    with zipfile.ZipFile(archive_path) as archive:
        assert len(archive.namelist()) == 9
        for exam_index, item in enumerate(items):
            for index in range(3):
                filename = f"{item['exam_id']}/image_{index + 1:04d}.png"
                with Image.open(io.BytesIO(archive.read(filename))) as image:
                    assert image.size == (8, 8)
                    assert image.getpixel((0, 0)) == (index * 70, 2 + exam_index, 200)


def test_empty_refresh_retains_last_generated_exam_images(tmp_path):
    balancer = make_balancer(tmp_path)
    items = balancer.make_synthetic_items(epoch=2)
    balancer.base_label_counts = {0: 4, 1: 4}
    assert balancer.make_synthetic_items(epoch=3) == []
    assert balancer.last_generation_epoch == 2
    archive_path = balancer.save_final_generated_images(items)
    assert "epoch002" in archive_path
    with zipfile.ZipFile(archive_path) as archive:
        assert len(archive.namelist()) == 9


def test_cosine_matching_ignores_magnitude_and_zero_embeddings():
    real = np.array([[1, 0], [0, 1], [-1, 0], [0, 0]], dtype=np.float32)
    synthetic = np.array([[9, 0], [0, 4], [-3, 0], [0, 0]], dtype=np.float32)
    indices, scores = _nearest_real_embedding_matches(real, synthetic)
    np.testing.assert_array_equal(indices, [0, 1, 2, -1])
    np.testing.assert_allclose(scores[:3], [1, 1, 1])
    assert np.isnan(scores[3])
    indices, scores = _nearest_real_embedding_matches(real[:0], synthetic)
    assert (indices == -1).all()
    assert np.isnan(scores).all()


def test_cosine_matching_searches_across_blocks():
    real = np.tile([0.0, 1.0], (4100, 1))
    real[-1] = [1, 0]
    synthetic = np.tile([5.0, 0.0], (257, 1))
    indices, scores = _nearest_real_embedding_matches(real, synthetic)
    np.testing.assert_array_equal(indices, np.full(257, 4099))
    np.testing.assert_allclose(scores, 1)


def test_projection_highlights_embedding_neighbors_and_exports_identifiers(tmp_path, monkeypatch):
    # The closest point in 2D is real_b, but the cosine neighbor is real_a.
    captured = {"saves": [], "projection_calls": 0}
    class Projection:
        def __init__(self, **kwargs):
            pass

        def fit_transform(self, matrix):
            captured["projection_calls"] += 1
            assert matrix.shape == (7, 2)
            return np.array([[50, 50], [0, 0], [99, 99], [0, 0], [1, 1], [150, 150], [-50, -50]])

    import nichefinder.visualization as visualization
    subplots = visualization.plt.subplots

    def capture_plot(*args, **kwargs):
        fig, ax = subplots(*args, **kwargs)
        captured["ax"] = ax
        savefig = fig.savefig

        def capture_save(path, **kwargs):
            captured["saves"].append({
                "path": str(path),
                "points": [collection.get_offsets().copy() for collection in ax.collections],
                "xlim": ax.get_xlim(), "ylim": ax.get_ylim(),
                "colors": [collection.get_array() for collection in ax.collections],
                "norms": [collection.norm for collection in ax.collections],
                "colorbar_label": fig.axes[-1].get_ylabel(),
                "labels": [collection.get_label() for collection in ax.collections],
                "facecolors": [collection.get_facecolors().copy() for collection in ax.collections],
            })
            return savefig(path, **kwargs)

        fig.savefig = capture_save
        return fig, ax

    monkeypatch.setattr(visualization, "TSNE", Projection)
    monkeypatch.setattr(visualization.plt, "subplots", capture_plot)
    path = tmp_path / "neighbors.png"
    save_diffusion_embedding_projection(
        np.array([[1, 0.5], [0, 1], [0, 0]]),
        np.array([[7, 0], [0, 0]]), path,
        # A testing image has a stronger cosine match; nearest matches must stay in training.
        test_embeddings=np.array([[7, 0], [-7, 0]]),
        test_metadata=[
            {"exam_id": "test_a", "image_number": 1, "dataset_index": 0},
            {"exam_id": "test_b", "image_number": 2, "dataset_index": 1},
        ],
        real_attention=np.array([0.1, 0.8, 0.1]),
        real_metadata=[
            {"exam_id": "real_a", "image_number": 3, "dataset_index": 8, "attention_weight": 0.1},
            {"exam_id": "real_b", "image_number": 2, "dataset_index": 9},
            {"exam_id": "real_zero", "image_number": 1, "dataset_index": 10},
        ],
        synthetic_metadata=[
            {"exam_id": "synthetic_a", "image_number": 2},
            {"exam_id": "synthetic_zero", "image_number": 1},
        ],
    )
    assert path.is_file()
    assert path.with_name("neighbors_highlighted.png").is_file()
    assert path.with_name("neighbors_attention.png").is_file()
    assert path.with_name("neighbors_dataset_split.png").is_file()
    assert captured["projection_calls"] == 1
    standard, highlighted, attention, split, all_samples, combined = captured["saves"]
    assert standard["path"] == str(path)
    assert highlighted["path"] == str(path.with_name("neighbors_highlighted.png"))
    assert len(standard["points"]) == 2
    assert len(highlighted["points"]) == 3
    assert len(attention["points"]) == 2
    for original, overlay in zip(standard["points"], highlighted["points"]):
        np.testing.assert_array_equal(original, overlay)
    assert standard["xlim"] == highlighted["xlim"]
    assert standard["ylim"] == highlighted["ylim"]
    np.testing.assert_array_equal(highlighted["points"][-1], [[50, 50]])
    for original, colored in zip(standard["points"], attention["points"]):
        np.testing.assert_array_equal(original, colored)
    assert standard["xlim"] == attention["xlim"]
    assert standard["ylim"] == attention["ylim"]
    np.testing.assert_allclose(attention["colors"][0], [0.1, 0.8, 0.1])
    from matplotlib.colors import LogNorm
    assert isinstance(attention["norms"][0], LogNorm)
    assert attention["colors"][1] is None
    assert sum(len(points) for points in all_samples["points"]) == 7
    assert sum(len(points) for points in combined["points"]) == 7
    assert all_samples["xlim"] == combined["xlim"] == standard["xlim"]
    assert attention["colorbar_label"] == "MIL attention weight (within exam, log scale)"
    assert split["path"] == str(path.with_name("neighbors_dataset_split.png"))
    assert split["labels"] == ["Real training/source (3)", "Real testing (2)", "Synthetic training (2)"]
    assert not np.array_equal(split["facecolors"][0], split["facecolors"][1])
    np.testing.assert_array_equal(split["points"][0], standard["points"][0])
    np.testing.assert_array_equal(split["points"][1], [[150, 150], [-50, -50]])
    np.testing.assert_array_equal(split["points"][2], standard["points"][1])
    assert split["xlim"] == standard["xlim"]
    assert split["ylim"] == standard["ylim"]
    assert split["xlim"][0] < -50 and split["xlim"][1] > 150
    with path.with_name("neighbors_nearest_real_matches.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["real_exam_id"] == "real_a"
    assert rows[0]["real_image_number"] == "3"
    assert rows[0]["real_dataset_index"] == "8"
    assert rows[0]["synthetic_exam_id"] == "synthetic_a"
    assert rows[0]["synthetic_image_number"] == "2"
    np.testing.assert_allclose(float(rows[0]["cosine_similarity"]), 1 / np.sqrt(1.25))
    assert float(rows[0]["real_attention_weight"]) == 0.1
    assert rows[1]["status"] == "undefined_cosine"
    assert rows[1]["real_exam_id"] == ""
    with path.with_name("neighbors_dataset_split.csv").open() as handle:
        split_rows = list(csv.DictReader(handle))
    assert len(split_rows) == 7
    assert [(row["exam_id"], row["split"]) for row in split_rows if row["origin"] == "real"] == [
        ("real_a", "train"), ("real_b", "train"), ("real_zero", "train"), ("test_a", "test"), ("test_b", "test"),
    ]


def test_abmil_attention_uses_normalized_logits_and_auxiliary_features():
    class AttentionCore(torch.nn.Module):
        def forward(self, features, return_att):
            assert return_att
            assert features.shape == (1, 3, 2)
            return torch.zeros(1), features[..., 1].unsqueeze(-1)

    model = object.__new__(ImageABMILModel)
    torch.nn.Module.__init__(model)
    model.abmil = AttentionCore()
    distances = torch.tensor([[1.0, 2.0, 3.0]])
    weights = model.instance_attention_weights(torch.zeros(1, 3, 1), {"distances": distances})
    torch.testing.assert_close(weights, distances.softmax(dim=1))


def test_agp_attention_uses_configured_samples_without_second_normalization():
    class AttentionCore(torch.nn.Module):
        def forward(self, features, mask):
            torch.testing.assert_close(features, torch.full((1, 2, 1), 0.5))
            assert mask is None
            return {"att_samples": torch.tensor([[[0.9, 0.1]], [[0.4, 0.6]], [[0.2, 0.8]]])}

    model = object.__new__(AGPMILModel)
    torch.nn.Module.__init__(model)
    model.att_fc = torch.nn.Identity()
    model.gp_attention = AttentionCore()
    model.eval_agp_sample_indices = (0, 2)
    model.eval()
    weights = model.instance_attention_weights(torch.zeros(1, 2, 1))
    torch.testing.assert_close(weights, torch.tensor([[0.55, 0.45]]))


def test_matched_image_figure_shows_every_pair_in_similarity_order(tmp_path, monkeypatch):
    import nichefinder.visualization as visualization
    subplots = visualization.plt.subplots
    captured = {}

    def capture_plot(*args, **kwargs):
        fig, axes = subplots(*args, **kwargs)
        captured["axes"] = axes
        return fig, axes

    monkeypatch.setattr(visualization.plt, "subplots", capture_plot)
    real_calls, synthetic_calls = [], []

    def load_real(index):
        real_calls.append(index)
        return np.broadcast_to(np.arange(4)[:, None, None] / 10 + index / 10, (4, 4, 3))

    def load_synthetic(index):
        synthetic_calls.append(index)
        return Image.new("RGB", (4, 4), (index * 20, 0, 0))

    # Two synthetics may share a nearest real; neither pair should be dropped.
    indices = np.array([2, -1, 0, 2, 1, 0, 2])
    scores = np.array([0.6, np.nan, 0.95, 0.8, 0.7, 0.9, 0.5])
    real_metadata = [{"exam_id": f"real_{index}", "image_number": index + 1} for index in range(3)]
    synthetic_metadata = [{"exam_id": f"synthetic_{index}", "image_number": index + 1} for index in range(7)]
    path = tmp_path / "pairs.png"
    _save_diffusion_matched_image_figure(
        indices, scores, real_metadata, synthetic_metadata, load_real, load_synthetic, str(path),
    )
    assert path.is_file()
    assert path.with_suffix(".pdf").is_file()
    assert synthetic_calls == [2, 5, 3, 4, 0, 6]
    assert real_calls == [0, 0, 2, 1, 2, 2]
    image_axes = [ax for ax in captured["axes"].flat if ax.images]
    assert len(image_axes) == 12
    for pair, (synthetic_index, real_index) in enumerate(zip(synthetic_calls, real_calls)):
        real_ax, synthetic_ax = image_axes[2 * pair:2 * pair + 2]
        np.testing.assert_allclose(real_ax.images[0].get_array(), np.broadcast_to(np.arange(3, -1, -1)[:, None, None] / 10 + real_index / 10, (4, 4, 3)))
        assert f"real_{real_index}" in real_ax.get_title()
        assert f"synthetic_{synthetic_index}" in synthetic_ax.get_title()
        assert f"{scores[synthetic_index]:.4f}" in synthetic_ax.get_title()


def test_matched_image_figure_skips_undefined_matches(tmp_path):
    def unexpected_image(index):
        pytest.fail("An unmatched embedding should not request an image")

    path = tmp_path / "empty_pairs.png"
    result = _save_diffusion_matched_image_figure(
        np.array([-1]), np.array([np.nan]), [], [], unexpected_image, unexpected_image, str(path),
    )
    assert result is None
    assert not path.exists()
