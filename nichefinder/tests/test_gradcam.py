import unittest

import torch
from torch import nn

from nichefinder.gradcam import _get_cam_target_layer, compute_bag_gradcam


class TinyBagModel(nn.Module):
    def __init__(self, compact=False, stochastic=False):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.features = nn.Sequential(nn.Conv2d(2, 2, 1, bias=False))
        self.encoder.pool = nn.AdaptiveAvgPool2d(1)
        with torch.no_grad():
            self.encoder.features[0].weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
        self.compact = compact
        self.stochastic = stochastic
        self.calls = 0

    def forward(self, images, scales, mask=None, raw_scales=None, return_att=False):
        self.calls += 1
        size = images.size(1)
        valid = torch.ones(size, dtype=torch.bool) if mask is None else mask.reshape(-1).bool()
        flat = images[0, valid] if self.compact else images[0]
        features = self.encoder.pool(self.encoder.features(flat)).flatten(1)
        if self.compact:
            full = features.new_zeros(size, 2)
            full[valid] = features
            features = full
        scores = torch.randn(size) if self.stochastic else torch.zeros(size)
        attention = scores.masked_fill(~valid, -torch.inf).softmax(0)
        logit = ((features[:, 0] - features[:, 1]) * attention).sum().reshape(1)
        return (logit, attention.unsqueeze(0)) if return_att else logit


class GradCamTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyBagModel().eval()
        self.images = torch.zeros(3, 2, 4, 6)
        self.images[:, 0, 3, 5] = torch.tensor([2.0, 6.0, 10.0])
        self.images[:, 1, 0, 0] = torch.tensor([1.0, 3.0, 5.0])

    def compute(self, model=None, **kwargs):
        model = self.model if model is None else model
        return compute_bag_gradcam(
            model, _get_cam_target_layer(model), self.images,
            torch.zeros(3, 1), torch.device("cpu"), **kwargs,
        )

    def test_known_positive_region_stays_bottom_right_and_negative_top_left(self):
        positive, _, attention = self.compute()
        negative, _, _ = self.compute(target_sign=-1)
        expected = (self.images[:, 0] - self.images[:, 1]) * attention[:, None, None] / 24
        torch.testing.assert_close(positive, expected.relu())
        torch.testing.assert_close(negative, (-expected).relu())
        self.assertTrue(torch.equal(positive.flatten(1).argmax(1), torch.full((3,), 23)))
        self.assertTrue(torch.equal(negative.flatten(1).argmax(1), torch.zeros(3, dtype=torch.long)))

    def test_padding_maps_to_original_instances_for_both_encoder_layouts(self):
        mask = torch.tensor([1, 0, 1])
        compact = TinyBagModel(compact=True).eval()
        full_cams, full_logit, _ = self.compute(bag_mask=mask)
        compact_cams, compact_logit, _ = self.compute(model=compact, bag_mask=mask)
        torch.testing.assert_close(compact_cams, full_cams)
        torch.testing.assert_close(compact_logit, full_logit)
        self.assertEqual(compact_cams[1].abs().sum().item(), 0)
        self.assertGreater(compact_cams[2].max().item(), compact_cams[0].max().item())

    def test_stochastic_attention_logit_and_all_cams_share_one_pass(self):
        model = TinyBagModel(stochastic=True).eval()
        cams, logit, attention = self.compute(model=model)
        self.assertEqual(model.calls, 1)
        signed = self.images[:, 0] - self.images[:, 1]
        torch.testing.assert_close(logit, (signed.mean((1, 2)) * attention).sum())
        torch.testing.assert_close(cams, (signed * attention[:, None, None] / 24).relu())

    def test_frozen_parameters_and_outer_no_grad_are_supported(self):
        self.model.requires_grad_(False)
        with torch.no_grad():
            cams, _, _ = self.compute()
        self.assertGreater(cams.max().item(), 0)

    def test_parameter_gradients_are_preserved_and_hook_is_removed(self):
        for parameter in self.model.parameters():
            parameter.grad = torch.full_like(parameter, 7.0)
        self.compute()
        for parameter in self.model.parameters():
            self.assertTrue(torch.equal(parameter.grad, torch.full_like(parameter, 7.0)))
        self.assertEqual(len(self.model.encoder.features._forward_hooks), 0)

    def test_target_is_after_batchnorm_and_activation(self):
        self.model.encoder.features.append(nn.BatchNorm2d(2))
        self.model.encoder.features.append(nn.SiLU(inplace=True))
        self.model.eval()
        self.assertIs(_get_cam_target_layer(self.model), self.model.encoder.features)
        cams, _, _ = self.compute()
        self.assertTrue(torch.isfinite(cams).all())

    def test_hook_is_removed_on_failure(self):
        with self.assertRaises(RuntimeError):
            compute_bag_gradcam(
                self.model, _get_cam_target_layer(self.model), torch.zeros(3, 7, 4, 6),
                torch.zeros(3, 1), torch.device("cpu"),
            )
        self.assertEqual(len(self.model.encoder.features._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
