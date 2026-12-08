"""CPU contract checks with pointwise predictor doubles, not CUDA sparse kernels."""
import unittest
from unittest.mock import patch
import torch
from torch import nn
from easydict import EasyDict
from pcdet.models.feature_upsampling import diffusion


class SparseInput:
    def __init__(self, features, indices, spatial_shape, batch_size):
        self.features, self.indices = features, indices
        self.spatial_shape, self.batch_size = spatial_shape, batch_size


class PointwisePredictor(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.linear = nn.Linear(channels, channels)
        self.last_indices = None

    def forward(self, features, indices, shape, t):
        self.last_indices = indices.clone()
        return self.linear(features)


class ContractBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_cfg = EasyDict(DENOISING_STEPS=1)
        self.fusion_conv1 = nn.Identity()
        self.dilation_conv1 = nn.Identity()
        self.fusion_conv2 = nn.Identity()
        self.dilation_conv2 = nn.Identity()
        self.feat_fusion = diffusion.ConditionalFusion(64)
        self.coord_fusion = diffusion.ConditionalFusion(3)
        self.feat_noise_predictor = PointwisePredictor(64)
        self.coord_noise_predictor = PointwisePredictor(3)


class PromptInitializationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.features = torch.randn(7, 64)
        self.coords = torch.tensor([[1.0, 1.0, 1.0], [2.0, 3.0, 4.0], [3.0, 4.0, 2.0]])
        self.low = SparseInput(
            self.features[:3],
            torch.cat([torch.zeros(3, 1), self.coords], 1).int(),
            [6, 6, 6],
            1,
        )
        self.reference = SparseInput(
            self.features,
            torch.tensor(
                [[0, i % 4, (i * 2) % 5, (i * 3) % 7] for i in range(7)]
            ).int(),
            [12, 12, 12],
            1,
        )

    def test_joint_pair_matching_and_repeated_neighbors(self):
        coords = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]])
        for count in [2, 3, 7]:
            prompt = coords[torch.arange(count) % len(coords)] + 0.01
            f, c = diffusion.noisy_training_states(coords.clone(), coords, prompt, 0.0)
            self.assertEqual(tuple(f.shape), (count, 3))
            torch.testing.assert_close(f, c)
            torch.testing.assert_close(c.mean(0), torch.zeros(3), atol=1e-6, rtol=0)

    def test_training_noise_formula(self):
        torch.manual_seed(18)
        f, c = diffusion.noisy_training_states(
            self.features, self.reference.indices[:, 1:], self.coords, 0.6
        )
        torch.manual_seed(18)
        chosen = diffusion.nearest_reference_indices(
            self.reference.indices[:, 1:], self.coords
        )
        ef = diffusion.normalize(self.features[chosen])[0]
        ec = diffusion.normalize(self.reference.indices[chosen, 1:].float())[0]
        ef = 0.4**0.5 * ef + 0.6**0.5 * torch.randn_like(ef)
        ec = 0.4**0.5 * ec + 0.6**0.5 * torch.randn_like(ec)
        torch.testing.assert_close(f, ef)
        torch.testing.assert_close(c, ec)

    def test_unit_timestep_has_no_reference_signal(self):
        torch.manual_seed(19)
        a, b = diffusion.noisy_training_states(
            self.features, self.reference.indices[:, 1:], self.coords, 1.0
        )
        torch.manual_seed(19)
        c, d = diffusion.noisy_training_states(
            self.features * 100, self.reference.indices[:, 1:] + 20, self.coords, 1.0
        )
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)

    def test_nearest_matching_uses_spatial_positions_and_prompt_order(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
        prompt = torch.tensor(
            [[19.0, 0.0, 0.0], [1.0, 0.0, 0.0], [12.0, 0.0, 0.0], [19.0, 0.0, 0.0]]
        )
        chosen = diffusion.nearest_reference_indices(coords, prompt)
        self.assertEqual(chosen.tolist(), [2, 0, 1, 2])
        features = torch.tensor([[1.0, 11.0], [2.0, 22.0], [3.0, 33.0]])
        f, c = diffusion.noisy_training_states(features, coords, prompt, 0.0)
        torch.testing.assert_close(f, diffusion.normalize(features[chosen])[0])
        torch.testing.assert_close(c, diffusion.normalize(coords[chosen])[0])

    def test_kdtree_distances_match_bruteforce(self):
        reference = torch.randn(13, 3, dtype=torch.double)
        prompt = torch.randn(19, 3, dtype=torch.double)
        selected = diffusion.nearest_reference_indices(reference, prompt)
        distance = torch.cdist(prompt, reference)
        actual = (reference[selected] - prompt).norm(dim=1)
        torch.testing.assert_close(actual, distance.min(1).values)

    def test_singleton_reference_ties_and_invalid_input(self):
        reference = torch.tensor([[0.0, 0.0, 0.0]])
        prompt = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        self.assertEqual(
            diffusion.nearest_reference_indices(reference, prompt).tolist(), [0, 0]
        )
        f, c = diffusion.noisy_training_states(
            torch.ones(1, 64), reference, prompt, 0.0
        )
        self.assertEqual(tuple(f.shape), (2, 64))
        self.assertTrue(torch.isfinite(f).all() and torch.isfinite(c).all())
        reference = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        chosen = diffusion.nearest_reference_indices(reference, torch.zeros(1, 3))
        self.assertIn(chosen.item(), [0, 1])
        for bad in [torch.empty(0, 3), torch.full((1, 3), float("nan"))]:
            with self.assertRaises(ValueError):
                diffusion.nearest_reference_indices(bad, prompt)

    def test_shared_prompt_support_and_geometry_gradient(self):
        model = ContractBackbone()
        for training in [True, False]:
            model.train(training)
            model.zero_grad()
            with patch.object(diffusion.spconv, "SparseConvTensor", SparseInput):
                out = diffusion.upsample(
                    model,
                    self.low,
                    [12, 12, 12],
                    training_reference=self.reference if training else None,
                )
            expected = self.low.indices.clone()
            expected[:, 1:] *= 2
            for predictor in [model.feat_noise_predictor, model.coord_noise_predictor]:
                self.assertTrue(torch.equal(predictor.last_indices, expected))
            self.assertEqual(len(out.indices), len(torch.unique(out.indices, dim=0)))
            position = (out.indices[:, 1:].float() * torch.tensor([1.0, 2.0, 3.0])).sum(
                -1
            )
            loss = (out.features * position[:, None]).square().mean()
            loss.backward()
            for component in [
                model.coord_noise_predictor,
                model.feat_noise_predictor,
                model.coord_fusion,
                model.feat_fusion,
            ]:
                grads = [p.grad for p in component.parameters()]
                self.assertTrue(
                    all(g is not None and torch.isfinite(g).all() for g in grads)
                )
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.0)
            self.assertTrue(torch.equal(self.low.indices[:, 1:].float(), self.coords))

    def test_inference_does_not_access_f3(self):
        class UnavailableReference:
            @property
            def features(self):
                raise AssertionError("Inference accessed F3")

            @property
            def indices(self):
                raise AssertionError("Inference accessed F3")

        model = ContractBackbone().eval()
        with patch.object(diffusion.spconv, "SparseConvTensor", SparseInput):
            torch.manual_seed(23)
            a = diffusion.upsample(model, self.low, [12, 12, 12])
            torch.manual_seed(23)
            b = diffusion.upsample(
                model, self.low, [12, 12, 12], training_reference=UnavailableReference()
            )
        torch.testing.assert_close(a.features, b.features)
        self.assertTrue(torch.equal(a.indices, b.indices))

    def test_training_requires_reference_and_one_step_setting(self):
        model = ContractBackbone()
        with patch.object(diffusion.spconv, "SparseConvTensor", SparseInput):
            with self.assertRaises(ValueError):
                diffusion.upsample(model, self.low, [12, 12, 12])
            model.model_cfg.DENOISING_STEPS = 2
            with self.assertRaises(ValueError):
                diffusion.upsample(
                    model, self.low, [12, 12, 12], training_reference=self.reference
                )
