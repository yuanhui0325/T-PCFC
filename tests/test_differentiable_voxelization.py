"""Small CPU checks; these do not validate the full CUDA detector or AP."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import textwrap
import unittest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "differentiable_voxelization", ROOT / "pcdet/utils/differentiable_voxelization.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
voxelize = MODULE.trilinear_voxelize


def to_dense(indices, values, shape):
    (z, y, x) = indices[:, 1:].long().unbind(1)
    flat = (z * shape[1] + y) * shape[2] + x
    dense = values.new_zeros((shape[0] * shape[1] * shape[2], values.shape[1]))
    dense = dense.index_add(0, flat, values)
    return dense.reshape(*shape, values.shape[1]).permute(3, 0, 1, 2)[None]


class TrilinearVoxelizationTests(unittest.TestCase):
    def test_eight_neighbors_and_exact_weights(self):
        coords = torch.tensor([[1.2, 1.3, 1.4]], dtype=torch.double)
        (indices, values) = voxelize(
            coords, torch.ones(1, 1, dtype=torch.double), (4, 4, 4)
        )
        self.assertEqual(len(indices), 8)
        lookup = {tuple(k.tolist()): v.item() for (k, v) in zip(indices, values)}
        self.assertAlmostEqual(lookup[0, 1, 1, 1], 0.8 * 0.7 * 0.6)
        self.assertAlmostEqual(lookup[0, 2, 2, 2], 0.2 * 0.3 * 0.4)
        self.assertAlmostEqual(values.sum().item(), 1.0)

    def test_numeric_coordinate_and_attribute_gradients(self):
        coords = torch.tensor(
            [[1.2, 1.3, 1.4], [1.6, 1.7, 1.8]], dtype=torch.double, requires_grad=True
        )
        features = torch.tensor(
            [[2.0, 3.0], [4.0, 5.0]], dtype=torch.double, requires_grad=True
        )
        self.assertTrue(
            torch.autograd.gradcheck(
                lambda c, f: voxelize(c, f, (4, 4, 4))[1],
                (coords, features),
                eps=1e-06,
                atol=1e-05,
                rtol=0.0001,
            )
        )

    def test_collisions_sum_and_permutation_preserves_dense_field(self):
        coords = torch.tensor([[1.2, 1.3, 1.4], [1.2, 1.3, 1.4], [2.1, 2.2, 2.3]])
        features = torch.tensor([[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
        (a, f) = voxelize(coords, features, (4, 4, 4))
        (b, g) = voxelize(coords.flip(0), features.flip(0), (4, 4, 4))
        self.assertEqual(len(a), len(torch.unique(a, dim=0)))
        torch.testing.assert_close(f.sum(0), features.sum(0))
        torch.testing.assert_close(to_dense(a, f, (4, 4, 4)), to_dense(b, g, (4, 4, 4)))

    def test_bounds_singleton_axis_and_empty_input(self):
        coords = torch.tensor([[-1.0, 0.0, 0.0], [2.0, 2.0, 3.0], [0.0, 1.0, 1.0]])
        features = torch.tensor([[1.0], [2.0], [3.0]])
        (indices, values) = voxelize(coords, features, (1, 3, 4))
        self.assertTrue((indices[:, 1:] >= 0).all())
        self.assertTrue((indices[:, 1:] < torch.tensor([1, 3, 4])).all())
        torch.testing.assert_close(values.sum(0), features.sum(0))
        (indices, values) = voxelize(torch.empty(0, 3), torch.empty(0, 2), (2, 3, 4))
        self.assertEqual(tuple(indices.shape), (0, 4))
        self.assertEqual(tuple(values.shape), (0, 2))

    def test_hard_quantization_negative_control(self):
        predictor = nn.Linear(3, 3).double()
        coords = predictor(torch.ones(2, 3, dtype=torch.double))
        features = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        indices = torch.cat(
            [torch.zeros(2, 1, dtype=torch.double), coords], dim=1
        ).int()
        loss = (features * (indices[:, 1:2].double() + 2)).square().sum()
        loss.backward()
        self.assertIsNone(predictor.weight.grad)
        self.assertIsNone(predictor.bias.grad)
        self.assertIsNotNone(features.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
