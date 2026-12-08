import unittest
import numpy as np
import torch
from pcdet.utils.voxel_order import canonical_permutation


class VoxelOrderTest(unittest.TestCase):
    def test_sender_receiver_order_and_attribute_pairing(self):
        coords = torch.tensor(
            [[2, 1, 0], [0, 1, 1], [1, 0, 0], [0, 0, 1]], dtype=torch.int32
        )
        attributes = torch.tensor([[20.0], [30.0], [40.0], [50.0]])
        order = canonical_permutation(coords)
        sorted_coords, sorted_attributes = coords[order], attributes[order]
        decoded = coords.numpy()[[2, 0, 3, 1]]
        received_order = np.lexsort((decoded[:, 0], decoded[:, 1], decoded[:, 2]))
        np.testing.assert_array_equal(decoded[received_order], sorted_coords.numpy())
        for coordinate, feature in zip(
            sorted_coords.tolist(), sorted_attributes.tolist()
        ):
            original = coords.tolist().index(coordinate)
            self.assertEqual(feature, attributes[original].tolist())

    def test_invalid_coordinates_and_empty(self):
        self.assertEqual(
            len(canonical_permutation(torch.empty(0, 3, dtype=torch.int32))), 0
        )
        with self.assertRaises(ValueError):
            canonical_permutation(torch.tensor([[-1, 0, 0]]))
        with self.assertRaises(TypeError):
            canonical_permutation(torch.zeros(1, 3))
