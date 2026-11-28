import math
import unittest

import torch

from Nerf import NeRF
from VolumeRenderer import VolumeRenderer


class VolumeRendererTests(unittest.TestCase):
    def setUp(self):
        self.t_values = torch.tensor([2.0, 3.0], dtype=torch.float64)
        self.direction = torch.tensor([0.0, 0.0, -2.0], dtype=torch.float64)

    def test_empty_space_uses_background(self):
        raw = torch.zeros(2, 4, dtype=torch.float64)
        for white in (False, True):
            result = VolumeRenderer(white_background=white).render(
                raw, self.t_values, self.direction
            )
            torch.testing.assert_close(result["rgb"], raw.new_full((3,), float(white)))
            self.assertEqual(result["opacity"].item(), 0.0)

    def test_half_opaque_sample_with_nonunit_direction(self):
        raw = torch.zeros(2, 4, dtype=torch.float64)
        # Distance is 1 * ||d|| = 2, giving alpha = 1 - exp(-log(2)).
        raw[0, 3] = math.log(2) / 2
        result = VolumeRenderer().render(raw, self.t_values, self.direction)
        torch.testing.assert_close(result["weights"], raw.new_tensor([0.5, 0.0]))
        torch.testing.assert_close(result["rgb"], raw.new_full((3,), 0.25))
        self.assertAlmostEqual(result["depth"].item(), 1.0)

    def test_front_sample_attenuates_back_sample(self):
        raw = torch.zeros(2, 4, dtype=torch.float64)
        raw[:, 3] = math.log(2) / 2
        raw[1, :3] = math.log(3)  # sigmoid(log(3)) = 0.75
        result = VolumeRenderer().render(raw, self.t_values, self.direction)
        torch.testing.assert_close(result["weights"], raw.new_tensor([0.5, 0.5]))
        torch.testing.assert_close(result["rgb"], raw.new_full((3,), 0.625))

    def test_one_sample_and_half_precision(self):
        raw = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float16)
        result = VolumeRenderer().render(
            raw, self.t_values[:1].half(), self.direction.half()
        )
        torch.testing.assert_close(result["rgb"], torch.full((3,), 0.5))
        self.assertTrue(torch.isfinite(result["weights"]).all())

    def test_rendering_gradients_match_finite_differences(self):
        raw = torch.tensor(
            [[0.2, -0.4, 0.6, 0.4], [-0.1, 0.3, 0.5, -0.5]],
            dtype=torch.float64,
            requires_grad=True,
        )
        renderer = VolumeRenderer(white_background=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda predictions: renderer.render(
                predictions, self.t_values, self.direction
            )["rgb"],
            (raw,),
        ))

    def test_gradients_reach_nerf(self):
        model = NeRF()
        # Ensure active density ReLU so the check does not depend on initialization.
        with torch.no_grad():
            model.density_head.weight.zero_()
            model.density_head.bias.fill_(0.5)
        raw = model(torch.zeros(2, 63), torch.zeros(2, 27))
        result = VolumeRenderer().render(
            raw, self.t_values.float(), self.direction.float()
        )
        result["rgb"].square().sum().backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(model.color_head.weight.grad.abs().sum().item(), 0.0)

    def test_rejects_unsorted_samples(self):
        with self.assertRaisesRegex(ValueError, "near to far"):
            VolumeRenderer().render(
                torch.zeros(2, 4), self.t_values.flip(0), self.direction
            )


if __name__ == "__main__":
    unittest.main()
