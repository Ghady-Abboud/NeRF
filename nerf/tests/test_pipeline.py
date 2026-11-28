import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from PositionalEncoder import PositionalEncoder
from RayGenerator import RayGenerator
from VolumeRenderer import VolumeRenderer
from nerf import ENCODING_VERSION, load_checkpoint, psnr, create_models, generate_rays, orbit_pose, render_image, render_rays


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.config = {"width": 16, "coarse_samples": 4, "fine_samples": 3,
                       "near": 2., "far": 6.}

    def test_tensor_encoding_matches_existing_numpy_encoder(self):
        points = np.array([[0.1, 0.2, -0.3], [0.4, -0.2, 0.6]], dtype=np.float64)
        expected = np.stack([PositionalEncoder(p, 10).encode() for p in points])
        actual = PositionalEncoder.encode_tensor(torch.from_numpy(points), 10)
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-12)

    def test_encoding_matches_released_nerf_formula(self):
        points = torch.tensor([[0.1, 0.2, -0.3]], dtype=torch.float64)
        for levels, dimension in ((10, 63), (4, 27)):
            expected = torch.cat([points] + [fn(points * (2 ** k))
                                 for k in range(levels)
                                 for fn in (torch.sin, torch.cos)], dim=-1)
            actual = PositionalEncoder.encode_tensor(points, levels)
            self.assertEqual(actual.shape, (1, dimension))
            torch.testing.assert_close(actual, expected)
            np.testing.assert_allclose(PositionalEncoder(points[0].numpy(), levels).encode(),
                                       expected[0].numpy(), atol=1e-12)

    def test_positions_two_units_apart_remain_distinguishable(self):
        points = torch.tensor([[0.1, 0.2, -0.5], [0.1, 0.2, 1.5]])
        encoded = PositionalEncoder.encode_tensor(points, 10)
        torch.testing.assert_close(encoded[:, :3], points)
        self.assertFalse(torch.allclose(encoded[0], encoded[1]))

    def test_checkpoint_encoding_compatibility(self):
        with patch("nerf.torch.load", return_value={"config": {}}):
            with self.assertRaisesRegex(ValueError, "Start a fresh run"):
                load_checkpoint("old.pt")
        checkpoint = {"config": {"encoding": ENCODING_VERSION}}
        with patch("nerf.torch.load", return_value=checkpoint):
            self.assertIs(load_checkpoint("new.pt"), checkpoint)

    def test_psnr_for_normalized_rgb(self):
        self.assertAlmostEqual(psnr(0.01), 20.)
        self.assertAlmostEqual(psnr(0.001), 30.)
        self.assertAlmostEqual(psnr(0.005) - psnr(0.01), 3.0102999566)

    def test_ray_generation_matches_existing_class(self):
        pose = orbit_pose(0.7, 4., math.radians(30), torch.device("cpu"))
        generator = RayGenerator(0.7, {0: (np.zeros((8, 8, 4)), pose.numpy())})
        pixels = torch.tensor([[4., 4.], [1., 6.]])
        origins, directions = generate_rays(pixels, pose, 8, 8, generator.calc_focal_length())
        for index, pixel in enumerate(pixels):
            origin, direction = generator.generate_ray(pixel.numpy(), pose.numpy())
            np.testing.assert_allclose(origins[index].numpy(), origin, atol=1e-6)
            np.testing.assert_allclose(directions[index].numpy(), direction, atol=1e-6)
        # The center ray points at the origin, with an orthonormal right-handed pose.
        torch.testing.assert_close(origins[0] + 4 * directions[0], torch.zeros(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(pose[:3, :3].T @ pose[:3, :3], torch.eye(3))
        self.assertAlmostEqual(torch.linalg.det(pose[:3, :3]).item(), 1., places=6)

    def test_batched_renderer_matches_single_ray(self):
        raw = torch.randn(3, 4, 4)
        t = torch.arange(4.).expand(3, -1)
        directions = torch.randn(3, 3)
        renderer = VolumeRenderer(white_background=True)
        batch = renderer.render(raw, t, directions)
        for i in range(3):
            single = renderer.render(raw[i], t[i], directions[i])
            for key in single:
                torch.testing.assert_close(batch[key][i], single[key])

    def test_fine_loss_does_not_backpropagate_through_coarse_sampling(self):
        coarse, fine = create_models(self.config, torch.device("cpu"))
        with torch.no_grad():
            for model in (coarse, fine):
                model.density_head.weight.zero_()
                model.density_head.bias.fill_(0.3)
        origins = torch.tensor([[0., 0., 4.], [1., 0., 4.]])
        directions = torch.tensor([[0., 0., -1.], [-0.1, 0., -1.]])
        c, f = render_rays(coarse, fine, origins, directions, self.config, point_chunk=5)
        f["rgb"].square().mean().backward()
        self.assertTrue(all(p.grad is None for p in coarse.parameters()))
        self.assertGreater(fine.color_head.weight.grad.abs().sum().item(), 0.)
        c["rgb"].square().mean().backward()
        self.assertGreater(coarse.color_head.weight.grad.abs().sum().item(), 0.)

    def test_render_is_repeatable_across_chunk_sizes(self):
        coarse, fine = create_models(self.config, torch.device("cpu"))
        pose = orbit_pose(0., 4., 0.5, torch.device("cpu"))
        a = render_image(coarse, fine, pose, 3, 3, 4., self.config,
                         ray_chunk=2, point_chunk=5)
        b = render_image(coarse, fine, pose, 3, 3, 4., self.config,
                         ray_chunk=9, point_chunk=100)
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
