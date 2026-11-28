import unittest

import torch

from HierarchicalSampler import HierarchicalSampler


class HierarchicalSamplerTests(unittest.TestCase):
    def test_zero_weights_give_uniform_quantiles(self):
        t = torch.arange(4, dtype=torch.float64)
        result = HierarchicalSampler(4).sample(t, torch.zeros_like(t), randomized=False)
        expected = t.new_tensor([0, 0.75, 1, 1.25, 1.75, 2, 2.25, 3])
        torch.testing.assert_close(result, expected)

    def test_samples_concentrate_in_high_weight_interval(self):
        torch.manual_seed(42)
        t = torch.arange(4, dtype=torch.float32)
        result = HierarchicalSampler(4096).sample(t, torch.tensor([0., 1., 0., 0.]))
        fraction = ((result >= 0.5) & (result <= 1.5)).float().mean()
        self.assertGreater(fraction.item(), 0.99)

    def test_terminal_weight_is_ignored_and_sampling_is_detached(self):
        t = torch.arange(4, dtype=torch.float32, requires_grad=True)
        a = torch.tensor([0., 2., 1., 0.], requires_grad=True)
        b = torch.tensor([100., 2., 1., 100.])
        sampler = HierarchicalSampler(8)
        result = sampler.sample(t, a, randomized=False)
        torch.testing.assert_close(result, sampler.sample(t, b, randomized=False))
        self.assertFalse(result.requires_grad)

    def test_batch_matches_individual_rays(self):
        t = torch.tensor([[0., 1., 2., 3.], [2., 3., 4., 5.]])
        weights = torch.tensor([[0., 2., 1., 0.], [0., 1., 4., 0.]])
        sampler = HierarchicalSampler(8)
        batched = sampler.sample(t, weights, randomized=False)
        expected = torch.stack([sampler.sample(x, w, randomized=False)
                                for x, w in zip(t, weights)])
        torch.testing.assert_close(batched, expected)


if __name__ == "__main__":
    unittest.main()
