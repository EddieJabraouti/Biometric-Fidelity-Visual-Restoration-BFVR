"""Checks for the selected Siamese encoder, its objective and diagnostics."""
import unittest

import torch

from src.criterion.benchmark import (
    diversity_loss, group_profile, match_candidates, motion_scores, probe_features,
    siamese_loss, spatial_code, within_frame_distances,
)
from src.criterion.geometry import change, matching_shift, shifted_views
from src.preprocessing.clean_process import siamese_views
from src.upscale.encode_decode import EyeEncoder, eye_cells, eye_input


class SelectedEncoderTests(unittest.TestCase):
    def test_encoder_shape_and_parameter_count(self):
        model = EyeEncoder()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 7368)
        z = model(torch.randn(2, 1, 64, 64))
        self.assertEqual(tuple(z.shape), (2, 16, 16, 16))
        self.assertEqual(tuple(eye_cells(z).shape), (2, 16, 7, 12))

    def test_eye_cells_read_only_the_eye_grid(self):
        maps = torch.randn(4, 3, 16, 16, requires_grad=True)
        eye_cells(maps).square().mean().backward()
        centers = torch.arange(16) * 4
        expected = ((centers >= 10) & (centers < 38))[:, None] & ((centers >= 8) & (centers < 56))[None, :]
        torch.testing.assert_close(maps.grad.abs().sum((0, 1)) > 0, expected)

    def test_full_face_input_uses_whole_face(self):
        x = torch.rand(4, 3, 64, 64)
        changed = x.clone()
        changed[:, :, 48:] = 0
        self.assertEqual(tuple(eye_input(x).shape), (4, 1, 64, 64))
        self.assertFalse(torch.equal(eye_input(x), eye_input(changed)))

    def test_spatial_code_per_channel_normalisation(self):
        z = spatial_code(torch.randn(5, 8, 7, 9) * 3 + 2)
        torch.testing.assert_close(z.mean((2, 3)), torch.zeros(5, 8), atol=1e-6, rtol=0)
        torch.testing.assert_close(z.square().mean((2, 3)), torch.ones(5, 8), atol=1e-3, rtol=0)

    def test_siamese_loss_is_pairwise_mse_plus_diversity(self):
        z = torch.randn(5, 4, 16, 7, 12, requires_grad=True)
        pairs = torch.stack([(z[i] - z[j]).square().mean()
                             for i in range(5) for j in range(i)]).mean()
        expected = pairs + diversity_loss(z.mean(0))
        actual = siamese_loss(z)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(siamese_loss(z.flip(0)), actual)
        actual.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad.abs().flatten(1).sum(1) > 0).all())

    def test_agreement_only_loss_can_be_zero(self):
        frozen = torch.randn(1, 1, 16, 7, 12).expand(5, 6, -1, -1, -1)
        self.assertLess(siamese_loss(frozen, 0, 0).item(), 1e-10)
        self.assertGreater(siamese_loss(frozen).item(), 1)

    def test_within_frame_distances_match_explicit_pairs(self):
        views = torch.randn(7, 5, 16, 7, 12).transpose(0, 1)
        expected = torch.stack([(views[:, i] - views[:, j]).square().flatten(1).mean(1)
                                for i in range(7) for j in range(i + 1, 7)], 1)
        torch.testing.assert_close(within_frame_distances(views), expected)
        repeated = views[:, :1].expand_as(views)
        torch.testing.assert_close(within_frame_distances(repeated), torch.zeros_like(expected))

    def test_match_candidates_requires_strict_win(self):
        a = torch.randn(8, 12)
        result = match_candidates(a, a.clone())
        torch.testing.assert_close(result["pair"], torch.zeros(8))
        torch.testing.assert_close(result["retrieval"], torch.ones(8))

    def test_motion_scores_detect_signed_movement(self):
        signal = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])
        noise = torch.tensor([[0., .01, 0., 0.], [.01, 0., 0., 0.]])
        zero = torch.zeros_like(signal)
        scores = motion_scores(zero, signal, -signal, zero, noise, signal + noise)
        torch.testing.assert_close(scores["hit"], torch.ones(2))
        torch.testing.assert_close(scores["false_alarm"], torch.zeros(2))

    def test_probe_is_320_statistics_per_eye_grid(self):
        z = torch.randn(4, 16, 7, 12)
        d = probe_features(z)
        self.assertEqual(tuple(d.shape), (4, 320))
        self.assertTrue(torch.isfinite(d).all())

    def test_group_profile_uses_group_means(self):
        result = group_profile([0, 0, 1, 1, 1, 1], ["a", "a", "b", "c", "c", "c"])
        self.assertAlmostEqual(result["mean"], 2 / 3)
        self.assertAlmostEqual(result["p10"], .2)

    def test_siamese_views_keep_clean_order_and_distinct_effects(self):
        x = torch.rand(16, 3, 64, 64)

        def draw(labeled):
            return list(siamese_views(x, torch.Generator().manual_seed(529), labeled=labeled))

        views = torch.stack(draw(False))
        self.assertEqual(tuple(views.shape), (5, *x.shape))
        torch.testing.assert_close(views[0], x)
        torch.testing.assert_close(views, torch.stack(draw(False)))
        for i in range(5):
            for j in range(i):
                self.assertTrue((views[i] != views[j]).flatten(1).any(1).all())
        views, labels = zip(*draw(True))
        self.assertTrue((labels[0] == 0).all())
        self.assertTrue((torch.stack(labels).sort(0).values.diff(dim=0) > 0).all())

    def test_geometry_shifts_touch_only_eye_patches(self):
        gray = torch.rand(4, 1, 64, 64)
        mask = torch.zeros(4, 1, 64, 64)
        mask[:, :, 20:30, 20:30] = 1
        moved = [v for pair in shifted_views(gray, mask, torch.Generator().manual_seed(1)).values()
                 for v in pair if v is not None]
        for view in moved:
            torch.testing.assert_close(view * (1 - mask), gray * (1 - mask))
            self.assertFalse(torch.allclose(view, gray))

    def test_geometry_ratio_is_scale_invariant(self):
        a, b = torch.randn(8, 50), torch.randn(8, 50)
        base = change(a, b)
        torch.testing.assert_close(change(.01 * a, .01 * b), .01 * base)

    def test_matching_shift_interpolates_response_curve(self):
        curve = [.1, .2, .4, .8, 1., 1.1]
        self.assertAlmostEqual(matching_shift(.4, curve), 1)
        self.assertAlmostEqual(matching_shift(.6, curve), 1.5)
        self.assertEqual(matching_shift(2, curve), float("inf"))


if __name__ == "__main__":
    unittest.main()
