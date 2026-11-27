import unittest

import torch

from gauda.utils.adaptive_sampling import calculate_class_weights
from gauda.utils.phiseg import classwise_dice


class ClasswiseDiceTests(unittest.TestCase):
    def test_absent_class_is_undefined(self):
        dice = classwise_dice(
            intersections=torch.tensor([4.0, 0.0, 0.0]),
            prediction_sizes=torch.tensor([5.0, 0.0, 2.0]),
            target_sizes=torch.tensor([5.0, 0.0, 0.0]),
        )

        torch.testing.assert_close(dice[[0, 2]], torch.tensor([0.8, 0.0]))
        self.assertTrue(torch.isnan(dice[1]))

    def test_integer_counts_produce_floating_point_dice(self):
        dice = classwise_dice(
            intersections=torch.tensor([1, 0]),
            prediction_sizes=torch.tensor([1, 0]),
            target_sizes=torch.tensor([1, 0]),
        )

        self.assertTrue(dice.is_floating_point())
        self.assertEqual(dice[0].item(), 1.0)
        self.assertTrue(torch.isnan(dice[1]))


class AdaptiveSamplingWeightTests(unittest.TestCase):
    def test_undefined_classes_receive_no_weight(self):
        weights = calculate_class_weights(torch.tensor([0.8, torch.nan, 0.2]))

        torch.testing.assert_close(weights, torch.tensor([0.2, 0.0, 0.8]))

    def test_perfect_supported_classes_are_uniform_without_absent_classes(self):
        weights = calculate_class_weights(torch.tensor([1.0, torch.nan, 1.0]))

        torch.testing.assert_close(weights, torch.tensor([0.5, 0.0, 0.5]))


if __name__ == "__main__":
    unittest.main()
