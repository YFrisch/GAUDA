import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def calculate_class_weights(dice_scores: torch.Tensor) -> torch.Tensor:
    """
    Calculate weights for each class based on their Dice scores.

    This function inverts the Dice scores (as lower Dice scores indicate poorer performance)
    and then normalizes these inverted scores to ensure they fall in the [0, 1] range.
    A small constant is added during inversion to avoid division by zero.

    Args:
        dice_scores (torch.Tensor): A tensor containing Dice scores for each class.
                                    Expected shape is (num_classes,). NaN denotes
                                    a class unsupported by validation data.

    Returns:
        torch.Tensor: A tensor of normalized weights for each class. Higher weight
                      for lower Dice score; unsupported classes receive zero weight.
    """
    finite = torch.isfinite(dice_scores)
    if not finite.any():
        return torch.full_like(dice_scores, 1.0 / len(dice_scores))

    # Unsupported classes carry no evidence of poor performance and therefore
    # receive no adaptive-sampling weight.
    inverted_scores = torch.zeros_like(dice_scores)
    inverted_scores[finite] = (1.0 - dice_scores[finite]).clamp_min(0)

    denominator = inverted_scores.sum()
    if denominator <= 0:
        inverted_scores[finite] = 1.0 / finite.sum()
        return inverted_scores
    return inverted_scores / denominator


def aggregate_sample_weights(class_weights: torch.Tensor, train_ds: Dataset) -> list[float]:
    """
    Aggregate weights for each sample in the training dataset based on the weights of the classes present in each sample.

    This function computes the weight of each sample as the average of the weights of the classes
    present in that sample. The class weights are provided as input.

    Args:
        class_weights (torch.Tensor): A tensor of weights for each class. Expected shape is (num_classes,).
        train_ds: The training dataset object which must have an attribute 'unique_classes_per_sample'
                  that is a list of lists, where each inner list contains the unique class indices present in the
                  corresponding sample.

    Returns:
        List[float]: A list of aggregated weights for each sample in the training dataset.
    """
    sample_weights = []
    for class_list in tqdm(train_ds.unique_classes_per_sample, desc="Aggregating sample weights"):
        valid_classes = [
            int(cls) for cls in class_list if 0 <= int(cls) < len(class_weights)
        ]
        if not valid_classes:
            weight = 1.0 / len(train_ds)
        else:
            weight = sum(class_weights[cls].item() for cls in valid_classes) / len(valid_classes)
        sample_weights.append(weight)
    return sample_weights
