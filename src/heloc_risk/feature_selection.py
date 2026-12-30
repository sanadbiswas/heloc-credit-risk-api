"""Feature selection with the target-permutation test."""

import numpy as np
from sklearn.utils import Tags
from xgb_feature_significance import REAL_DATA_XGB_PARAMS, TargetPermutationSelector

from heloc_risk.config import ALPHA, N_PERMUTATIONS, RANDOM_STATE


class SignificantFeatureSelector(TargetPermutationSelector):
    """Keep features that pass the permutation test and are used by the model.

    A feature that no tree uses has zero gain in the real fit and in every shuffled
    fit. Its p-value is then 0, which looks significant, so it is removed here.
    """

    def __init__(
        self,
        alpha: float = ALPHA,
        *,
        n_permutations: int = N_PERMUTATIONS,
        random_state: int = RANDOM_STATE,
    ) -> None:
        super().__init__(
            alpha=alpha,
            task="classification",
            params=REAL_DATA_XGB_PARAMS,
            n_permutations=n_permutations,
            random_state=random_state,
        )

    def _get_support_mask(self) -> np.ndarray:
        """Combine the parent's rule with the zero-gain rule."""
        used = self.result_.observed_importance.to_numpy() > 0
        return super()._get_support_mask() & used

    def __sklearn_tags__(self) -> Tags:
        """Tell scikit-learn that missing values are allowed (XGBoost handles them)."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
