"""abkit: a small, tested toolkit for designing and analysing A/B tests."""
from .cuped import CupedResult, cuped_adjust, cuped_test
from .decision import DONT_SHIP, INCONCLUSIVE, INVESTIGATE, SHIP, Decision, decide
from .design import (
    duration_days,
    mde_means,
    mde_proportions,
    power_proportions,
    sample_size_means,
    sample_size_proportions,
)
from .inference import (
    TestResult,
    bootstrap_test,
    holm_adjust,
    results_frame,
    standardized_mean_difference,
    two_proportion_test,
    welch_test,
)
from .sequential import (
    obf_spending,
    obrien_fleming_boundaries,
    peeking_curve,
    sequential_fpr,
    simulate_peeking,
    z_path_from_data,
)
from .srm import SRMResult, srm_test

__version__ = "1.0.0"
