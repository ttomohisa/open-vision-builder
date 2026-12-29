"""Offline D-FINE query diagnosis. Only the original ordered comparison gives a verdict."""
import numpy as np

from verify_detector import OUTPUT_SHAPES, TOLERANCES
from verify_detector_impact_export import compare


def _candidates(cpu: np.ndarray, browser: np.ndarray, name: str) -> np.ndarray:
    """CPU rows by browser rows. Match every component with compare()'s FP64 arithmetic."""
    reference = browser.astype(np.float64)
    limits = TOLERANCES[name]
    allowance = limits["atol"] + limits["rtol"] * np.abs(reference)
    return np.stack([np.all(np.abs(row - reference) <= allowance, axis=1)
                     for row in cpu.astype(np.float64)])


def _one_to_one(candidates: np.ndarray) -> bool:
    return bool(np.all(candidates.sum(axis=1) == 1) and np.all(candidates.sum(axis=0) == 1))


def diagnose(cpu: dict, browser: dict) -> dict:
    """Compare one pair of unbatched raw predictions, without sorting or changing the inputs."""
    for source, outputs in (("CPU", cpu), ("browser", browser)):
        for name, shape in OUTPUT_SHAPES.items():
            rows = outputs.get(name)
            if (not isinstance(rows, np.ndarray) or rows.shape != tuple(shape[1:])
                    or rows.dtype != np.float32 or not np.isfinite(rows).all()):
                raise ValueError(f"Expected finite {source} {name} FP32 rows of shape {shape[1:]}")

    ordered = compare(cpu, browser)
    if all(metric["passed"] for metric in ordered.values()):
        return {"ordered": ordered, "diagnostic": {"finding": "within_bounds_in_order"}}

    matches = {name: _candidates(cpu[name], browser[name], name) for name in OUTPUT_SHAPES}
    pairs = matches["logits"] & matches["boxes"]
    if not _one_to_one(pairs):
        # An intact box or logit vector can identify a partner only if neither suggests another.
        pairs = matches["logits"] | matches["boxes"]
        if not _one_to_one(pairs):
            return {"ordered": ordered, "diagnostic": {"finding": "inconclusive"}}

    actual, reference = np.nonzero(pairs)
    residuals = {name: int(np.count_nonzero(~mask[actual, reference])) for name, mask in matches.items()}
    return {"ordered": ordered, "diagnostic": {
        "finding": "residual" if any(residuals.values()) else "consistent_with_permutation",
        "movedQueries": int(np.count_nonzero(actual != reference)),
        "residualQueries": residuals,
    }}
