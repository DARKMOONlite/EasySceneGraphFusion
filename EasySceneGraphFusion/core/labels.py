"""Normalised candidate distributions shared by objects and relationships."""

from math import fsum, isclose, isfinite
from numbers import Real


def normalise_scores(scores: dict[str, float] | str) -> dict[str, float]:
    """Accept legacy strings or nonnegative scores; normalise supplied mass."""
    if isinstance(scores, str):
        scores = {scores: 1.0}
    if not isinstance(scores, dict):
        raise ValueError("Labels and predicates must be strings or score dictionaries.")
    candidates: dict[str, list[float]] = {}
    for label, score in scores.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Candidate labels must be nonempty strings.")
        if isinstance(score, bool) or not isinstance(score, Real):
            raise ValueError("Candidate scores must be finite, nonnegative numbers.")
        try:
            score = float(score)
        except (OverflowError, ValueError) as exc:
            raise ValueError("Candidate scores must be finite, nonnegative numbers.") from exc
        if not isfinite(score) or score < 0:
            raise ValueError("Candidate scores must be finite, nonnegative numbers.")
        if score > 0:
            candidates.setdefault(label.strip().lower(), []).append(score)
    if not candidates:
        raise ValueError("At least one candidate must have a positive score.")
    scale = max(1.0, max(score for values in candidates.values() for score in values))
    totals = {
        label: fsum(score / scale for score in candidates[label])
        for label in sorted(candidates)
    }
    total = fsum(totals.values())
    # Preserve probabilities across JSON round trips and dataclass replacements.
    if isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-15):
        total = 1.0
    return {
        label: score / total
        for label, score in totals.items() if score > 0
    }


def distribution_overlap(a: dict[str, float], b: dict[str, float]) -> float:
    """Return shared probability mass, with identical distributions scoring one."""
    if a == b:
        return 1.0
    # this computes the shared probability mass between two distributions
    return min(1.0, fsum(min(score, b.get(label, 0.0)) for label, score in a.items())) # Sum of shared probability mass, capped at 1.0


def merge_scores(
    distributions: list[dict[str, float]], weights: list[float],
) -> dict[str, float]:
    """Average a whole matched group, weighted by detection confidence."""
    if any(not isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Fusion confidences must be finite and nonnegative.")
    scale = max(weights)
    weights = [weight / scale for weight in weights] if scale else [1.0] * len(weights)
    labels = sorted({label for scores in distributions for label in scores})
    return normalise_scores({
        label: fsum(scores.get(label, 0.0) * weight for scores, weight in zip(distributions, weights))
        for label in labels
    })
