"""Standard answer quality evaluation metrics (Exact Match and Token F1) for Sprint 4.3.

Adheres strictly to the official HotpotQA (Yang et al., 2018) and SQuAD (Rajpurkar et al., 2016)
standard evaluation protocols:
- Text normalization: lowercasing, punctuation stripping, article removal ('a', 'an', 'the'), and whitespace normalization.
- Exact Match (EM): binary 1.0 / 0.0 matching after normalization.
- Token-level F1: multiset (Counter) token overlap computing precision, recall, and harmonic mean F1.
- Multi-reference support: computes max EM and max F1 across multiple valid reference answers.
- Edge case handling: empty predictions, empty references, and missing reference answers.
"""

from collections import Counter
from dataclasses import dataclass
import re
import string
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

METRIC_VERSION = "hotpotqa_squad_standard_v1"


def normalize_answer(s: Optional[str]) -> str:
    """Applies official standard HotpotQA/SQuAD normalization to an answer string.

    Steps:
    1. Lowercase text.
    2. Strip punctuation.
    3. Remove articles ('a', 'an', 'the').
    4. Collapse and trim whitespace.
    """
    if s is None:
        return ""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Computes exact match score between prediction and ground truth after normalization."""
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)

    if not norm_pred and not norm_gold:
        return 1.0
    if not norm_pred or not norm_gold:
        return 0.0

    return 1.0 if norm_pred == norm_gold else 0.0


def compute_token_f1(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """Computes token-level precision, recall, and F1 score using multiset token overlap.

    Returns:
        Tuple[float, float, float]: (f1, precision, recall)
    """
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)

    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()

    if not pred_tokens and not gold_tokens:
        return 1.0, 1.0, 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0, 0.0, 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return f1, precision, recall


@dataclass(frozen=True)
class AnswerMetricResult:
    """Immutable evaluation result for a single prediction against reference answers."""
    prediction: str
    normalized_prediction: str
    references: Tuple[str, ...]
    normalized_references: Tuple[str, ...]
    exact_match: float
    token_f1: float
    precision: float
    recall: float
    is_valid: bool
    warning: Optional[str] = None
    metric_version: str = METRIC_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to dictionary representation."""
        return {
            "prediction": self.prediction,
            "normalized_prediction": self.normalized_prediction,
            "references": list(self.references),
            "normalized_references": list(self.normalized_references),
            "exact_match": round(self.exact_match, 4),
            "token_f1": round(self.token_f1, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "is_valid": self.is_valid,
            "warning": self.warning,
            "metric_version": self.metric_version,
        }


def evaluate_answer(
    prediction: str,
    references: Union[str, Sequence[str]],
) -> AnswerMetricResult:
    """Evaluates a generated prediction against one or more reference answers.

    Takes maximum EM and maximum F1 across all provided references.

    Args:
        prediction: Generated answer string.
        references: Gold reference answer string or sequence of alternate reference strings.

    Returns:
        Immutable AnswerMetricResult.
    """
    # Normalize references to tuple of non-empty strings
    if isinstance(references, str):
        ref_list = [references] if references.strip() else []
    elif isinstance(references, (list, tuple, set)):
        ref_list = [r for r in references if r is not None and str(r).strip()]
    else:
        ref_list = []

    norm_pred = normalize_answer(prediction)

    if not ref_list:
        return AnswerMetricResult(
            prediction=prediction,
            normalized_prediction=norm_pred,
            references=(),
            normalized_references=(),
            exact_match=0.0,
            token_f1=0.0,
            precision=0.0,
            recall=0.0,
            is_valid=False,
            warning="MISSING_OR_EMPTY_REFERENCE",
        )

    norm_refs = [normalize_answer(r) for r in ref_list]

    best_em = 0.0
    best_f1 = 0.0
    best_prec = 0.0
    best_rec = 0.0

    for gold in ref_list:
        em = compute_exact_match(prediction, gold)
        f1, prec, rec = compute_token_f1(prediction, gold)

        if em > best_em:
            best_em = em
        if f1 > best_f1:
            best_f1 = f1
            best_prec = prec
            best_rec = rec

    # In case EM was 1.0 but best_f1 loop saw a different order
    if best_em == 1.0 and best_f1 < 1.0:
        best_f1 = 1.0
        best_prec = 1.0
        best_rec = 1.0

    return AnswerMetricResult(
        prediction=prediction,
        normalized_prediction=norm_pred,
        references=tuple(ref_list),
        normalized_references=tuple(norm_refs),
        exact_match=best_em,
        token_f1=best_f1,
        precision=best_prec,
        recall=best_rec,
        is_valid=True,
        warning=None,
    )
