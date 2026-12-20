"""Evidence-based learner self-measurement.

This module reports observable quiz performance and confidence calibration.
It deliberately does not label a learner as "mastered" from one score.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class AssessmentResponse:
    """One learner's response to a scored question."""

    question_id: str
    topic: str
    correct: bool
    confidence: int

    def __post_init__(self) -> None:
        if not self.question_id.strip():
            raise ValueError("question_id must not be empty")
        if not self.topic.strip():
            raise ValueError("topic must not be empty")
        if not isinstance(self.correct, bool):
            raise TypeError("correct must be a boolean")
        if isinstance(self.confidence, bool) or not 1 <= self.confidence <= 5:
            raise ValueError("confidence must be an integer from 1 to 5")


@dataclass(frozen=True)
class TopicMeasurement:
    topic: str
    questions: int
    correct: int
    accuracy: float


@dataclass(frozen=True)
class MeasurementReport:
    questions: int
    correct: int
    accuracy: float
    average_confidence: float
    confidence_accuracy_gap: float
    topics: tuple[TopicMeasurement, ...]


@dataclass(frozen=True)
class MeasurementChange:
    previous_accuracy: float
    current_accuracy: float
    accuracy_change: float
    previous_questions: int
    current_questions: int


def measure_learning(responses: Iterable[AssessmentResponse]) -> MeasurementReport:
    """Summarise observed accuracy and confidence, grouped by topic.

    Confidence is mapped linearly from 1..5 to 0..1. A positive
    confidence_accuracy_gap indicates confidence exceeds observed accuracy;
    a negative value indicates under-confidence. This is descriptive,
    not a psychometric diagnosis or a validated mastery score.
    """
    items = tuple(responses)
    if not items:
        raise ValueError("at least one assessment response is required")

    correct = sum(item.correct for item in items)
    accuracy = correct / len(items)
    mean_confidence = sum((item.confidence - 1) / 4 for item in items) / len(items)

    grouped: dict[str, list[bool]] = defaultdict(list)
    for item in items:
        grouped[item.topic.strip()].append(item.correct)

    topics = tuple(
        TopicMeasurement(
            topic=topic,
            questions=len(results),
            correct=sum(results),
            accuracy=sum(results) / len(results),
        )
        for topic, results in sorted(grouped.items())
    )

    return MeasurementReport(
        questions=len(items),
        correct=correct,
        accuracy=accuracy,
        average_confidence=mean_confidence,
        confidence_accuracy_gap=mean_confidence - accuracy,
        topics=topics,
    )


def compare_measurements(
    previous: MeasurementReport, current: MeasurementReport
) -> MeasurementChange:
    """Compare two reports without implying causation."""
    return MeasurementChange(
        previous_accuracy=previous.accuracy,
        current_accuracy=current.accuracy,
        accuracy_change=current.accuracy - previous.accuracy,
        previous_questions=previous.questions,
        current_questions=current.questions,
    )
