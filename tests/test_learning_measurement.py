"""Tests for learner self-measurement."""
import unittest

from core.learning_measurement import (
    AssessmentResponse,
    compare_measurements,
    measure_learning,
)


class LearningMeasurementTests(unittest.TestCase):
    def test_reports_accuracy_confidence_and_topic_breakdown(self):
        report = measure_learning([
            AssessmentResponse("q1", "Algebra", True, 5),
            AssessmentResponse("q2", "Algebra", False, 4),
            AssessmentResponse("q3", "Geometry", True, 3),
        ])

        self.assertEqual(report.questions, 3)
        self.assertEqual(report.correct, 2)
        self.assertAlmostEqual(report.accuracy, 2 / 3)
        self.assertAlmostEqual(report.average_confidence, (1 + .75 + .5) / 3)
        self.assertAlmostEqual(
            report.confidence_accuracy_gap,
            report.average_confidence - report.accuracy,
        )
        self.assertEqual([topic.topic for topic in report.topics], ["Algebra", "Geometry"])
        self.assertAlmostEqual(report.topics[0].accuracy, .5)
        self.assertAlmostEqual(report.topics[1].accuracy, 1.0)

    def test_empty_assessment_is_rejected(self):
        with self.assertRaises(ValueError):
            measure_learning([])

    def test_invalid_confidence_is_rejected(self):
        with self.assertRaises(ValueError):
            AssessmentResponse("q1", "Algebra", True, 6)

    def test_comparison_reports_change_without_claiming_causation(self):
        before = measure_learning([AssessmentResponse("q1", "Algebra", False, 2)])
        after = measure_learning([
            AssessmentResponse("q2", "Algebra", True, 4),
            AssessmentResponse("q3", "Algebra", True, 4),
        ])
        change = compare_measurements(before, after)

        self.assertAlmostEqual(change.accuracy_change, 1.0)
        self.assertEqual(change.previous_questions, 1)
        self.assertEqual(change.current_questions, 2)


if __name__ == "__main__":
    unittest.main()
