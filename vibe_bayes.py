# vibe_bayes.py

import csv
import math
from collections import defaultdict


FEATURE_NAMES = [
    "Mood",
    "Weather",
    "Time",
    "Budget",
    "Setting",
    "Temperature",
    "GroupSize",
]


class NaiveBayesActivities:
    """
    Simple multinomial Naive Bayes over activities.
    Can be constructed either from a CSV file or from a list of row dicts.
    """

    def __init__(self, csv_path=None, rows=None):
        # counts
        self.activities = set()
        self.class_counts = defaultdict(int)
        self.feature_counts = defaultdict(lambda: defaultdict(int))
        self.feature_value_sets = {f: set() for f in FEATURE_NAMES}
        self.total = 0

        if rows is not None:
            self._fit_from_rows(rows)
        elif csv_path is not None:
            self._fit_from_csv(csv_path)
        else:
            raise ValueError("Provide either csv_path or rows to NaiveBayesActivities.")

    def _fit_from_csv(self, csv_path):
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        self._fit_core(rows)

    def _fit_from_rows(self, rows):
        self._fit_core(rows)

    def _fit_core(self, rows):
        for row in rows:
            a = row["Activity"]
            self.activities.add(a)
            self.class_counts[a] += 1

            for feat in FEATURE_NAMES:
                val = row[feat]
                self.feature_value_sets[feat].add(val)
                key = (feat, val)
                self.feature_counts[key][a] += 1

        self.total = sum(self.class_counts.values())
        self.activities = sorted(self.activities)

    def _log_prob(self, num, den):
        return math.log(num / den)

    def posteriors(self, context_dict):
        """
        context_dict: {
          "Mood": "...",
          "Weather": "...",
          ...
          "GroupSize": "..."
        }
        Returns dict: {activity: P(activity | context)}
        """
        alpha = 1.0
        num_classes = len(self.activities)

        log_post = {}

        for a in self.activities:
            # prior P(a)
            logp = self._log_prob(
                self.class_counts[a] + alpha,
                self.total + alpha * num_classes,
            )

            # likelihood terms P(feat=value | a)
            for feat in FEATURE_NAMES:
                val = context_dict[feat]
                key = (feat, val)
                count = self.feature_counts[key][a]

                # number of distinct values for this feature (for smoothing)
                k_feat = max(1, len(self.feature_value_sets[feat]))
                logp += self._log_prob(
                    count + alpha,
                    self.class_counts[a] + alpha * k_feat,
                )

            log_post[a] = logp

        # convert log posteriors to probabilities
        max_log = max(log_post.values())
        probs = {}
        for a in log_post:
            probs[a] = math.exp(log_post[a] - max_log)
        norm = sum(probs.values())
        if norm == 0:
            # uniform fallback
            return {a: 1.0 / len(self.activities) for a in self.activities}

        return {a: v / norm for a, v in probs.items()}
