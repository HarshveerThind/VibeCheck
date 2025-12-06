# evaluate_vibecheck.py

import csv
import random
from collections import defaultdict

from vibe_bayes import NaiveBayesActivities
from vibe_agent import VibeAgent


def build_numeric_context_row(row):
    mood_map = {
        "Tired": 0,
        "Lazy": 0,
        "Neutral": 5,
        "Energetic": 7,
        "Social": 8,
        "Adventurous": 10,
    }

    weather_map = {
        "Sunny": 0,
        "Cloudy": 3,
        "Rainy": 6,
        "Snowy": 10,
    }

    temp_map = {
        "Cold": 0,
        "Mild": 5,
        "Warm": 10,
    }

    setting_map = {
        "Indoor": 0,
        "Either": 5,
        "Outdoor": 10,
    }

    budget_map = {
        "Low": 0,
        "Medium": 5,
        "High": 10,
    }

    time_map = {
        "Morning": 0,
        "Afternoon": 4,
        "Evening": 7,
        "Night": 10,
    }

    group_map = {
        "Solo": 0,
        "Small": 5,
        "Large": 10,
    }

    return {
        "mood": mood_map[row["Mood"]],
        "weather": weather_map[row["Weather"]],
        "temperature": temp_map[row["Temperature"]],
        "setting": setting_map[row["Setting"]],
        "budget": budget_map[row["Budget"]],
        "time_of_day": time_map[row["Time"]],
        "group_size": group_map[row["GroupSize"]],
    }


def build_discrete_context_row(row):
    return {
        "Mood": row["Mood"],
        "Weather": row["Weather"],
        "Time": row["Time"],
        "Budget": row["Budget"],
        "Setting": row["Setting"],
        "Temperature": row["Temperature"],
        "GroupSize": row["GroupSize"],
    }


def load_rows(path="vibe_data.csv"):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def train_test_split(rows, train_ratio=0.7):
    random.shuffle(rows)
    n = len(rows)
    n_train = int(train_ratio * n)
    train_rows = rows[:n_train]
    test_rows = rows[n_train:]
    return train_rows, test_rows


def main():
    random.seed(0)

    all_rows = load_rows("vibe_data.csv")
    train_rows, test_rows = train_test_split(all_rows, train_ratio=0.7)

    # train Bayes from rows, no extra CSV
    bayes = NaiveBayesActivities(rows=train_rows)

    agent = VibeAgent(bayes_module=bayes, alpha=0.6)

    # ignore stored feedback so eval is clean
    for a in agent.activities:
        agent.activity_weights[a] = 1.0

    activity_cat_map = agent.activity_category_map

    # activity level metrics
    total = 0
    correct = 0
    TP = defaultdict(int)
    FP = defaultdict(int)
    FN = defaultdict(int)

    # category level metrics
    total_cat = 0
    correct_cat = 0
    TP_cat = defaultdict(int)
    FP_cat = defaultdict(int)
    FN_cat = defaultdict(int)

    for row in test_rows:
        total += 1
        true_act = row["Activity"]

        numeric_context = build_numeric_context_row(row)
        discrete_context = build_discrete_context_row(row)

        _, scores = agent.recommend(numeric_context, discrete_context)
        pred_act = max(scores.items(), key=lambda x: x[1])[0]

        # activity level
        if pred_act == true_act:
            correct += 1
            TP[true_act] += 1
        else:
            FP[pred_act] += 1
            FN[true_act] += 1

        # category level
        true_cat = activity_cat_map.get(true_act)
        pred_cat = activity_cat_map.get(pred_act)

        if true_cat is None or pred_cat is None:
            continue

        total_cat += 1
        if pred_cat == true_cat:
            correct_cat += 1
            TP_cat[true_cat] += 1
        else:
            FP_cat[pred_cat] += 1
            FN_cat[true_cat] += 1

    # activity metrics
    accuracy = correct / total if total > 0 else 0.0

    activities = sorted(set(row["Activity"] for row in test_rows))
    precisions = []
    recalls = []

    for a in activities:
        tp = TP[a]
        fp = FP[a]
        fn = FN[a]

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)

    macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0

    # category metrics
    cat_labels = sorted(
        set(activity_cat_map[a] for a in activities if activity_cat_map.get(a) is not None)
    )

    cat_precisions = []
    cat_recalls = []

    for c in cat_labels:
        tp = TP_cat[c]
        fp = FP_cat[c]
        fn = FN_cat[c]

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        cat_precisions.append(prec)
        cat_recalls.append(rec)

    cat_accuracy = correct_cat / total_cat if total_cat > 0 else 0.0
    macro_cat_precision = sum(cat_precisions) / len(cat_precisions) if cat_precisions else 0.0
    macro_cat_recall = sum(cat_recalls) / len(cat_recalls) if cat_recalls else 0.0

    print("Activity level metrics:")
    print(f"Overall accuracy:    {accuracy:.3f}")
    print(f"Macro precision:     {macro_precision:.3f}")
    print(f"Macro recall:        {macro_recall:.3f}")

    print("\nCategory level metrics:")
    print(f"Category accuracy:   {cat_accuracy:.3f}")
    print(f"Macro cat precision: {macro_cat_precision:.3f}")
    print(f"Macro cat recall:    {macro_cat_recall:.3f}")


if __name__ == "__main__":
    main()
