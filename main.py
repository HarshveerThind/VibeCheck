from vibe_bayes import NaiveBayesActivities
from vibe_agent import VibeAgent


def ask_choice(prompt, options):
    """
    Show a numbered menu and return the chosen string.
    """
    while True:
        print(prompt)
        for i, opt in enumerate(options, start=1):
            print(f"{i}. {opt}")
        choice = input("Enter number: ").strip()
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(options):
                return options[idx - 1]
        print("Invalid choice, try again.\n")


def build_numeric_context(mood, weather, temp, setting, budget, time_of_day, group_size):
    # Map labels to 0 to 10 scores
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
        "mood": mood_map[mood],
        "weather": weather_map[weather],
        "temperature": temp_map[temp],
        "setting": setting_map[setting],
        "budget": budget_map[budget],
        "time_of_day": time_map[time_of_day],
        "group_size": group_map[group_size],
    }


def build_discrete_context(mood, weather, time_of_day, budget, setting, temp, group_size):
    """
    These must match the column names and values in vibe_data.csv.
    """
    return {
        "Mood": mood,
        "Weather": weather,
        "Time": time_of_day,
        "Budget": budget,
        "Setting": setting,
        "Temperature": temp,
        "GroupSize": group_size,
    }


def main():
    bayes = NaiveBayesActivities("vibe_data.csv")
    agent = VibeAgent(bayes_module=bayes, alpha=0.6)

    print("Welcome to VibeCheck!")
    print("Answer a few questions and I will suggest an activity.\n")

    mood = ask_choice(
        "How are you feeling right now?",
        ["Tired", "Lazy", "Neutral", "Energetic", "Social", "Adventurous"],
    )

    weather = ask_choice(
        "What is the weather like?",
        ["Sunny", "Cloudy", "Rainy", "Snowy"],
    )

    temp = ask_choice(
        "What is the temperature like?",
        ["Cold", "Mild", "Warm"],
    )

    setting = ask_choice(
        "Do you prefer being indoors or outdoors?",
        ["Indoor", "Either", "Outdoor"],
    )

    budget = ask_choice(
        "What is your budget level?",
        ["Low", "Medium", "High"],
    )

    time_of_day = ask_choice(
        "What time of day is it?",
        ["Morning", "Afternoon", "Evening", "Night"],
    )

    group_size = ask_choice(
        "How many people are you with?",
        ["Solo", "Small", "Large"],
    )

    numeric_context = build_numeric_context(
        mood, weather, temp, setting, budget, time_of_day, group_size
    )

    discrete_context = build_discrete_context(
        mood, weather, time_of_day, budget, setting, temp, group_size
    )

    # Loop suggestions until user is happy or they exit
    rejected = set()

    while True:
        _, scores = agent.recommend(numeric_context, discrete_context)
        candidates = sorted(scores.items(), key=lambda x: -x[1])

        activity = None
        for a, _ in candidates:
            if a not in rejected:
                activity = a
                break

        if activity is None:
            print("\nI have no new activities left to suggest for this context.")
            break

        print("\nSuggested activity:", activity)

        # Only print top 10 ranked options
        print("\nTop 10 activities (higher is better):")
        top_candidates = candidates[:10]
        for a, s in top_candidates:
            mark = " (rejected)" if a in rejected else ""
            print(f"  {a}: {s:.3f}{mark}")

        resp = input(
            "\nDo you like this suggestion? "
            "(y = yes, n = suggest something else, q = quit): "
        ).strip().lower()

        if resp in ("y", "yes"):
            agent.apply_feedback(activity, True)
            print("Nice, enjoy your activity.")
            break
        elif resp in ("n", "no"):
            agent.apply_feedback(activity, False)
            rejected.add(activity)
            if len(rejected) == len(scores):
                print("\nYou have rejected all possible activities for this context.")
                break
            print("Ok, I will try another idea.\n")
            continue
        elif resp in ("q", "x", "exit"):
            print("Exiting without choosing an activity.")
            break
        else:
            print("Input not understood, exiting.")
            break


    print("\nThanks for using VibeCheck.")


if __name__ == "__main__":
    main()
