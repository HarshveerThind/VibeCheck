# generate_vibe_data.py
import csv
import random

random.seed(0)

MOODS = ["Tired", "Lazy", "Neutral", "Energetic", "Social", "Adventurous"]
WEATHERS = ["Sunny", "Cloudy", "Rainy", "Snowy"]
TIMES = ["Morning", "Afternoon", "Evening", "Night"]
BUDGETS = ["Low", "Medium", "High"]
SETTINGS = ["Indoor", "Either", "Outdoor"]
TEMPS = ["Cold", "Mild", "Warm"]
GROUPS = ["Solo", "Small", "Large"]

CHILL_INDOOR = [
    "Movie night", "Chill at home", "Board games", "Coffee shop",
    "Bookstore visit", "Art museum", "DIY cooking", "Spa day",
    "Arcade", "Video game session",
]

SOCIAL_INDOOR = [
    "Restaurant hangout", "Casual bar", "Dessert cafe", "Pub trivia night",
    "Club", "Karaoke",
]

INDOOR_EXPERIENCE = [
    "Bowling", "Mini golf", "Escape room", "Comedy show",
    "Paint workshop", "VR gaming lounge",
]

INDOOR_ACTIVE = [
    "Indoor rock climbing", "Basketball (indoor)", "Badminton",
    "Indoor swimming", "Trampoline park",
]

CHILL_OUTDOOR = [
    "Picnic", "Park meetup", "Beach day", "Farmers market",
    "Photo walk", "Walk",
]

OUTDOOR_ACTIVE = [
    "Outdoor sports", "Cycling",
]

ADVENTURE_OUTDOOR = [
    "Day trip", "Hiking", "Kayaking", "Go kart racing",
]

WINTER_OUTDOOR = [
    "Skiing", "Skating", "Snowshoeing",
]


def pick_activity(mood, weather, time, budget, setting, temp, group):
    # winter logic first
    if weather == "Snowy" and temp == "Cold" and setting == "Outdoor":
        return random.choice(WINTER_OUTDOOR)

    # chill indoor
    if setting == "Indoor" and time in ["Evening", "Night"] \
            and mood in ["Tired", "Lazy", "Neutral"]:
        return random.choice(CHILL_INDOOR)

    # social indoor
    if setting in ["Indoor", "Either"] and time in ["Evening", "Night"] \
            and mood in ["Social", "Energetic"] and budget in ["Medium", "High"]:
        return random.choice(SOCIAL_INDOOR)

    # indoor experience
    if setting == "Indoor" and time in ["Afternoon", "Evening"] \
            and mood in ["Neutral", "Social", "Energetic"]:
        return random.choice(INDOOR_EXPERIENCE)

    # active indoor
    if setting == "Indoor" and mood in ["Energetic", "Adventurous"] \
            and temp in ["Mild", "Warm"]:
        return random.choice(INDOOR_ACTIVE)

    # chill outdoor
    if setting in ["Outdoor", "Either"] and weather in ["Sunny", "Cloudy"] \
            and temp in ["Mild", "Warm"] and time in ["Morning", "Afternoon", "Evening"]:
        return random.choice(CHILL_OUTDOOR)

    # outdoor active
    if setting == "Outdoor" and weather in ["Sunny", "Cloudy"] \
            and temp in ["Mild", "Warm"] and mood in ["Energetic", "Social"]:
        return random.choice(OUTDOOR_ACTIVE)

    # adventure outdoor
    if setting == "Outdoor" and weather in ["Sunny", "Cloudy"] \
            and temp in ["Mild", "Warm"] and mood == "Adventurous":
        return random.choice(ADVENTURE_OUTDOOR)

    # fallback: something reasonable
    return random.choice(
        CHILL_INDOOR
        + SOCIAL_INDOOR
        + INDOOR_EXPERIENCE
        + INDOOR_ACTIVE
        + CHILL_OUTDOOR
        + OUTDOOR_ACTIVE
        + ADVENTURE_OUTDOOR
        + WINTER_OUTDOOR
    )


def main():
    rows = []
    N = 10000  # size of dataset

    for _ in range(N):
        mood = random.choice(MOODS)
        # weight sunny more common than snowy
        weather = random.choices(WEATHERS, weights=[0.5, 0.2, 0.2, 0.1])[0]
        temp = random.choice(TEMPS)
        setting = random.choice(SETTINGS)
        budget = random.choice(BUDGETS)
        time = random.choice(TIMES)
        group = random.choice(GROUPS)

        activity = pick_activity(mood, weather, time, budget, setting, temp, group)

        rows.append({
            "Mood": mood,
            "Weather": weather,
            "Time": time,
            "Budget": budget,
            "Setting": setting,
            "Temperature": temp,
            "GroupSize": group,
            "Activity": activity,
        })

    with open("vibe_data.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Mood", "Weather", "Time", "Budget",
                "Setting", "Temperature", "GroupSize", "Activity",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
