# vibe_agent.py
import os
import csv
from skfuzzy import control as ctrl
from fuzzy_engine import VibeFuzzyEngine


class VibeAgent:
    def __init__(self, bayes_module=None, alpha: float = 0.6):
        self.engine = VibeFuzzyEngine()
        self.bayes = bayes_module
        self.alpha = alpha

        self.category_systems = self._build_category_systems()
        self.activity_category_map = self._build_activity_category_map()

        if self.bayes is not None:
            self.activities = sorted(set(self.bayes.activities))
        else:
            self.activities = sorted(set(self.activity_category_map.keys()))

        # default weights
        self.activity_weights = {a: 1.0 for a in self.activities}
        self.lr = 0.1

        self._load_feedback_weights()

    # ---------- persistence helpers ----------

    def _feedback_path(self):
        return "vibe_feedback.csv"

    def _load_feedback_weights(self):
        path = self._feedback_path()
        if not os.path.exists(path):
            return
        try:
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    a = row.get("Activity")
                    w = row.get("Weight")
                    if a in self.activity_weights and w is not None:
                        try:
                            self.activity_weights[a] = float(w)
                        except ValueError:
                            pass
        except Exception:
            pass

    def _save_feedback_weights(self):
        path = self._feedback_path()
        try:
            with open(path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Activity", "Weight"])
                for a in self.activities:
                    writer.writerow([a, self.activity_weights.get(a, 1.0)])
        except Exception:
            pass

    # ---------- activity → category mapping ----------

    def _build_activity_category_map(self):
        return {
            # chill indoor
            "Movie night": "chill_indoor",
            "Chill at home": "chill_indoor",
            "Board games": "chill_indoor",
            "Coffee shop": "chill_indoor",
            "Bookstore visit": "chill_indoor",
            "Art museum": "chill_indoor",
            "DIY cooking": "chill_indoor",
            "Spa day": "chill_indoor",
            "Arcade": "chill_indoor",
            "Video game session": "chill_indoor",
            # social indoor
            "Restaurant hangout": "social_indoor",
            "Casual bar": "social_indoor",
            "Dessert cafe": "social_indoor",
            "Pub trivia night": "social_indoor",
            # late night
            "Club": "late_night_social",
            "Karaoke": "late_night_social",
            # indoor experiences
            "Bowling": "indoor_experience",
            "Mini golf": "indoor_experience",
            "Escape room": "indoor_experience",
            "Comedy show": "indoor_experience",
            "Paint workshop": "indoor_experience",
            "VR gaming lounge": "indoor_experience",
            # active indoor
            "Indoor rock climbing": "active_indoor",
            "Basketball (indoor)": "active_indoor",
            "Badminton": "active_indoor",
            "Indoor swimming": "active_indoor",
            "Trampoline park": "active_indoor",
            # chill outdoor
            "Picnic": "chill_outdoor",
            "Park meetup": "chill_outdoor",
            "Beach day": "chill_outdoor",
            "Farmers market": "chill_outdoor",
            "Photo walk": "chill_outdoor",
            "Walk": "chill_outdoor",
            # active outdoor
            "Cycling": "active_outdoor",
            "Outdoor sports": "active_outdoor",
            # adventure
            "Day trip": "adventure_outdoor",
            "Hiking": "adventure_outdoor",
            "Kayaking": "adventure_outdoor",
            "Go kart racing": "adventure_outdoor",
            # social outdoor
            "Outdoor concert": "social_outdoor",
            # winter
            "Skiing": "winter_outdoor",
            "Skating": "winter_outdoor",
            "Snowshoeing": "winter_outdoor",
        }

    # ---------- fuzzy category systems ----------

    def _build_category_systems(self):
        e = self.engine
        mood = e.mood
        weather = e.weather
        temp = e.temperature
        setting = e.setting
        budget = e.budget
        tod = e.time_of_day
        group = e.group_size
        suit = e.suitability

        systems = {}

        # chill_indoor
        rules = [
            ctrl.Rule(
                setting["indoor"]
                & (mood["lazy"] | mood["tired"] | mood["neutral"])
                & (tod["evening"] | tod["night"])
                & (budget["low"] | budget["medium"]),
                suit["high"],
            ),
            ctrl.Rule(
                setting["indoor"]
                & (weather["rainy"] | weather["snowy"] | weather["cloudy"]),
                suit["medium"],
            ),
        ]
        systems["chill_indoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # social_indoor
        rules = [
            ctrl.Rule(
                (setting["indoor"] | setting["either"])
                & mood["social"]
                & (group["small"] | group["large"])
                & (tod["evening"] | tod["night"])
                & (budget["medium"] | budget["high"]),
                suit["high"],
            )
        ]
        systems["social_indoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # late_night_social
        rules = [
            ctrl.Rule(
                setting["indoor"]
                & (mood["social"] | mood["energetic"])
                & tod["night"]
                & (budget["medium"] | budget["high"])
                & (group["small"] | group["large"]),
                suit["high"],
            )
        ]
        systems["late_night_social"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # indoor_experience
        rules = [
            ctrl.Rule(
                setting["indoor"]
                & (mood["neutral"] | mood["social"] | mood["energetic"])
                & (tod["afternoon"] | tod["evening"])
                & budget["medium"],
                suit["high"],
            ),
            ctrl.Rule(
                setting["indoor"] & (weather["rainy"] | weather["snowy"]), suit["medium"]
            ),
        ]
        systems["indoor_experience"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # active_indoor
        rules = [
            ctrl.Rule(
                setting["indoor"]
                & (mood["energetic"] | mood["adventurous"])
                & (temp["mild"] | temp["warm"])
                & (group["small"] | group["large"])
                & (tod["morning"] | tod["afternoon"] | tod["evening"]),
                suit["high"],
            )
        ]
        systems["active_indoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # chill_outdoor
        rules = [
            ctrl.Rule(
                (setting["outdoor"] | setting["either"])
                & (weather["sunny"] | weather["cloudy"])
                & (temp["mild"] | temp["warm"])
                & (mood["lazy"] | mood["neutral"] | mood["social"])
                & (tod["morning"] | tod["afternoon"] | tod["evening"]),
                suit["high"],
            )
        ]
        systems["chill_outdoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # active_outdoor
        rules = [
            ctrl.Rule(
                setting["outdoor"]
                & (weather["sunny"] | weather["cloudy"])
                & (temp["mild"] | temp["warm"])
                & (mood["energetic"] | mood["social"])
                & (group["small"] | group["large"])
                & (tod["afternoon"] | tod["evening"]),
                suit["high"],
            )
        ]
        systems["active_outdoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # adventure_outdoor
        rules = [
            ctrl.Rule(
                setting["outdoor"]
                & (weather["sunny"] | weather["cloudy"])
                & (temp["mild"] | temp["warm"])
                & mood["adventurous"]
                & (tod["morning"] | tod["afternoon"])
                & (budget["medium"] | budget["high"]),
                suit["high"],
            )
        ]
        systems["adventure_outdoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # social_outdoor
        rules = [
            ctrl.Rule(
                setting["outdoor"]
                & (weather["sunny"] | weather["cloudy"])
                & (temp["mild"] | temp["warm"])
                & mood["social"]
                & (tod["afternoon"] | tod["evening"])
                & (group["small"] | group["large"]),
                suit["high"],
            )
        ]
        systems["social_outdoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        # winter_outdoor
        rules = [
            ctrl.Rule(
                setting["outdoor"]
                & weather["snowy"]
                & temp["cold"]
                & (mood["energetic"] | mood["adventurous"] | mood["social"]),
                suit["high"],
            )
        ]
        systems["winter_outdoor"] = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

        return systems

    def _fuzzy_category_scores(self, numeric_context):
        scores = {}
        for cat, sim in self.category_systems.items():
            for name, value in numeric_context.items():
                try:
                    sim.input[name] = value
                except ValueError:
                    pass
            try:
                sim.compute()
                val = sim.output.get("suitability", 0.0)
            except Exception:
                val = 0.0
            scores[cat] = float(val)
        return scores

    # ---------- feedback and recommend ----------

    def apply_feedback(self, activity, liked: bool):
        reward = 1.0 if liked else 0.0
        old = self.activity_weights.get(activity, 1.0)
        self.activity_weights[activity] = old + self.lr * (reward - old)
        self._save_feedback_weights()

    def recommend(self, numeric_context, discrete_context):
        cat_scores = self._fuzzy_category_scores(numeric_context)

        if self.bayes is not None:
            bayes_post = self.bayes.posteriors(discrete_context)
        else:
            bayes_post = {a: 0.0 for a in self.activities}

        final_scores = {}
        for a in self.activities:
            cat = self.activity_category_map.get(a)
            f = (cat_scores.get(cat, 5.0) / 10.0) if cat else 0.5
            b = bayes_post.get(a, 0.0)
            score = self.alpha * f + (1 - self.alpha) * b
            score *= self.activity_weights.get(a, 1.0)
            final_scores[a] = score

        best = max(final_scores, key=final_scores.get)
        return best, final_scores
