# fuzzy_engine.py
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class VibeFuzzyEngine:
    def __init__(self):
        universe = np.arange(0, 10.1, 0.1)

        self.mood = ctrl.Antecedent(universe, "mood")
        self.weather = ctrl.Antecedent(universe, "weather")
        self.temperature = ctrl.Antecedent(universe, "temperature")
        self.setting = ctrl.Antecedent(universe, "setting")
        self.budget = ctrl.Antecedent(universe, "budget")
        self.time_of_day = ctrl.Antecedent(universe, "time_of_day")
        self.group_size = ctrl.Antecedent(universe, "group_size")

        self.suitability = ctrl.Consequent(universe, "suitability")

        self._build_membership_functions()

    def _build_membership_functions(self):
        # mood
        self.mood["lazy"] = fuzz.trimf(self.mood.universe, [0, 0, 3])
        self.mood["tired"] = fuzz.trimf(self.mood.universe, [0, 0, 3])
        self.mood["neutral"] = fuzz.trimf(self.mood.universe, [3, 5, 7])
        self.mood["energetic"] = fuzz.trimf(self.mood.universe, [6, 7, 8])
        self.mood["social"] = fuzz.trimf(self.mood.universe, [7, 8, 9])
        self.mood["adventurous"] = fuzz.trimf(self.mood.universe, [8, 10, 10])

        # weather
        self.weather["sunny"] = fuzz.trimf(self.weather.universe, [0, 0, 2])
        self.weather["cloudy"] = fuzz.trimf(self.weather.universe, [1, 3, 5])
        self.weather["rainy"] = fuzz.trimf(self.weather.universe, [4, 6, 8])
        self.weather["snowy"] = fuzz.trimf(self.weather.universe, [8, 10, 10])

        # temperature
        self.temperature["cold"] = fuzz.trimf(self.temperature.universe, [0, 0, 4])
        self.temperature["mild"] = fuzz.trimf(self.temperature.universe, [3, 5, 7])
        self.temperature["warm"] = fuzz.trimf(self.temperature.universe, [6, 10, 10])

        # setting
        self.setting["indoor"] = fuzz.trimf(self.setting.universe, [0, 0, 3])
        self.setting["either"] = fuzz.trimf(self.setting.universe, [3, 5, 7])
        self.setting["outdoor"] = fuzz.trimf(self.setting.universe, [7, 10, 10])

        # budget
        self.budget["low"] = fuzz.trimf(self.budget.universe, [0, 0, 3])
        self.budget["medium"] = fuzz.trimf(self.budget.universe, [3, 5, 7])
        self.budget["high"] = fuzz.trimf(self.budget.universe, [7, 10, 10])

        # time of day
        self.time_of_day["morning"] = fuzz.trimf(self.time_of_day.universe, [0, 0, 2])
        self.time_of_day["afternoon"] = fuzz.trimf(self.time_of_day.universe, [2, 4, 6])
        self.time_of_day["evening"] = fuzz.trimf(self.time_of_day.universe, [5, 7, 9])
        self.time_of_day["night"] = fuzz.trimf(self.time_of_day.universe, [8, 10, 10])

        # group size
        self.group_size["solo"] = fuzz.trimf(self.group_size.universe, [0, 0, 3])
        self.group_size["small"] = fuzz.trimf(self.group_size.universe, [3, 5, 7])
        self.group_size["large"] = fuzz.trimf(self.group_size.universe, [7, 10, 10])

        # suitability
        self.suitability["low"] = fuzz.trimf(self.suitability.universe, [0, 0, 3])
        self.suitability["medium"] = fuzz.trimf(self.suitability.universe, [3, 5, 7])
        self.suitability["high"] = fuzz.trimf(self.suitability.universe, [7, 10, 10])
