"""
============================================================
Q2: AI-Based Travel Planner with Knowledge Base
============================================================
Architecture:
  - Knowledge Base (KB): places, food, costs, preferences
  - Inference Engine: constraint satisfaction + scoring
  - Personalisation: user profile matching
  - Output: ranked tour plans with day-by-day itinerary

Reuses domain KBs:
  - Tourist Places KB
  - Food Recommendation KB
  - Cost Assessment KB
  - User Preference / Profile KB
  - (Mirrors Wine Ontology structure for domain modelling)
============================================================
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional
import random




@dataclass
class Place:
    """Represents a tourist place/attraction."""
    name: str
    city: str
    country: str
    category: str          # 'heritage', 'nature', 'food', 'adventure', 'religious'
    rating: float          # 0.0 – 5.0
    avg_cost_usd: float    # entry/activity cost per person
    time_needed_hrs: float # typical visit duration
    best_season: List[str] # ['summer','winter','all']
    tags: List[str]        # ['family','romantic','solo','budget']

@dataclass
class FoodOption:
    """Represents a food/restaurant recommendation."""
    name: str
    city: str
    cuisine: str
    avg_cost_per_person_usd: float
    rating: float
    dietary: List[str]     # ['veg','non-veg','vegan','halal']
    meal_type: List[str]   # ['breakfast','lunch','dinner']

@dataclass
class Hotel:
    """Represents an accommodation option."""
    name: str
    city: str
    category: str          # 'budget','mid','luxury'
    cost_per_night_usd: float
    rating: float
    amenities: List[str]

@dataclass
class UserProfile:
    """Captures user travel preferences."""
    name: str
    budget_usd: float
    duration_days: int
    interests: List[str]   # ['heritage','nature','food','adventure']
    dietary: str           # 'veg','non-veg','vegan'
    travel_style: str      # 'budget','mid','luxury'
    season: str            # 'summer','winter','monsoon','all'
    group_type: str        # 'solo','family','couple','group'




class TravelKnowledgeBase:
    """
    The central Knowledge Base for the Travel Planner.
    Stores facts about places, food, hotels.
    Supports query and inference methods.
    """

    def __init__(self):
        self.places: List[Place] = []
        self.food_options: List[FoodOption] = []
        self.hotels: List[Hotel] = []
        self._populate()

    def _populate(self):
        """Load initial KB with domain knowledge."""

        # ── Tourist Places ──────────────────────────────
        self.places = [
            Place("Taj Mahal",        "Agra",     "India",  "heritage",  4.9, 15.0, 3.0, ["all"],     ["romantic","family","heritage"]),
            Place("Qutub Minar",      "Delhi",    "India",  "heritage",  4.5,  8.0, 2.0, ["all"],     ["history","solo","family"]),
            Place("India Gate",       "Delhi",    "India",  "heritage",  4.6,  0.0, 1.0, ["all"],     ["family","solo","budget"]),
            Place("Red Fort",         "Delhi",    "India",  "heritage",  4.5,  8.0, 2.5, ["all"],     ["history","family"]),
            Place("Lotus Temple",     "Delhi",    "India",  "religious", 4.7,  0.0, 1.5, ["all"],     ["family","religious","budget"]),
            Place("Amber Fort",       "Jaipur",   "India",  "heritage",  4.7, 12.0, 3.0, ["winter"],  ["romantic","family","heritage"]),
            Place("Hawa Mahal",       "Jaipur",   "India",  "heritage",  4.5,  5.0, 1.5, ["winter"],  ["romantic","heritage"]),
            Place("City Palace",      "Jaipur",   "India",  "heritage",  4.6, 10.0, 2.0, ["winter"],  ["heritage","family"]),
            Place("Ranthambore NP",   "Sawai",    "India",  "nature",    4.8, 40.0, 6.0, ["winter"],  ["adventure","nature","family"]),
            Place("Dal Lake",         "Srinagar", "India",  "nature",    4.8,  5.0, 4.0, ["summer"],  ["romantic","nature","family"]),
            Place("Goa Beach",        "Goa",      "India",  "nature",    4.6,  0.0, 5.0, ["winter"],  ["family","romantic","adventure"]),
            Place("Eiffel Tower",     "Paris",    "France", "heritage",  4.8, 25.0, 2.0, ["summer"],  ["romantic","family","heritage"]),
            Place("Louvre Museum",    "Paris",    "France", "heritage",  4.7, 17.0, 4.0, ["all"],     ["heritage","solo","family"]),
            Place("Colosseum",        "Rome",     "Italy",  "heritage",  4.8, 16.0, 3.0, ["all"],     ["heritage","family","solo"]),
            Place("Sagrada Familia",  "Barcelona","Spain",  "heritage",  4.8, 20.0, 2.5, ["all"],     ["heritage","romantic"]),
        ]

        # ── Food Options ──────────────────────────────
        self.food_options = [
            FoodOption("Karim's",           "Delhi",     "Mughlai",     8.0,  4.5, ["non-veg","halal"], ["lunch","dinner"]),
            FoodOption("Saravana Bhavan",   "Delhi",     "South Indian",5.0,  4.4, ["veg"],             ["breakfast","lunch","dinner"]),
            FoodOption("Indian Accent",     "Delhi",     "Modern Indian",35.0, 4.8, ["veg","non-veg"],  ["dinner"]),
            FoodOption("Lassiwala",         "Jaipur",    "Rajasthani",  3.0,  4.6, ["veg"],             ["breakfast"]),
            FoodOption("Chokhi Dhani",      "Jaipur",    "Rajasthani",  15.0, 4.7, ["veg","non-veg"],   ["dinner"]),
            FoodOption("Ritz Carlton Rest.","Paris",     "French",      60.0, 4.9, ["veg","non-veg"],   ["dinner"]),
            FoodOption("Breizh Cafe",       "Paris",     "French",      20.0, 4.6, ["veg","non-veg"],   ["breakfast","lunch"]),
            FoodOption("Osteria Francesca", "Rome",      "Italian",     45.0, 4.8, ["veg","non-veg"],   ["dinner"]),
            FoodOption("Tram Tram",         "Lisbon",    "Portuguese",  25.0, 4.5, ["veg","non-veg"],   ["lunch","dinner"]),
            FoodOption("Beach Shack",       "Goa",       "Goan",        12.0, 4.3, ["veg","non-veg"],   ["lunch","dinner"]),
        ]

        # ── Hotels ──────────────────────────────────
        self.hotels = [
            Hotel("Zostel Delhi",       "Delhi",     "budget",  12.0,  4.1, ["wifi","common-kitchen"]),
            Hotel("Treebo Delhi",       "Delhi",     "mid",     45.0,  4.3, ["wifi","ac","breakfast"]),
            Hotel("The Leela Delhi",    "Delhi",     "luxury",  250.0, 4.8, ["pool","spa","gym","breakfast"]),
            Hotel("Pearl Palace Jaipur","Jaipur",    "budget",  18.0,  4.4, ["wifi","rooftop"]),
            Hotel("Rambagh Palace",     "Jaipur",    "luxury",  400.0, 4.9, ["pool","spa","heritage"]),
            Hotel("Generator Paris",    "Paris",     "budget",  55.0,  4.0, ["wifi","bar"]),
            Hotel("Hotel Lutetia",      "Paris",     "luxury",  550.0, 4.8, ["spa","pool","restaurant"]),
            Hotel("The RomeHello",      "Rome",      "budget",  40.0,  4.2, ["wifi","bar"]),
            Hotel("Hotel Eden Rome",    "Rome",      "luxury",  480.0, 4.9, ["pool","spa","view"]),
            Hotel("Goa Marriott",       "Goa",       "mid",     90.0,  4.5, ["pool","beach","wifi"]),
        ]

    # ── KB Query Methods ──────────────────────────
    def get_places_by_city(self, city: str) -> List[Place]:
        return [p for p in self.places if p.city.lower() == city.lower()]

    def get_places_by_interest(self, interest: str) -> List[Place]:
        return [p for p in self.places if interest in p.category or interest in p.tags]

    def get_food_by_city_dietary(self, city: str, dietary: str) -> List[FoodOption]:
        return [f for f in self.food_options
                if f.city.lower() == city.lower() and dietary in f.dietary]

    def get_hotel_by_city_style(self, city: str, style: str) -> Optional[Hotel]:
        options = [h for h in self.hotels
                   if h.city.lower() == city.lower() and h.category == style]
        return max(options, key=lambda h: h.rating) if options else None

    def get_cities(self) -> List[str]:
        return list(set(p.city for p in self.places))


# ─────────────────────────────────────────────
#  INFERENCE ENGINE
# ─────────────────────────────────────────────

@dataclass
class DayPlan:
    day: int
    city: str
    places: List[Place]
    food: List[FoodOption]
    hotel: Hotel
    day_cost: float

@dataclass
class TourPlan:
    user: UserProfile
    days: List[DayPlan]
    total_cost: float
    score: float
    summary: str


class TravelInferenceEngine:
    """
    Inference engine that uses the KB to generate personalised tour plans.

    Reasoning process:
      1. Filter cities by user interests and season
      2. Score each city based on how well it matches user profile
      3. Select top cities within duration constraint
      4. For each city: select best-matching places, food, hotel
      5. Compute total cost; check against budget
      6. Score and rank the full plan
    """

    def __init__(self, kb: TravelKnowledgeBase):
        self.kb = kb

    def _score_place_for_user(self, place: Place, user: UserProfile) -> float:
        """Heuristic: score how well a place matches a user profile (0–10)."""
        score = place.rating * 1.5   # base: quality

        # Interest match
        for interest in user.interests:
            if interest in place.category or interest in place.tags:
                score += 2.0

        # Group type match
        if user.group_type in place.tags:
            score += 1.5

        # Season match
        if user.season in place.best_season or 'all' in place.best_season:
            score += 1.0

        # Budget check: penalise if cost is too high relative to daily budget
        daily_budget = user.budget_usd / user.duration_days
        if place.avg_cost_usd > daily_budget * 0.4:
            score -= 1.5

        return round(score, 2)

    def _select_places_for_day(self, city: str, user: UserProfile,
                                max_hours: float = 8.0) -> List[Place]:
        """Select places for a day in a city, respecting time budget."""
        candidates = self.kb.get_places_by_city(city)
        # Score and sort
        scored = sorted(candidates,
                        key=lambda p: self._score_place_for_user(p, user),
                        reverse=True)
        selected, total_hours = [], 0.0
        for place in scored:
            if total_hours + place.time_needed_hrs <= max_hours:
                selected.append(place)
                total_hours += place.time_needed_hrs
        return selected

    def _select_food_for_day(self, city: str, user: UserProfile) -> List[FoodOption]:
        """Select 2 meal options per day matching dietary preference."""
        options = self.kb.get_food_by_city_dietary(city, user.dietary)
        if not options:
            # Fallback: any food in city
            options = [f for f in self.kb.food_options if f.city.lower() == city.lower()]
        # Sort by rating, pick top 2
        options.sort(key=lambda f: f.rating, reverse=True)
        return options[:2]

    def _compute_day_cost(self, places: List[Place], food: List[FoodOption],
                          hotel: Hotel) -> float:
        place_cost = sum(p.avg_cost_usd for p in places)
        food_cost  = sum(f.avg_cost_per_person_usd for f in food)
        return place_cost + food_cost + hotel.cost_per_night_usd

    def _rank_cities(self, user: UserProfile) -> List[str]:
        """
        Score each city by how well its places match user interests.
        Returns cities sorted best-first.
        """
        city_scores = {}
        for city in self.kb.get_cities():
            places = self.kb.get_places_by_city(city)
            if not places:
                continue
            avg_score = sum(self._score_place_for_user(p, user) for p in places) / len(places)
            city_scores[city] = avg_score
        return sorted(city_scores, key=city_scores.get, reverse=True)

    def generate_plan(self, user: UserProfile) -> TourPlan:
        """
        Main inference method: produce the best TourPlan for a user.
        """
        ranked_cities = self._rank_cities(user)

        days = []
        total_cost = 0.0
        days_remaining = user.duration_days

        # Assign cities to days (1–2 days per city)
        for city in ranked_cities:
            if days_remaining <= 0:
                break

            # How many days to spend in this city?
            days_here = min(2, days_remaining)
            hotel = self.kb.get_hotel_by_city_style(city, user.travel_style)
            if not hotel:
                continue   # no accommodation: skip city

            places_pool = self._select_places_for_day(city, user, max_hours=8.0)
            if not places_pool:
                continue

            # Split places across days_here days
            chunk = max(1, len(places_pool) // days_here)
            food = self._select_food_for_day(city, user)

            for d in range(days_here):
                day_places = places_pool[d * chunk: (d + 1) * chunk]
                if not day_places:
                    day_places = [places_pool[0]]
                day_cost = self._compute_day_cost(day_places, food, hotel)
                total_cost += day_cost
                days.append(DayPlan(
                    day=len(days) + 1,
                    city=city,
                    places=day_places,
                    food=food,
                    hotel=hotel,
                    day_cost=day_cost
                ))
                days_remaining -= 1
                if days_remaining <= 0:
                    break

        # Score the plan
        budget_score   = max(0, 1 - (total_cost / user.budget_usd)) * 5   # 0–5
        coverage_score = min(len(days) / user.duration_days, 1.0) * 5     # 0–5
        plan_score     = round(budget_score + coverage_score, 2)

        within_budget = total_cost <= user.budget_usd
        summary = (f"{'✓ Within budget' if within_budget else '⚠ Over budget'} | "
                   f"${total_cost:.0f} / ${user.budget_usd:.0f} | "
                   f"{len(days)} days planned across "
                   f"{len(set(d.city for d in days))} cities")

        return TourPlan(user=user, days=days, total_cost=total_cost,
                        score=plan_score, summary=summary)




class TravelPlanner:
    """
    High-level interface for the AI Travel Planner.
    Combines the KB and inference engine.
    """

    def __init__(self):
        self.kb = TravelKnowledgeBase()
        self.engine = TravelInferenceEngine(self.kb)

    def plan_trip(self, user: UserProfile) -> TourPlan:
        return self.engine.generate_plan(user)

    def print_plan(self, plan: TourPlan):
        print("\n" + "=" * 62)
        print(f"  PERSONALISED TOUR PLAN FOR: {plan.user.name.upper()}")
        print("=" * 62)
        print(f"  Budget: ${plan.user.budget_usd}  |  Duration: {plan.user.duration_days} days")
        print(f"  Interests: {', '.join(plan.user.interests)}")
        print(f"  Travel style: {plan.user.travel_style}  |  Group: {plan.user.group_type}")
        print(f"  {plan.summary}")
        print(f"  Plan Quality Score: {plan.score} / 10")
        print("-" * 62)

        for day in plan.days:
            print(f"\n  DAY {day.day} — {day.city}")
            print(f"    🏨 Hotel: {day.hotel.name} (${day.hotel.cost_per_night_usd}/night)")
            print(f"    📍 Places to visit:")
            for p in day.places:
                print(f"       • {p.name} [{p.category}] — "
                      f"${p.avg_cost_usd:.0f}, ~{p.time_needed_hrs}h")
            print(f"    🍽  Recommended food:")
            for f in day.food:
                print(f"       • {f.name} ({f.cuisine}) — ${f.avg_cost_per_person_usd}/person")
            print(f"    💰 Estimated day cost: ${day.day_cost:.2f}")

        print("-" * 62)
        print(f"  TOTAL ESTIMATED COST: ${plan.total_cost:.2f}")
        print("=" * 62)




def run_tests():
    planner = TravelPlanner()

    print("\n" + "=" * 62)
    print("  TEST SUITE: AI Travel Planner")
    print("=" * 62)

    # ── Test 1: Budget solo traveller in India ──
    user1 = UserProfile(
        name="Arjun",
        budget_usd=300,
        duration_days=4,
        interests=["heritage", "food"],
        dietary="veg",
        travel_style="budget",
        season="winter",
        group_type="solo"
    )
    plan1 = planner.plan_trip(user1)
    planner.print_plan(plan1)
    assert plan1.total_cost > 0, "Plan should have a cost"
    assert len(plan1.days) > 0, "Plan should have days"
    print("\n  ✓ Test 1 passed: Budget solo plan generated")

    # ── Test 2: Luxury couple trip ──
    user2 = UserProfile(
        name="Priya & Rahul",
        budget_usd=3000,
        duration_days=6,
        interests=["heritage", "nature", "food"],
        dietary="non-veg",
        travel_style="luxury",
        season="all",
        group_type="couple"
    )
    plan2 = planner.plan_trip(user2)
    planner.print_plan(plan2)
    assert plan2.total_cost > plan1.total_cost, "Luxury plan should cost more than budget"
    print("\n  ✓ Test 2 passed: Luxury couple plan generated with higher cost")

    # ── Test 3: Family trip with nature focus ──
    user3 = UserProfile(
        name="Sharma Family",
        budget_usd=1200,
        duration_days=5,
        interests=["nature", "adventure"],
        dietary="veg",
        travel_style="mid",
        season="summer",
        group_type="family"
    )
    plan3 = planner.plan_trip(user3)
    planner.print_plan(plan3)
    assert len(plan3.days) >= 1, "Plan should have at least one day"
    assert plan3.total_cost <= plan3.user.budget_usd * 1.5, "Plan cost should be reasonable"
    print(f"\n  ✓ Test 3 passed: Family nature plan generated ({len(plan3.days)} days, ${plan3.total_cost:.0f})")

    # ── Test 4: KB query test ──
    kb = planner.kb
    delhi_places = kb.get_places_by_city("Delhi")
    assert len(delhi_places) > 0, "Should find Delhi places"
    veg_delhi = kb.get_food_by_city_dietary("Delhi", "veg")
    assert len(veg_delhi) > 0, "Should find veg food in Delhi"
    budget_hotel = kb.get_hotel_by_city_style("Delhi", "budget")
    assert budget_hotel is not None, "Should find budget hotel in Delhi"
    print(f"\n  ✓ Test 4 passed: KB queries work correctly")
    print(f"     Delhi places: {[p.name for p in delhi_places]}")
    print(f"     Veg food in Delhi: {[f.name for f in veg_delhi]}")
    print(f"     Budget hotel in Delhi: {budget_hotel.name}")

    print("\n" + "=" * 62)
    print("  ALL TRAVEL PLANNER TESTS PASSED ✓")
    print("=" * 62)


if __name__ == "__main__":
    run_tests()
