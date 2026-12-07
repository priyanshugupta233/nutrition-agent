from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel
from typing import List, Literal
import os
import re
from report_tools import save_report

load_dotenv()

MODELS = ["gemini-3.5-flash", "gemini-3.6-flash"]
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


# ---------- 1. The shape of the data ----------
class Ingredient(BaseModel):
    name: str
    amount: str          # for example "250 g" or "2 medium"
    substitute: str      # an easy substitute, or "" if none


class Recipe(BaseModel):
    name: str
    method: Literal["no-cook", "stovetop", "baked-or-layered"]
    time_minutes: int
    difficulty: Literal["easy", "medium", "advanced"]
    servings: int
    you_have: List[Ingredient]
    you_need: List[Ingredient]
    steps: List[str]
    calories_per_serving: int
    why_special: str
    chef_tip: str        # "" in Everyday mode
    plating_idea: str    # "" in Everyday mode


class RecipeSet(BaseModel):
    recipes: List[Recipe]


# ---------- 2. Rules for the AI ----------
BASE_RULES = """You are a creative home-cooking chef who knows cuisines from across India and the world.

Create exactly 3 recipes, one for each method:
1. method "no-cook": needs no stove or oven (drink, raita, parfait, salad, chaat, spread).
2. method "stovetop": a classic home-style dish made in a pan, pot or tawa.
3. method "baked-or-layered": oven, air-fryer, steamed, stuffed or layered. A fresh new idea.

Rules:
- Follow the user's preferences exactly (diet, cuisine, spice level, servings, time limit).
- If the time limit is short, choose faster versions (air-fryer, microwave, no-bake layering).
- ALLERGIES ARE A HARD RULE: never use an allergen the user lists, and never suggest a substitute containing it.
- Diet meanings: Vegetarian = no meat, fish or egg. Vegan = no animal products. Eggetarian = vegetarian plus egg.
  Jain = no meat, fish, egg, onion, garlic or root vegetables. Non-vegetarian = anything is allowed.
- Use mainly the listed ingredients. Not every recipe must use every ingredient.
- At most ONE recipe may be a toast or a sandwich.
- you_have must contain ONLY items the user listed, in the user's own words, each with a rough amount for the
  servings (for example "spinach 100 g"). Always set substitute to "" for you_have items.
- If a listed ingredient conflicts with the diet or allergies (for example paneer for a vegan), do NOT put it in
  you_have. Put the replacement (for example tofu) in you_need instead.
- Substitutes are only for you_need items.
- Do not list salt, sugar, oil, butter, water or common spices in you_need, but DO mention oil, butter or ghee in the
  steps where it is used, with a rough amount.
- Give realistic times, including resting or chilling time. Do not exaggerate the difficulty.
- Do not claim results you cannot be sure of. Use "should" or "similar to". No hype words.
- If you mention a regional origin, say "inspired by". Do not invent history.
"""

EVERYDAY_RULES = """Mode: EVERYDAY. Plain language, common kitchen tools, max 5 steps.
Each step must be one short sentence. Set chef_tip and plating_idea to empty strings."""

CHEF_MODE_RULES = """Mode: CHEF. The user already cooks well and wants fresh ideas.
Prefer technique, regional twists and layered flavours. Max 7 steps.
Each step may be up to 2 sentences and should include a technique detail such as heat level, timing or a visual cue.
Give one practical chef_tip and one plating_idea per recipe."""


# ---------- 3. Settings ----------
NO_WORDS = {"none", "no", "nil", "na", "n/a", "nothing", "-"}
TIME_LIMITS = {"15 minutes": 15, "30 minutes": 30, "60 minutes": 60, "No limit": None}


def ask_choice(question, options, default):
    print(f"\n{question}")
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    raw = input(f"Choose 1-{len(options)} (Enter = {default}): ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1]
    return default


def ask_preferences():
    print("\n⚙️ Quick setup (press Enter to accept the default)")
    prefs = {}
    prefs["mode"] = ask_choice("Mode?", ["Everyday", "Chef"], "Everyday")
    prefs["diet"] = ask_choice(
        "Diet?", ["Vegetarian", "Vegan", "Eggetarian", "Non-vegetarian", "Jain"], "Vegetarian"
    )
    prefs["cuisine"] = ask_choice(
        "Cuisine?",
        ["Indian (any region)", "North Indian", "South Indian", "Global", "Surprise me"],
        "Indian (any region)",
    )
    prefs["spice"] = ask_choice("Spice level?", ["Mild", "Medium", "Spicy"], "Medium")
    prefs["time"] = ask_choice("Time limit per recipe?", list(TIME_LIMITS), "30 minutes")
    servings = input("\nServings? (Enter = 2): ").strip()
    prefs["servings"] = min(int(servings), 12) if servings.isdigit() and int(servings) > 0 else 2
    raw = input("Allergies or ingredients to avoid? (comma separated, Enter = none): ")
    prefs["allergies"] = [
        a.strip().lower() for a in raw.split(",") if a.strip() and a.strip().lower() not in NO_WORDS
    ]
    return prefs


def build_rules(prefs):
    mode_rules = CHEF_MODE_RULES if prefs["mode"] == "Chef" else EVERYDAY_RULES
    return BASE_RULES + "\n" + mode_rules


def preferences_text(prefs):
    allergies = ", ".join(prefs["allergies"]) or "none"
    return (
        f"Diet: {prefs['diet']}\nCuisine: {prefs['cuisine']}\nSpice level: {prefs['spice']}\n"
        f"Time limit per recipe: {prefs['time']}\nServings: {prefs['servings']}\n"
        f"Allergies / avoid: {allergies}"
    )


# ---------- 4. Python checks (code enforces) ----------
ALLERGEN_GROUPS = {
    "nut": ["almond", "cashew", "walnut", "pistachio", "hazelnut", "pecan", "peanut"],
    "dairy": ["milk", "curd", "yogurt", "yoghurt", "paneer", "cheese", "butter", "ghee", "cream"],
    "gluten": ["wheat", "flour", "maida", "atta", "bread", "semolina", "suji", "rava"],
}
BASICS = {"salt", "sugar", "oil", "butter", "water", "ghee"}


def expand_allergens(allergies):
    """Turn 'nuts' into 'nut', 'almond', 'cashew'... so more cases are caught."""
    words = set()
    for item in allergies:
        base = item[:-1] if item.endswith("s") else item
        words.update([item, base])
        words.update(ALLERGEN_GROUPS.get(base, []))
    return {w for w in words if len(w) > 2}


def recipe_text(recipe):
    parts = [recipe.name]
    parts += [f"{i.name} {i.substitute}" for i in recipe.you_have + recipe.you_need]
    parts += recipe.steps
    return " ".join(parts).lower()


def allergy_hits(recipes, allergies):
    words = expand_allergens(allergies)
    text = " ".join(recipe_text(r) for r in recipes)
    return sorted(w for w in words if w in text)


def check_recipes(recipe_set, prefs):
    """Return a list of problems. An empty list means the answer is fine."""
    problems = []
    recipes = recipe_set.recipes
    if len(recipes) != 3:
        problems.append("Return exactly 3 recipes.")
    if len({r.method for r in recipes}) < 3:
        problems.append("The 3 recipes must use 3 different methods: no-cook, stovetop, baked-or-layered.")
    limit = TIME_LIMITS.get(prefs["time"])
    if limit:
        for r in recipes:
            if r.time_minutes > limit:
                problems.append(f'"{r.name}" takes {r.time_minutes} min but the limit is {limit} min.')
    bad = allergy_hits(recipes, prefs["allergies"])
    if bad:
        problems.append("Remove these avoided ingredients completely: " + ", ".join(bad) + ".")
    return problems


# ---------- 5. Talking to Gemini ----------
def ask_chef(ingredients, prefs, fix_notes=""):
    content = f"Ingredients I have: {ingredients}\n\n{preferences_text(prefs)}"
    if fix_notes:
        content += "\n\nYour previous answer had problems. Fix them:\n" + fix_notes
    last_error = None
    for model in MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=content,
                config=types.GenerateContentConfig(
                    system_instruction=build_rules(prefs),
                    response_mime_type="application/json",
                    response_schema=RecipeSet,
                ),
            )
            return response.parsed or RecipeSet.model_validate_json(response.text)
        except errors.APIError as e:
            print(f"   ({model}: error {e.code})")
            if e.code not in (429, 500, 503, 504):
                raise
            last_error = e
        except ValueError as e:
            print(f"   ({model}: the answer was not valid, trying the next model)")
            last_error = e
    raise last_error


def get_recipes(ingredients, prefs):
    recipe_set = ask_chef(ingredients, prefs)
    problems = check_recipes(recipe_set, prefs)
    if problems:
        print("🔁 Fixing:", " | ".join(problems))
        recipe_set = ask_chef(ingredients, prefs, "\n".join(problems))
        problems = check_recipes(recipe_set, prefs)
    return recipe_set, problems


# ---------- 6. Printing the cards ----------
EMOJI = {"no-cook": "⚡", "stovetop": "🏠", "baked-or-layered": "✨"}


def clean_words(text):
    """Split what the user typed ('paneer, tomato and spinach') into separate lowercase words."""
    return [w.strip().lower() for w in re.split(r",|\band\b|\n", text) if w.strip()]


def matches_user_item(name, user_words):
    """True if this ingredient is something the user actually typed."""
    name = re.sub(r"\(.*?\)", "", name).strip().lower()
    if not name:
        return False
    return any(w in name or name in w for w in user_words)


def fmt(item, show_substitute=False):
    text = f"{item.name} ({item.amount})" if item.amount else item.name
    if show_substitute and item.substitute:
        text += f" - or {item.substitute}"
    return text


def render(recipe, ingredients):
    user_words = clean_words(ingredients)
    have, need = [], []
    for item in recipe.you_have:
        (have if matches_user_item(item.name, user_words) else need).append(item)
    need += [i for i in recipe.you_need if i.name.strip().lower() not in BASICS]

    lines = [
        f"### {EMOJI[recipe.method]} {recipe.name}",
        f"⏱ {recipe.time_minutes} min · {recipe.difficulty.title()} · Serves {recipe.servings}",
        "✅ You have: " + (", ".join(fmt(i) for i in have) or "-"),
        "🛒 You need: " + (", ".join(fmt(i, True) for i in need) or "nothing extra"),
        "📝 Steps:",
    ]
    lines += [f"   {n}. {s}" for n, s in enumerate(recipe.steps, 1)]
    lines.append(f"🔥 Rough calories: ~{recipe.calories_per_serving} kcal per serving (estimate)")
    lines.append(f"✨ Why it's special: {recipe.why_special}")
    if recipe.chef_tip:
        lines.append(f"👨‍🍳 Chef tip: {recipe.chef_tip}")
    if recipe.plating_idea:
        lines.append(f"🍽️ Plating idea: {recipe.plating_idea}")
    return "\n".join(lines)


def save_text(ingredients, prefs, cards):
    """The text that goes into the saved markdown file."""
    avoiding = ", ".join(prefs["allergies"]) or "nothing"
    header = (
        f"# Recipes for: {ingredients.strip()}\n\n"
        f"Mode: {prefs['mode']} · Diet: {prefs['diet']} · Cuisine: {prefs['cuisine']} · "
        f"Time limit: {prefs['time']} · Servings: {prefs['servings']}\n\n"
        f"Avoiding: {avoiding}\n\n"
    )
    footer = "\n\nRough guidance: taste and adjust as you cook. Always double-check ingredients and labels.\n"
    return header + "\n\n---\n\n".join(cards) + footer


# ---------- 7. The program ----------
def main():
    prefs = ask_preferences()
    print("\n✅ Settings saved. Type 'settings' to change them or 'quit' to stop.")
    while True:
        ingredients = input("\n🥕 What ingredients do you have? ")
        command = ingredients.strip().lower()
        if command == "quit":
            print("Happy cooking! 👋")
            break
        if command == "settings":
            prefs = ask_preferences()
            continue
        if not command:
            continue

        try:
            recipe_set, problems = get_recipes(ingredients, prefs)
        except errors.APIError as e:
            if e.code == 429:
                print("\n⛔ Free-tier limit reached. Wait and try again later.")
            else:
                print("\n😕 Gemini is busy. Try again in a few minutes.")
            continue
        except ValueError:
            print("\n😕 The answer came back in a wrong format. Please try again.")
            continue

        cards = [render(r, ingredients) for r in recipe_set.recipes]
        print("\n" + "\n\n---\n\n".join(cards))
        if problems:
            print("\n⚠️ Still not perfect after a second try:\n - " + "\n - ".join(problems))
        if prefs["allergies"]:
            print("\nℹ️ Always double-check ingredients and labels yourself.")
        print("\nRough guidance: taste and adjust as you cook.")

        # Human approval: nothing is saved unless you say yes
        choice = input("\n💾 Save these recipes to the reports folder? (y/n): ").strip().lower()
        if choice == "y":
            path = save_report(
                "recipes_" + "_".join(clean_words(ingredients)[:3]),
                save_text(ingredients, prefs, cards),
            )
            print("✅ Saved to:", path)
        else:
            print("Okay, not saved.")


if __name__ == "__main__":
    main()
