from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel
from typing import List, Literal
from report_tools import save_report
import json
import os
import re
from pathlib import Path

load_dotenv()

MODELS = ["gemini-3.5-flash", "gemini-3.6-flash"]
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

RECIPE_COUNT = 4
UNLOCK_COUNT = 3
MEMORY_FILE = Path("taste_memory.json")
SHOWN_KEEP = 16   # how many recent dish names to remember
LIKED_KEEP = 8    # how many favourites to remember


# ---------- 1. The shape of the data ----------
class Ingredient(BaseModel):
    name: str
    amount: str          # for example "250 g" or "2 medium"
    substitute: str      # an easy substitute, or "" if none


class Recipe(BaseModel):
    name: str
    family: Literal["crispy-snack", "curry-or-sabzi", "stuffed-or-rolled", "special"]
    region_style: str    # for example "Punjabi dhaba style"
    texture: str         # for example "crisp outside, soft inside"
    binder: str          # what holds a tikki/cutlet/pakora together, or ""
    time_minutes: int
    difficulty: Literal["easy", "medium", "advanced"]
    servings: int
    you_have: List[Ingredient]
    you_need: List[Ingredient]
    steps: List[str]
    calories_per_serving: int
    why_special: str
    chef_tip: str        # a crispiness or cooking tip
    plating_idea: str    # "" in Everyday mode


class UnlockTip(BaseModel):
    add: str             # ONE extra ingredient
    unlocks: str         # dishes it makes possible


class RecipeSet(BaseModel):
    recipes: List[Recipe]
    unlock_tips: List[UnlockTip]


# ---------- 2. Rules for the AI ----------
BASE_RULES = """You are an expert Indian home-cooking chef who also knows global cuisines. Think like a
creative food blogger who gives many special, crowd-pleasing recipes from just a few ingredients.

Create exactly 4 recipes. Each must be from a DIFFERENT family:
1. family "crispy-snack": something crispy that is deep-fried, shallow-fried, tawa-crisped or air-fried.
   For example pakora or bhajiya, tikki, cutlet, kebab, cheela, kachori, crispy fingers.
2. family "curry-or-sabzi": a proper Indian main dish. For example a gravy curry, dry sabzi, kofta curry or bhurji.
3. family "stuffed-or-rolled": something filling. For example paratha, kathi roll or wrap, stuffed bread, stuffed
   dosa, uttapam, sandwich.
4. family "special": a restaurant-style or festive "wow" dish that is different from the other three.
   For example a kebab, pulao or biryani, stuffed vegetable, kofta, or a smart fusion.

Flavour and authenticity:
- Build real Indian flavour: tadka or tempering, a masala base, whole and ground spices, kasuri methi, amchur,
  chaat masala, fresh coriander, lemon, and so on, whichever fits the dish and the chosen cuisine.
- Use recognisable dish names (for example "Cabbage Pakoda", "Paneer Tikki"). Avoid vague names like "Salad Bowl".
- At most ONE recipe may be a chaat, salad or cold dish, and none if the mood is "Crispy snacks".
- If the cuisine is "Global", still keep an Indian flavour in at least 3 recipes.
- If you mention a regional origin, say "inspired by". Do not invent history.

Binding and crispiness:
- For any tikki, cutlet, kebab, kofta, pakora or other mixture that must hold together, name the BINDER with
  an amount in "binder" (for example "boiled potato 1 medium + 2 tbsp rice flour"). Other recipes: binder = "".
  Common binders: boiled potato, besan (gram flour), rice flour, cornflour, bread crumbs, poha, suji, oats.
- Put any binder the user did not list into you_need.
- chef_tip must give one practical crispiness or cooking tip (for example oil temperature, resting time, coating).
- texture is one short phrase. Use "should", never promise a result you cannot be sure of.

Rules:
- Follow the user's preferences exactly (diet, cuisine, mood, spice level, servings, time limit).
- If a taste profile or a list of recently shown dishes is given, lean toward the liked styles but always give NEW
  dishes. Diet, allergies and the time limit always come first.
- Mood "Crispy snacks": at least 2 recipes must be crispy. Mood "Full meal": at least 2 recipes must work as part of a
  meal with roti or rice. Mood "Mix of both": balance them.
- If the time limit is short, choose faster versions (air-fryer, tawa, pressure cooker, no-boil shortcuts).
- ALLERGIES ARE A HARD RULE: never use an allergen the user lists, and never suggest a substitute containing it.
- Diet meanings: Vegetarian = no meat, fish or egg. Vegan = no animal products. Eggetarian = vegetarian plus egg.
  Jain = no meat, fish, egg, onion, garlic or root vegetables (so no potato binder). Non-vegetarian = anything.
- Use mainly the listed ingredients. Not every recipe must use every ingredient.
- you_have must contain ONLY items the user listed, in the user's own words, each with a rough amount for the
  servings (for example "cabbage 200 g"). Always set substitute to "" for you_have items.
- If a listed ingredient conflicts with the diet or allergies (for example paneer for a vegan), do NOT put it in
  you_have. Put the replacement (for example tofu) in you_need instead.
- Substitutes are only for you_need items.
- Do not list salt, sugar, oil, butter, water or common spices in you_need, but DO mention oil, butter or ghee in the
  steps where it is used, with a rough amount.
- Give realistic times, including resting, soaking or chilling time. Do not exaggerate the difficulty. No hype words.

Recommendation system:
- Also give exactly 3 unlock_tips. Each is ONE extra ingredient that is cheap and common in Indian kitchens
  (for example besan, boiled potato, bread crumbs, rice flour, curd, kasuri methi, poha) that would unlock more dishes
  from the user's ingredients. In "unlocks" name 2 or 3 specific dishes it makes possible. Respect the diet and allergies.
"""

EVERYDAY_RULES = """Mode: EVERYDAY. Plain language, common kitchen tools, max 6 steps, each step one short sentence.
Set plating_idea to an empty string."""

CHEF_MODE_RULES = """Mode: CHEF. The user already cooks well and wants fresh, special ideas.
Prefer technique, regional twists and layered flavours. Max 8 steps.
Each step may be up to 2 sentences and should include a technique detail such as heat level, timing or a visual cue.
Give one plating_idea per recipe."""


# ---------- 3. Settings ----------
NO_WORDS = {"none", "no", "nil", "na", "n/a", "nothing", "-"}
TIME_LIMITS = {"15 minutes": 15, "30 minutes": 30, "60 minutes": 60, "No limit": None}
JAIN_AVOID = ["onion", "garlic", "potato", "carrot", "beetroot", "radish", "turnip"]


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
        "Cuisine / flavour style?",
        [
            "Indian (any region)",
            "Punjabi / North Indian",
            "South Indian",
            "Gujarati / Rajasthani",
            "Indian street food",
            "Global",
        ],
        "Indian (any region)",
    )
    prefs["mood"] = ask_choice("Mood?", ["Crispy snacks", "Full meal", "Mix of both"], "Mix of both")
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
        f"Diet: {prefs['diet']}\nCuisine / flavour style: {prefs['cuisine']}\nMood: {prefs['mood']}\n"
        f"Spice level: {prefs['spice']}\nTime limit per recipe: {prefs['time']}\n"
        f"Servings: {prefs['servings']}\nAllergies / avoid: {allergies}"
    )


# ---------- 4. Python checks (code enforces) ----------
ALLERGEN_GROUPS = {
    "nut": ["almond", "cashew", "walnut", "pistachio", "hazelnut", "pecan", "peanut"],
    "dairy": ["milk", "curd", "yogurt", "yoghurt", "paneer", "cheese", "butter", "ghee", "cream"],
    "gluten": ["wheat", "flour", "maida", "atta", "bread", "semolina", "suji", "rava"],
}
BASICS = {"salt", "sugar", "oil", "butter", "water", "ghee"}


def avoid_list(prefs):
    """Allergies the user typed, plus the roots and bulbs that Jain food avoids."""
    words = list(prefs["allergies"])
    if prefs["diet"] == "Jain":
        words += JAIN_AVOID
    return words


def expand_allergens(allergies):
    """Turn 'nuts' into 'nut', 'almond', 'cashew'... so more cases are caught."""
    words = set()
    for item in allergies:
        base = item[:-1] if item.endswith("s") else item
        words.update([item, base])
        words.update(ALLERGEN_GROUPS.get(base, []))
    return {w for w in words if len(w) > 2}


def strip_brackets(text):
    return re.sub(r"\(.*?\)", "", text)


def recipe_text(recipe):
    parts = [recipe.name, recipe.binder]
    for item in recipe.you_have + recipe.you_need:
        parts.append(strip_brackets(item.name) + " " + item.substitute)
    parts += recipe.steps
    return " ".join(parts).lower()


def allergy_hits(recipe_set, avoid):
    words = expand_allergens(avoid)
    text = " ".join(recipe_text(r) for r in recipe_set.recipes)
    text += " " + " ".join(f"{t.add} {t.unlocks}" for t in recipe_set.unlock_tips).lower()
    return sorted(w for w in words if w in text)


def check_recipes(recipe_set, prefs):
    """Return a list of problems. An empty list means the answer is fine."""
    problems = []
    recipes = recipe_set.recipes
    if len(recipes) != RECIPE_COUNT:
        problems.append(f"Return exactly {RECIPE_COUNT} recipes.")
    if len({r.family for r in recipes}) < RECIPE_COUNT:
        problems.append(
            "The recipes must come from 4 different families: crispy-snack, curry-or-sabzi, "
            "stuffed-or-rolled, special."
        )
    if len(recipe_set.unlock_tips) != UNLOCK_COUNT:
        problems.append(f"Return exactly {UNLOCK_COUNT} unlock_tips.")
    limit = TIME_LIMITS.get(prefs["time"])
    if limit:
        for r in recipes:
            if r.time_minutes > limit:
                problems.append(f'"{r.name}" takes {r.time_minutes} min but the limit is {limit} min.')
    bad = allergy_hits(recipe_set, avoid_list(prefs))
    if bad:
        problems.append("Remove these avoided ingredients completely: " + ", ".join(bad) + ".")
    return problems


# ---------- 4b. Taste memory (a small file on your computer) ----------
def load_memory():
    try:
        data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
        return {"liked": list(data.get("liked", [])), "shown": list(data.get("shown", []))}
    except (OSError, ValueError, AttributeError):
        return {"liked": [], "shown": []}


def save_memory(memory):
    try:
        MEMORY_FILE.write_text(json.dumps(memory, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        print("⚠️ Could not save your taste profile.")


def record_shown(memory, recipes):
    memory["shown"] = (memory["shown"] + [r.name for r in recipes])[-SHOWN_KEEP:]


def record_like(memory, recipe, ingredients):
    memory["liked"].append(
        {
            "name": recipe.name,
            "family": recipe.family,
            "style": recipe.region_style,
            "ingredients": ingredients.strip(),
        }
    )
    memory["liked"] = memory["liked"][-LIKED_KEEP:]


def memory_text(memory):
    """Turn the saved memory into a short note for the AI."""
    parts = []
    if memory["liked"]:
        liked = "; ".join(f"{x['name']} ({x['family']}, {x['style']})" for x in memory["liked"])
        parts.append(
            "Taste profile - dishes this cook liked before: " + liked
            + ". Lean toward similar styles and flavours, but do NOT repeat these dishes."
        )
    if memory["shown"]:
        parts.append("Recently shown dishes - do NOT repeat them: " + "; ".join(memory["shown"]) + ".")
    return "\n".join(parts)


def print_taste(memory):
    if not memory["liked"]:
        print("\n🤍 No favourites saved yet. After a result, pick the dish you liked most.")
        return
    print("\n⭐ Your favourites so far:")
    for item in memory["liked"]:
        print(f"   - {item['name']} ({item['style']})")


# ---------- 5. Talking to Gemini ----------
def ask_chef(ingredients, prefs, memory_note="", fix_notes=""):
    content = f"Ingredients I have: {ingredients}\n\n{preferences_text(prefs)}"
    if memory_note:
        content += "\n\n" + memory_note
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


def get_recipes(ingredients, prefs, memory):
    memory_note = memory_text(memory)
    recipe_set = ask_chef(ingredients, prefs, memory_note)
    problems = check_recipes(recipe_set, prefs)
    if problems:
        print("🔁 Fixing:", " | ".join(problems))
        recipe_set = ask_chef(ingredients, prefs, memory_note, "\n".join(problems))
        problems = check_recipes(recipe_set, prefs)
    return recipe_set, problems


# ---------- 6. Printing the cards ----------
FAMILY_EMOJI = {
    "crispy-snack": "🔥",
    "curry-or-sabzi": "🍛",
    "stuffed-or-rolled": "🫓",
    "special": "⭐",
}


def clean_words(text):
    """Split what the user typed ('paneer, tomato and spinach') into separate lowercase words."""
    return [w.strip().lower() for w in re.split(r",|\band\b|\n", text) if w.strip()]


def matches_user_item(name, user_words):
    """True if this ingredient is something the user actually typed."""
    name = strip_brackets(name).strip().lower()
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
        f"### {FAMILY_EMOJI[recipe.family]} {recipe.name}",
        f"📍 {recipe.region_style}",
        f"⏱ {recipe.time_minutes} min · {recipe.difficulty.title()} · Serves {recipe.servings}",
        f"🎯 Texture: {recipe.texture}",
    ]
    if recipe.binder:
        lines.append(f"🧲 Binder: {recipe.binder}")
    lines += [
        "✅ You have: " + (", ".join(fmt(i) for i in have) or "-"),
        "🛒 You need: " + (", ".join(fmt(i, True) for i in need) or "nothing extra"),
        "📝 Steps:",
    ]
    lines += [f"   {n}. {s}" for n, s in enumerate(recipe.steps, 1)]
    lines.append(f"🔥 Rough calories: ~{recipe.calories_per_serving} kcal per serving (estimate)")
    lines.append(f"✨ Why it's special: {recipe.why_special}")
    if recipe.chef_tip:
        lines.append(f"👨‍🍳 Tip: {recipe.chef_tip}")
    if recipe.plating_idea:
        lines.append(f"🍽️ Plating idea: {recipe.plating_idea}")
    return "\n".join(lines)


def render_tips(recipe_set):
    lines = ["### 💡 Unlock even more recipes: add just ONE of these"]
    lines += [f"   + {t.add}  →  {t.unlocks}" for t in recipe_set.unlock_tips]
    return "\n".join(lines)


def save_text(ingredients, prefs, cards, tips):
    """The text that goes into the saved markdown file."""
    avoiding = ", ".join(prefs["allergies"]) or "nothing"
    header = (
        f"# Recipes for: {ingredients.strip()}\n\n"
        f"Mode: {prefs['mode']} · Diet: {prefs['diet']} · Cuisine: {prefs['cuisine']} · "
        f"Mood: {prefs['mood']} · Time limit: {prefs['time']} · Servings: {prefs['servings']}\n\n"
        f"Avoiding: {avoiding}\n\n"
    )
    footer = "\n\nRough guidance: taste and adjust as you cook. Always double-check ingredients and labels.\n"
    return header + "\n\n---\n\n".join(cards) + "\n\n---\n\n" + tips + footer


# ---------- 7. The program ----------
def main():
    prefs = ask_preferences()
    memory = load_memory()
    print("\n✅ Settings saved.")
    print("Commands: 'settings' to change them, 'taste' to see your favourites, 'forget' to clear them, 'quit' to stop.")
    while True:
        ingredients = input("\n🥕 What ingredients do you have? ")
        command = ingredients.strip().lower()
        if command == "quit":
            print("Happy cooking! 👋")
            break
        if command == "settings":
            prefs = ask_preferences()
            continue
        if command == "taste":
            print_taste(memory)
            continue
        if command == "forget":
            memory = {"liked": [], "shown": []}
            save_memory(memory)
            print("\n🧹 Taste profile cleared.")
            continue
        if not command:
            continue

        try:
            recipe_set, problems = get_recipes(ingredients, prefs, memory)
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
        tips = render_tips(recipe_set)
        print("\n" + "\n\n---\n\n".join(cards))
        print("\n" + tips)
        if problems:
            print("\n⚠️ Still not perfect after a second try:\n - " + "\n - ".join(problems))
        if prefs["allergies"] or prefs["diet"] == "Jain":
            print("\nℹ️ Always double-check ingredients and labels yourself.")
        print("\nRough guidance: taste and adjust as you cook.")

        # Taste memory: remember what was shown, and which dish you liked
        record_shown(memory, recipe_set.recipes)
        count = len(recipe_set.recipes)
        pick = input(f"\n⭐ Which one did you like most? (1-{count}, or Enter to skip): ").strip()
        if pick.isdigit() and 1 <= int(pick) <= count:
            liked = recipe_set.recipes[int(pick) - 1]
            record_like(memory, liked, ingredients)
            print(f"👍 Noted! I'll lean toward dishes like {liked.name} next time.")
        save_memory(memory)

        # Human approval: nothing is saved unless you say yes
        choice = input("\n💾 Save these recipes to the reports folder? (y/n): ").strip().lower()
        if choice == "y":
            path = save_report(
                "recipes_" + "_".join(clean_words(ingredients)[:3]),
                save_text(ingredients, prefs, cards, tips),
            )
            print("✅ Saved to:", path)
        else:
            print("Okay, not saved.")


if __name__ == "__main__":
    main()
