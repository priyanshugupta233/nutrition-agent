from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from rag_tools import search_docs
from web_tools import find_substitute
from report_tools import save_report
import os
import time


load_dotenv()

# First = main model, second = backup.
MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]

# vertexai=True is required when using an AQ. Vertex AI Express API key.
# (If you switch to a standard AI Studio key starting with AIzaSy..., remove vertexai=True)
api_key = os.getenv("GEMINI_API_KEY", "").strip()
client = genai.Client(
    vertexai=api_key.startswith("AQ."),
    api_key=api_key
)

CHEF_RULES = """You are a friendly home-cooking chef and nutrition helper.
- You are given recipe excerpts from the user's own recipe PDFs. Base your suggestions on them first.
- Suggest up to 2 simple meals using mainly the user's ingredients. Name the source PDF when you use one.
- For each meal: name, short steps (max 4), and rough calories per serving.
- You have a tool called web_substitute_search. If a dish needs a MAIN ingredient the user did not list
  (for example cashews for a creamy sauce), call it for that ingredient (at most 2 calls).
- Only write "according to a web search" for a substitute that appears in that tool's results,
  and only for the ingredient you actually searched. Never claim a web search you did not make.
- Any other substitute idea must be labelled "(my own suggestion)".
- Do NOT search for ordinary spices or pantry basics (salt, oil, turmeric, cumin, etc.).
- If the excerpts do not match the ingredients, say so briefly, then give a general idea labelled
  "General idea (not from your PDFs)".
- Keep the whole answer short and easy to read."""


_search_cache = {}


def web_substitute_search(ingredient: str) -> dict:
    """Search the web for substitutes for a missing cooking ingredient.

    Args:
        ingredient: The missing ingredient, for example "cashews" or "cream".

    Returns:
        A dictionary with a list of web results (title, snippet, url).
    """
    key = ingredient.strip().lower()
    if key not in _search_cache:
        print(f"\n🌐 Web search: substitute for {ingredient}")
        _search_cache[key] = {"results": find_substitute(ingredient)}
    return _search_cache[key]


def ask_gemini(prompt):
    """Try each model. On a 429, move to the next model. On a busy server, wait and retry."""
    last_error = None
    for attempt in range(3):
        server_busy = False
        for model in MODELS:
            try:
                return client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=CHEF_RULES,
                        tools=[web_substitute_search],
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(
                            maximum_remote_calls=3
                        ),
                    ),
                )
            except errors.APIError as e:
                print(f"   ({model}: error {e.code} - {e.message})")
                if e.code not in (429, 500, 503, 504):
                    raise                      # a real bug: don't hide it
                last_error = e
                if e.code != 429:
                    server_busy = True
        if not server_busy:
            break                              # every model is over its limit: waiting seconds won't help
        wait = 4 * (2 ** attempt)              # 4s, 8s, 16s
        print(f"⏳ Gemini is busy, retrying in {wait}s...")
        time.sleep(wait)
    raise last_error


while True:
    ingredients = input("\n🥕 What's in your fridge? (type 'quit' to stop): ")
    if ingredients.strip().lower() == "quit":
        print("Happy cooking! 👋")
        break

    # 1. Retrieve from your PDFs
    hits = search_docs(f"Recipes using: {ingredients}", n_results=4)
    context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # 2. Augment
    prompt = f"Ingredients I have: {ingredients}\n\nRecipe excerpts from my PDFs:\n{context}"

    # 3. Generate (Gemini may call the web tool by itself)
    try:
        response = ask_gemini(prompt)
    except errors.APIError as e:
        if e.code == 429:
            print("\n⛔ Free-tier limit reached. Wait a few minutes (or until your daily limit resets), then try again.")
        elif e.code == 401:
            print("\n🔑 Authentication error (401): Check that your GEMINI_API_KEY in .env is valid and active.")
        else:
            print(f"\n😕 Gemini error ({e.code}): {e.message}")
        continue

    print("\n📚 Looked at:", ", ".join(sorted({h["source"] for h in hits})))
    print("\n" + response.text)

    choice = input("\n💾 Save this meal plan to the reports folder? (y/n): ").strip().lower()
    if choice == "y":
        name = "meal_plan_" + "_".join(ingredients.lower().split()[:3])
        path = save_report(
            name,
            f"# Meal plan\n\nIngredients: {ingredients}\n\n{response.text}",
        )
        print("✅ Saved to:", path)
    else:
        print("Okay, not saved.")
