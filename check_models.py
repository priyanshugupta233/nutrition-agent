import os
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Put model names exactly as shown in Google AI Studio.
MODELS = ["gemini-3.5-flash", "gemini-3.6-flash"]

for model in MODELS:
    try:
        reply = client.models.generate_content(model=model, contents="Reply with the word OK")
        print(f"✅ {model}: works -> {reply.text.strip()}")
    except errors.APIError as e:
        print(f"❌ {model}: error {e.code}")