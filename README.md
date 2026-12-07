# 🥗 AI Nutrition & Recipe Agent

An intelligent AI nutrition assistant built with **Python**, **Google Gemini**, **RAG (PDF search)**, and **Tavily Web Search**. Given the ingredients in your fridge, it searches your personal recipe collection first, finds real-time ingredient substitutes via web search when needed, and generates step-by-step meals with calorie estimates.

## ✨ Key Features
- **Fridge-to-Meal Planning:** Suggests practical, healthy meals using the exact ingredients you already have on hand.
- **RAG over Personal Recipe PDFs:** Retrieves matching recipes directly from your local PDF library (`rag_tools.py`).
- **Autonomous Web Substitute Search:** Uses the Tavily Search API (`web_tools.py`) as a Gemini tool call to find real substitutes for missing ingredients.
- **Step-by-Step Recipes & Calories:** Outputs clear cooking steps (max 4 steps per dish) along with rough calorie counts per serving.
- **Markdown Report Export:** Saves generated meal plans directly to a `reports/` folder (`report_tools.py`).

## 🛠️ Tech Stack
- **Language:** Python
- **AI / LLM:** Google Gemini (`google-genai` SDK with automatic function calling)
- **Retrieval (RAG):** Custom PDF indexing & search (`rag_tools.py`)
- **Web Search Tool:** Tavily API (`web_tools.py`)

## 🚀 Getting Started
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd nutrition-agent
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   Create a `.env` file in the root directory and add your keys:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   TAVILY_API_KEY=your_tavily_api_key_here
   ```
4. **Run the agent:**
   ```bash
   python main.py
   ```
