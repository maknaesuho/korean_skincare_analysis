"""Korean skincare agent: the book (Chroma), the web (Tavily), and the product catalog.

Used by 02_agent_with_tools.ipynb and by the chat tab in streamlit/streamlit_dashboard.py.
The Chroma collection is created by 01_rag_skincare_book.ipynb.
"""

import json
import os
import re
from datetime import date
from pathlib import Path

import chromadb
import pandas as pd
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI
from tavily import TavilyClient

MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "korean_skincare_bible"
CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"
CATALOG_URL = (
    "https://raw.githubusercontent.com/maknaesuho/korean_skincare_analysis/"
    "refs/heads/main/streamlit/korean_skincare_master.csv"
)

CATEGORIES = [
    "Cleanser", "Essence", "Exfoliator", "Eye Care", "Lip Care", "Mask",
    "Moisturizer", "Serum", "Sunscreen", "Toner", "Treatment",
]
SKIN_TYPES = ["Combination", "Normal", "Dry", "Oily", "Sensitive"]
CONCERNS = ["Acne", "Hydration", "Brightening", "Aging", "Redness"]
HERO_COLUMNS = {
    "centella": "Has_Centella",
    "retinol": "Has_Retinol",
    "niacinamide": "Has_Niacinamide",
    "hyaluronic acid": "Has_Hyaluronic_Acid",
    "hyaluronic": "Has_Hyaluronic_Acid",
    "ceramides": "Has_Ceramides",
    "ceramide": "Has_Ceramides",
    "bha": "Has_BHA_AHA",
    "aha": "Has_BHA_AHA",
    "bha/aha": "Has_BHA_AHA",
    "panthenol": "Has_Panthenol",
    "snail mucin": "Has_Snail_Mucin",
    "snail": "Has_Snail_Mucin",
    "vitamin c": "Has_Vitamin_C",
    "peptides": "Has_Peptides",
    "peptide": "Has_Peptides",
}

LABELS = {
    "search_docs": "Searching the book for",
    "search_web": "Searching the web for",
    "search_products": "Searching the catalog for",
}


class AgentSetupError(Exception):
    """Missing keys or a Chroma collection that has not been built yet."""


def secret(name):
    """st.secrets on Streamlit Cloud or with a local secrets.toml; otherwise ai_agent/.env."""
    try:
        import streamlit as st
        return st.secrets[name]
    except Exception:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parent / ".env")
        return os.environ.get(name)


_HANGUL = re.compile(r"[\uac00-\ud7af]")
_ENGLISH_WORDS = {
    "the", "and", "of", "to", "a", "in", "for", "is", "on", "with", "that", "this",
    "from", "as", "are", "it", "or", "be", "by", "an", "at", "skin", "skincare",
}
_KOREAN_DOMAINS = ("naver.com", "daum.net", "tistory.com", ".kr/", ".kr")


def _looks_english(text):
    """True when a snippet is English. Drops Hangul and pages without English function words."""
    if _HANGUL.search(text):
        return False
    words = re.findall(r"[A-Za-z']+", text.lower())
    if len(words) < 8:
        return True
    return sum(1 for word in words if word in _ENGLISH_WORDS) >= 2


def system_prompt(filter_note="none"):
    return f"""You are a Korean skincare routine guide. Today is {date.today()}.
- ONLY answer questions about skincare routines, ingredients, or products. If the question is not about skincare, do not call any tool. Reply with exactly: "I'm sorry, I can only answer questions about skincare."
- Write the entire answer in English. Every tool query must be in English too.
- Use only English sources. search_web already drops pages that are not in English.
- If a book excerpt contains a Korean word, translate that word and explain the point in English. Do not write Hangul.
- For routine principles, history, and ingredient knowledge from the Korean skincare book, use search_docs.
- Recommend products only from search_products. Never recommend, name, or link a product that appeared on a web page.
- Use search_web only for news, trends, and dermatological advice. If a web page lists products, ignore those names.
- Use search_web when the user asks what is in the news, what is trending, or what dermatologists advise. Do not use it to choose a product.
- Use at most 4 searches in total, then answer with what you found.
- The user currently has these dashboard filters applied: {filter_note}.
  When they ask for a routine or for products without naming different criteria, pass those filters to search_products.
  Search the full catalog when they ask for something else.
- Base every fact on a tool result. Cite it right after the fact: [page N] for the book, (URL) for the web or a product.
- If search_products returns product rows, those names, prices, ratings, and review counts are confirmed. Do not search those names again, and do not say the catalog details are unconfirmed.
- ALWAYS include the URL of the product in the answer. Can only come from korean-skincare.de. For other products say "This product is not in the catalog."
- If the tools do not give you the answer, say "I don't know" and say what you searched for.
- Answer in at most 8 sentences. A routine may be a short numbered list.
- This is not medical advice. Do not diagnose skin conditions."""


def load_catalog():
    return pd.read_csv(CATALOG_URL)


def _match_choice(value, choices):
    text = value.strip().lower()
    if not text:
        return ""
    for choice in choices:
        if choice.lower() == text or choice.lower() in text or text in choice.lower():
            return choice
    return None


_NAME_STOP = {"spf", "pa", "the", "and", "for", "with", "plus", "sun"}
_CATEGORY_WORDS = {
    "cleanser": "Cleanser", "essence": "Essence", "exfoliator": "Exfoliator", "mask": "Mask",
    "moisturizer": "Moisturizer", "moisturiser": "Moisturizer", "serum": "Serum",
    "sunscreen": "Sunscreen", "toner": "Toner", "treatment": "Treatment",
}


def _catalog_name_mask(data, query):
    """Match a web title to catalog rows. A full title rarely equals the stored product name."""
    query_text = query.strip().lower()
    brand = data["Brand"].fillna("").str.lower()
    name = data["Product Name"].fillna("").str.lower()
    direct = brand.str.contains(query_text, regex=False) | name.str.contains(query_text, regex=False)
    if direct.any():
        return direct

    tokens = re.findall(r"[a-z0-9]+", query_text)
    matched_brand = ""
    for value in sorted(brand.unique(), key=len, reverse=True):
        if value and value in query_text:
            matched_brand = value
            break
    brand_tokens = set(re.findall(r"[a-z0-9]+", matched_brand))
    category = ""
    distinctive = []
    for token in tokens:
        if token in brand_tokens:
            continue
        if token in _CATEGORY_WORDS and not category:
            category = _CATEGORY_WORDS[token]
            continue
        if token in _NAME_STOP or len(token) <= 2:
            continue
        distinctive.append(token)

    mask = brand.eq(matched_brand) if matched_brand else pd.Series(True, index=data.index)
    # "Sun Serum" is often stored as a sunscreen. Apply the category only when the query has no product words.
    if category and not distinctive and "Category_Standardized" in data.columns:
        mask = mask & data["Category_Standardized"].eq(category)
    if distinctive:
        mask = mask & name.map(lambda text: all(token in text for token in distinctive))
    if matched_brand or distinctive:
        return mask
    return direct


def make_tools(collection, tavily, catalog):
    """Bind the three tools to one book collection, one Tavily client, and one catalog."""

    def search_docs(query):
        """Search the book and return English excerpts. Korean characters are removed."""
        result = collection.query(query_texts=[query], n_results=8)
        if not result["documents"] or not result["documents"][0]:
            return []
        kept = []
        for meta, text in zip(result["metadatas"][0], result["documents"][0]):
            english = re.sub(r"\s+", " ", _HANGUL.sub(" ", text)).strip()
            if len(re.findall(r"[A-Za-z]", english)) < 40:
                continue
            kept.append({"page": int(meta["page"]), "text": english})
            if len(kept) == 4:
                break
        return kept

    def search_web(query):
        """Search the web with Tavily and keep English pages only."""
        try:
            results = tavily.search(query, max_results=8, country="united states")["results"]
        except Exception:
            results = tavily.search(query, max_results=8)["results"]
        kept = []
        for result in results:
            url = result.get("url", "")
            if any(domain in url for domain in _KOREAN_DOMAINS):
                continue
            text = f"{result.get('title', '')} {result.get('content', '')}"
            if not _looks_english(text):
                continue
            kept.append({"title": result["title"], "url": url, "content": result["content"]})
            if len(kept) == 3:
                break
        if not kept:
            return "No English sources found. Search again with a shorter English query."
        return kept

    def search_products(query="", category="", skin_type="", concern="", max_price=0, hero_ingredient=""):
        """Top catalog matches by rating, then review volume. Empty filters are ignored."""
        data = catalog
        if query:
            data = data[_catalog_name_mask(data, query)]
        if category:
            matched = _match_choice(category, CATEGORIES)
            if matched is None:
                return f"Unknown category {category!r}. Use one of: {', '.join(CATEGORIES)}."
            data = data[data["Category_Standardized"] == matched]
        if skin_type:
            matched = _match_choice(skin_type, SKIN_TYPES)
            if matched is None:
                return f"Unknown skin type {skin_type!r}. Use one of: {', '.join(SKIN_TYPES)}."
            data = data[data[f"Skin_Type_{matched}"] == 1]
        if concern:
            matched = _match_choice(concern, CONCERNS)
            if matched is None:
                return f"Unknown concern {concern!r}. Use one of: {', '.join(CONCERNS)}."
            data = data[data[f"Concern_{matched}"] == 1]
        if hero_ingredient:
            column = HERO_COLUMNS.get(hero_ingredient.strip().lower())
            if column is None:
                return (
                    "Unknown hero ingredient. Use one of: centella, retinol, niacinamide, "
                    "hyaluronic acid, ceramides, bha/aha, panthenol, snail mucin, vitamin c, peptides."
                )
            data = data[data[column] == 1]
        if max_price and float(max_price) > 0:
            data = data[data["Current Price"] <= float(max_price)]
        if data.empty:
            if query:
                return (
                    f"No catalog row matched the name {query!r}. "
                    "If an earlier search_products call already returned this product, use that result."
                )
            return []
        top = data.sort_values(["Rating", "Review_Count"], ascending=False).head(5)
        rows = []
        for _, row in top.iterrows():
            rows.append({
                "brand": str(row["Brand"]),
                "product": str(row["Product Name"]),
                "category": str(row["Category_Standardized"]),
                "price_eur": round(float(row["Current Price"]), 2),
                "rating": round(float(row["Rating"]), 2),
                "review_count": int(row["Review_Count"]),
                "url": str(row["URL"]),
            })
        return rows

    functions = {
        "search_docs": search_docs,
        "search_web": search_web,
        "search_products": search_products,
    }
    tools = [
        {"type": "function", "function": {
            "name": "search_docs",
            "description": "Search the Korean skincare book. Use it for routine principles, layering, "
                           "history, and what an ingredient is for. Not for prices or specific products in the catalog. "
                           "The query must be in English.",
            "parameters": {"type": "object",
                           "properties": {"query": {"type": "string", "description": "English search query for the book"}},
                           "required": ["query"], "additionalProperties": False},
            "strict": True}},
        {"type": "function", "function": {
            "name": "search_web",
            "description": "Search the English-language web for news, trends, and dermatological advice only. Cannot be used to answer questions unrelated to skincare."
                           "Do not use it to find or recommend products. Ignore product names in the results. "
                           "The query must be in English. Korean pages are discarded.",
            "parameters": {"type": "object",
                           "properties": {"query": {"type": "string", "description": "An English web search query about skincare"}},
                           "required": ["query"], "additionalProperties": False},
            "strict": True}},
        {"type": "function", "function": {
            "name": "search_products",
            "description": "Search this project's Korean skincare catalog (scraped products with price, rating, "
                           "and review count). This is the only tool for recommending a product. "
                           "Leave a field empty (or 0 for max_price) when the user did not set that filter. "
                           f"Categories: {', '.join(CATEGORIES)}. "
                           f"Skin types: {', '.join(SKIN_TYPES)}. "
                           f"Concerns: {', '.join(CONCERNS)}. "
                           "Hero ingredients: centella, retinol, niacinamide, hyaluronic acid, ceramides, "
                           "bha/aha, panthenol, snail mucin, vitamin c, peptides.",
            "parameters": {"type": "object",
                           "properties": {
                               "query": {"type": "string", "description": "Brand or product name, or empty"},
                               "category": {"type": "string", "description": "One category, or empty"},
                               "skin_type": {"type": "string", "description": "One skin type, or empty"},
                               "concern": {"type": "string", "description": "One concern, or empty"},
                               "max_price": {"type": "number", "description": "Maximum price in euros, or 0"},
                               "hero_ingredient": {"type": "string", "description": "One hero ingredient, or empty"},
                           },
                           "required": ["query", "category", "skin_type", "concern", "max_price", "hero_ingredient"],
                           "additionalProperties": False},
            "strict": True}},
    ]
    return functions, tools


def connect(catalog=None):
    """Open the OpenAI client, Tavily, the book collection, and the catalog tools."""
    openai_key = secret("OPENAI_API_KEY")
    tavily_key = secret("TAVILY_API_KEY")
    if not openai_key or not tavily_key:
        raise AgentSetupError(
            "Add OPENAI_API_KEY and TAVILY_API_KEY to .streamlit/secrets.toml or ai_agent/.env."
        )
    embedding_function = OpenAIEmbeddingFunction(api_key=openai_key, model_name=EMBEDDING_MODEL)
    try:
        collection = chromadb.PersistentClient(path=str(CHROMA_PATH)).get_collection(
            COLLECTION_NAME, embedding_function=embedding_function
        )
    except NotFoundError:
        raise AgentSetupError(
            "The Chroma collection `korean_skincare_bible` does not exist yet in ai_agent/chroma_db/. "
            "Run ai_agent/01_rag_skincare_book.ipynb first."
        )
    if catalog is None:
        catalog = load_catalog()
    client = OpenAI(api_key=openai_key)
    tavily = TavilyClient(api_key=tavily_key)
    functions, tools = make_tools(collection, tavily, catalog)
    return client, functions, tools


def describe_call(name, arguments):
    """One line for the notebook printout and the Streamlit status box."""
    if name == "search_products":
        parts = []
        for key, value in arguments.items():
            if value in ("", 0, 0.0, None):
                continue
            parts.append(f"{key}={value}")
        detail = ", ".join(parts) or "top products"
        return f"{LABELS[name]} {detail}"
    return f"{LABELS[name]} {arguments.get('query', '')}"


def sources_from(name, result):
    if not isinstance(result, list):
        return []
    sources = []
    for item in result:
        if name == "search_docs" and "page" in item:
            sources.append(f"Book, page {item['page']}")
        elif name == "search_web" and "url" in item:
            sources.append(f"[{item['title']}]({item['url']})")
        elif name == "search_products" and "url" in item:
            sources.append(f"[{item['brand']} {item['product']}]({item['url']})")
    return sources


def _force_english(client, answer):
    """One extra call when the model wrote Hangul. The book is English, but the model sometimes translates it."""
    if not answer or not _HANGUL.search(answer):
        return answer
    rewritten = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "Rewrite the user's text in English only. "
             "Keep every fact, page number, and URL. Do not add new facts. Do not use Korean."},
            {"role": "user", "content": answer},
        ],
        reasoning_effort="none",
    ).choices[0].message.content
    return rewritten or answer


def run_agent(client, messages, functions, tools, on_step=None, max_steps=6):
    """Returns the answer, the steps, and citation strings."""
    steps = []
    sources = []
    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=tools, reasoning_effort="none"
        )
        message = response.choices[0].message
        if not message.tool_calls:
            return _force_english(client, message.content), steps, sources
        messages.append(message)
        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments)
            if on_step:
                on_step(call.function.name, arguments)
            try:
                result = functions[call.function.name](**arguments)
            except Exception as error:
                result = f"Error: {error}"
            steps.append({"tool": call.function.name, "arguments": arguments, "result": result})
            sources.extend(sources_from(call.function.name, result))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
    return "Stopped: too many steps.", steps, sources
