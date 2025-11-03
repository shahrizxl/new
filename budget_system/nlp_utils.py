import re
import spacy
from rapidfuzz import fuzz, process

# Load spaCy English model (make sure you ran: python -m spacy download en_core_web_sm)
nlp = spacy.load("en_core_web_sm")

# --- Keyword Lists ---
EXPENSE_KEYWORDS = [
    "spend", "spent", "pay", "paying", "paid", "buy", "bought", "purchase",
    "purchased", "use", "used", "give", "gave", "lose", "lost",
    "gone", "cost", "deduct", "withdraw", "debit", "charge", "charged", "fee",
    "payment", "shopping", "fare", "toll","take", "taken", "donate", "donated", "tip", "tipped" 
]

INCOME_KEYWORDS = [
    "receive", "received", "get", "got", "earn", "earned",
    "income", "salary", "win", "won", "gain", "gained",
    "allowance", "bonus", "gift", "parents", "freelance",
    "deposit", "credit", "added", "top-up", "top up",
    "topup", "refund", "rebate", "cashback", "reward", "payback",
    "dividend", "interest", "profit", "return", "sell", "sold"
]

CATEGORIES = {
    "food": ["food", "lunch", "dinner", "snack", "meal", "drink", "coffee", "restaurant",
             "cafe", "groceries", "supermarket", "grocery", "fast food", "mcdonald", "kfc",
             "burger", "pizza", "starbucks", "tea", "breakfast", "brunch", "bakery", "dessert",
             "cake", "ice cream", "juice", "boba", "bubble tea", "nasi lemak", "roti canai",
             "teh tarik", "char kway teow", "laksa", "satay", "dim sum", "ramen", "sushi", "noodles","eat"],

    "transport": ["grab", "bus", "train", "taxi", "fuel", "petrol", "car", "lrt", "uber", "ride",
              "transport", "metro", "fare", "toll", "parking", "bike", "scooter", "motorcycle",
              "tram", "ferry", "cab", "transit", "commute", "vehicle", "gasoline", "diesel"],

    "entertainment": ["movie", "game", "concert", "music", "cinema", "theater", "theatre", "netflix", "spotify",
                      "hulu", "disney+", "amusement park", "zoo", "museum", "festival", "show", "event", "sports", "ticket",
                      "streaming", "video game", "board game", "puzzle", "arcade", "bowling", "karaoke", "comedy club", "gaming", "esports", "tournament"],

    "shopping": ["clothes", "shoes", "book", "fashion", "shopping", "bag", "apparel", "accessory", "jewelry", "gadget",
              "electronics", "device", "outfit", "wardrobe", "boutique", "mall", "retail", "store", "market", "discount", "coupon", "voucher", "gift shop"],

    # REMOVED "salary" from bills to prevent logical conflict
    "bills": ["bill", "internet", "electric", "water", "phone", "subscription", "rent", "utilities", "gas", "cable", "tnb",
              "streaming service", "insurance", "tax", "loan", "mortgage", "credit card", "staff", "worker", "employee"],

    "income": ["salary", "allowance", "bonus", "parents", "gift", "freelance", "work", "deposit", "refund", "rebate",
                "cashback", "reward", "dividend", "interest", "profit", "return", "sell", "sold", "commission", "royalty",
                "stipend", "grant", "pension", "annuity", "rental income", "capital gain", "side hustle", "part-time job",
                "full-time job", "overtime pay", "tips", "donation", "crowdfunding", "sponsorship", "affiliate marketing",
                "ad revenue", "merchandise sales", "consulting fee", "training fee", "speaking fee", "webinar fee",
                "course fee", "workshop fee", "event fee", "tutoring fee", "coaching fee", "mentoring fee",
                "subscription revenue", "membership fee", "licensing fee", "franchise fee", "royalty income",
                "resale income", "referral bonus", "performance bonus", "year-end bonus"]
}


# --- Helper Functions ---

def lemmatize(text):
    """Convert text into base word forms (buying → buy, paid → pay)."""
    doc = nlp(text.lower())
    return [token.lemma_ for token in doc]


def extract_amount(text):
    """
    FIXED: Extracts RM amount, prioritizing currency-explicit values to prevent
    duplicate extraction when both 'RM' and a number are present.
    Returns a list of unique floats.
    """
    text_lower = text.lower()
    amounts = set()  # Use a set to automatically handle potential duplicates
    
    # 1. Match amounts explicitly tied to 'rm' (e.g., RM20, 20 rm, RM 50.00)
    # The pattern captures the number part only:
    currency_pattern = r'(?:rm\s*|)(\d+(?:\.\d{1,2})?)(?:\s*rm|)'
    currency_matches = re.findall(currency_pattern, text_lower)
    
    for match in currency_matches:
        if match:
            amounts.add(float(match))

    # 2. Fallback: If NO amounts were found with 'RM', look for plain numbers.
    if not amounts:
        # Match standalone numbers (e.g., "I spent 50")
        plain_number_pattern = r'\b\d+(?:\.\d{1,2})?\b'
        plain_matches = re.findall(plain_number_pattern, text_lower)
        for match in plain_matches:
            amounts.add(float(match))

    # Convert the set back to a list
    return list(amounts)


def detect_transaction_type(text):
    """Detect if message is income or expense."""
    lemmas = lemmatize(text)
    text_lower = text.lower()

    has_expense = any(word in lemmas or re.search(rf"\b{re.escape(word)}\b", text_lower) for word in EXPENSE_KEYWORDS)
    has_income = any(word in lemmas or re.search(rf"\b{re.escape(word)}\b", text_lower) for word in INCOME_KEYWORDS)

    if has_expense and has_income:
        # Priority for common expense words
        if any(re.search(rf"\b{re.escape(w)}\b", text_lower) for w in ["pay", "paid", "spend", "spent", "buy", "bought", "gave", "give"]):
            return "expense"
        else:
            return "income"
    elif has_expense:
        return "expense"
    elif has_income:
        return "income"
    else:
        return "unknown"


def detect_category(text, transaction_type):
    """Find matching category based on transaction type, with fuzzy matching support."""
    text_lemmas = lemmatize(text)
    text_lower = text.lower()

    # Use dict comprehension to filter out categories based on transaction type
    expense_categories = {k: v for k, v in CATEGORIES.items() if k != "income"}
    income_categories = {"income": CATEGORIES["income"]}
    categories_to_check = income_categories if transaction_type == "income" else expense_categories

    # --- Exact or lemma-based matching first ---
    for category, keywords in categories_to_check.items():
        for word in keywords:
            if word in text_lemmas or re.search(rf"\b{re.escape(word)}\b", text_lower):
                return category

    # --- Fuzzy matching fallback (handles typos like 'dinnner', 'coffe', etc.) ---
    for token in text_lower.split():
        fuzzy_cat = match_category(token)
        if fuzzy_cat != "uncategorized":
            return fuzzy_cat

    # --- Default fallback if nothing matches ---
    return "income" if transaction_type == "income" else "other"

def match_category(word):
    """
    Use fuzzy matching to find the most similar category keyword.
    Returns the category name if similarity > 80, else 'uncategorized'.
    """
    best_category = "uncategorized"
    highest_score = 0

    # Loop through all category keyword lists
    for category, keywords in CATEGORIES.items():
        best_match = process.extractOne(word, keywords, scorer=fuzz.ratio)
        if best_match:
            match_word, score, _ = best_match
            if score > highest_score and score > 80:  # 80% similarity threshold
                best_category = category
                highest_score = score

    return best_category

def analyze_single_message(text):
    """Analyze one transaction."""
    transaction_type = detect_transaction_type(text)
    amounts = extract_amount(text) # This function is now fixed to return unique amounts
    category = detect_category(text, transaction_type)

    # Heuristic: if type unknown but amount exists, infer type from category
    if transaction_type == "unknown" and amounts:
        if category in CATEGORIES and category != "income":
            transaction_type = "expense"
        elif category == "income":
            transaction_type = "income"

    if not amounts:
        # Return a single transaction object, even if amount is None
        return [{"type": transaction_type, "amount": None, "category": category}]
    
    # This loop now runs once for income messages thanks to the fix in extract_amount
    return [{"type": transaction_type, "amount": amount, "category": category} for amount in amounts]


def analyze_message(text):
    """Analyze multiple transactions in a long message."""
    text_parts = re.split(r"\band\b|\bbut\b|,|\balso\b", text, flags=re.IGNORECASE)
    results = []
    for part in text_parts:
        part = part.strip()
        if part:
            results.extend(analyze_single_message(part))
            
    # Remove any results where the amount is None, unless type is 'unknown' (optional)
    # The Flask app already handles the 'if t.get('amount')' check, so this is fine.
    
    return results

# --- Interactive Mode ---
if __name__ == "__main__":
    print("💬 SmartChat Budget NLP Tester")
    print("Type a message (e.g. 'Bought lunch for RM12'). Type 'exit' to quit.\n")

    while True:
        msg = input("You: ")
        if msg.lower() in ["exit", "quit"]:
            print("Goodbye! 👋")
            break
        results = analyze_message(msg)
        for r in results:
            print("🧠 Detected:", r)

        # Optional: totals
        total_expense = sum(r['amount'] for r in results if r['type']=='expense' and r['amount'])
        total_income = sum(r['amount'] for r in results if r['type']=='income' and r['amount'])
        print(f"💸 Total expense: RM{total_expense}, Total income: RM{total_income}\n")