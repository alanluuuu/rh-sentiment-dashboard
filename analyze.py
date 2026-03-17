"""
RH Earnings Call Sentiment Analyzer
====================================
workflow !!! : reads earnings call PDFs, pulls live RH closing prices from Yahoo Finance,
runs sentiment analysis using the Loughran-McDonald finance lexicon + TextBlob,
and outputs a JSON file used by the dashboard. --> (lexicon that labels specific words as confident/not confident)

Usage:
    python analyze.py

Requirements:
    pip install -r requirements.txt

Outputs:
    data/sentiment_results.json
"""

import json
import re
import os
import pandas as pd
import yfinance as yf
from textblob import TextBlob
from pypdf import PdfReader

# ── CONFIG ─────────────────────────────────────────────────────────────────

TICKER     = "RH"
START_DATE = "2020-01-01"

CALLS = [
    {
        "label":   "Q4 FY2025",
        "date":    "2025-04-02",
        "quarter": "Q4 2025 Earnings Call",
        "file":    "transcripts/RH_Q4_FY2025.pdf"
    },
    {
        "label":   "Q1 FY2026",
        "date":    "2025-06-12",
        "quarter": "Q1 2026 Earnings Call",
        "file":    "transcripts/RH_Q1_FY2026.pdf"
    },
    {
        "label":   "Q2 FY2026",
        "date":    "2025-09-11",
        "quarter": "Q2 2026 Earnings Call",
        "file":    "transcripts/RH_Q2_FY2026.pdf"
    },
    {
        "label":   "Q3 FY2026",
        "date":    "2025-12-11",
        "quarter": "Q3 2026 Earnings Call",
        "file":    "transcripts/RH_Q3_FY2026.pdf"
    },
]

OUTPUT_FILE = "data/sentiment_results.json"

# ── LOUGHRAN-MCDONALD WORD LISTS ──────────────────────────────────────────

POSITIVE_WORDS = set([
    'strong', 'confident', 'optimistic', 'growth', 'opportunity', 'exciting',
    'excellent', 'outperform', 'gain', 'positive', 'profit', 'success',
    'achieve', 'momentum', 'lead', 'innovative', 'disruptive', 'expand',
    'thrive', 'win', 'best', 'great', 'incredible', 'extraordinary',
    'remarkable', 'proud', 'excited', 'accelerate', 'dominant', 'record',
    'outperforming', 'outperformed', 'inflection', 'strategic', 'vision',
    'leapfrog', 'breakthrough', 'fantastic', 'tremendous', 'unique', 'iconic',
    'immersive', 'distinctive', 'impressive', 'powerful', 'amazing',
    'celebrate', 'love', 'enthusiastic', 'advantage', 'robust', 'significant',
    'meaningful', 'improved', 'improvements', 'better',
])

NEGATIVE_WORDS = set([
    'uncertain', 'uncertainty', 'challenging', 'challenge', 'difficult',
    'difficulty', 'risk', 'risks', 'volatile', 'volatility', 'headwind',
    'headwinds', 'slow', 'slowdown', 'miss', 'missed', 'decline', 'declined',
    'weak', 'weakness', 'pressure', 'concern', 'disruption', 'disrupted',
    'disappointing', 'negative', 'below', 'lower', 'tariff', 'tariffs',
    'worst', 'bad', 'problem', 'problems', 'issue', 'issues', 'debt',
    'worry', 'worried', 'fear', 'chaos', 'chaotic', 'painful', 'pain',
    'delayed', 'delay', 'losses', 'losing', 'collapse', 'crisis',
    'unfortunate', 'hurts', 'hurt',
])

CAUTION_WORDS = set([
    'may', 'might', 'could', 'should', 'would', 'expect', 'believe', 'think',
    'hope', 'assume', 'possible', 'potentially', 'perhaps', 'uncertain',
    'unclear', 'estimate', 'approximately', 'preliminary', 'if', 'unless',
    'provided', 'depending', 'assuming', 'anticipate', 'foresee', 'project',
    'guidance', 'outlook', 'forecast',
])

CONFIDENCE_WORDS = set([
    'will', 'shall', 'definitely', 'certainly', 'absolutely', 'clearly',
    'confident', 'committed', 'determined', 'focused', 'targeted', 'ready',
    'outperform', 'leading', 'highest', 'best', 'strongest', 'ahead',
    'exceed', 'proven', 'demonstrated',
])

UNCERTAINTY_WORDS = set([
    'uncertain', 'uncertainty', 'unpredictable', 'unclear', 'unknown',
    'volatile', 'risk', 'risky', 'challenging', 'difficult', 'concern',
    'worried', 'cautious', 'hesitant', 'monitor', 'watch', 'assess',
    'evaluate',
])


# ── PRICE DATA ─────────────────────────────────────────────────────────────

def load_price_data(ticker: str, start: str) -> pd.DataFrame:
    print(f"  Fetching {ticker} price history from Yahoo Finance...")
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False)
    df = df[['Close']].reset_index()
    df.columns = ['date', 'close']
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
    df = df.sort_values('date').reset_index(drop=True)
    print(f"  {len(df)} trading days loaded ({df['date'].min().date()} to {df['date'].max().date()})")
    return df


# ── TEXT HELPERS ───────────────────────────────────────────────────────────

def extract_text(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

def split_sections(text: str):
    markers = ["Question And Answer", "Q & A", "Q&A", "QUESTION AND ANSWER"]
    split_at = len(text)
    for m in markers:
        idx = text.find(m)
        if 0 < idx < split_at:
            split_at = idx
    return text[:split_at], text[split_at:]


def word_count(text: str) -> int:
    return max(len(re.findall(r'\b[a-zA-Z]+\b', text)), 1)


def count_set(text: str, word_set: set) -> int:
    words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
    return sum(1 for w in words if w in word_set)


def analyze_section(text: str) -> dict:
    blob = TextBlob(text)
    wc = word_count(text)
    pos_rate         = count_set(text, POSITIVE_WORDS)    / wc * 100
    neg_rate         = count_set(text, NEGATIVE_WORDS)    / wc * 100
    caution_rate     = count_set(text, CAUTION_WORDS)     / wc * 100
    confidence_rate  = count_set(text, CONFIDENCE_WORDS)  / wc * 100
    uncertainty_rate = count_set(text, UNCERTAINTY_WORDS) / wc * 100
    return {
        "polarity":         round(blob.sentiment.polarity,     4),
        "subjectivity":     round(blob.sentiment.subjectivity, 4),
        "pos_rate":         round(pos_rate,           4),
        "neg_rate":         round(neg_rate,            4),
        "caution_rate":     round(caution_rate,        4),
        "confidence_rate":  round(confidence_rate,     4),
        "uncertainty_rate": round(uncertainty_rate,    4),
        "net_sentiment":    round(pos_rate - neg_rate,  4),
        "conf_ratio":       round(confidence_rate / max(uncertainty_rate, 0.01), 4),
        "word_count":       wc,
    }


def get_forward_return(earnings_date: str, days: int, prices: pd.DataFrame):
    ed = pd.Timestamp(earnings_date)
    after = prices[prices['date'] >= ed]
    if after.empty:
        return None
    base_price = float(after.iloc[0]['close'])
    base_date  = after.iloc[0]['date']
    future = prices[prices['date'] >= base_date + pd.Timedelta(days=days)]
    if future.empty:
        return None
    return round((float(future.iloc[0]['close']) - base_price) / base_price * 100, 2)


# ── MAIN ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("RH Earnings Sentiment Analyzer")
    print("=" * 50)

    prices = load_price_data(TICKER, START_DATE)

    results = []
    for call in CALLS:
        print(f"\nProcessing {call['label']} ({call['date']})...")

        if not os.path.exists(call['file']):
            print(f"  WARNING: file not found -> {call['file']}")
            print(f"  Skipping. Add the PDF to the transcripts/ folder.")
            continue

        text     = extract_text(call['file'])
        mgmt, qa = split_sections(text)

        result = {
            "label":      call['label'],
            "date":       call['date'],
            "quarter":    call['quarter'],
            "management": analyze_section(mgmt),
            "qa":         analyze_section(qa),
            "combined":   analyze_section(text),
            "returns": {
                "ret_7d":  get_forward_return(call['date'],  7, prices),
                "ret_14d": get_forward_return(call['date'], 14, prices),
                "ret_21d": get_forward_return(call['date'], 21, prices),
                "ret_30d": get_forward_return(call['date'], 30, prices),
            }
        }

        print(f"  Net sentiment : {result['combined']['net_sentiment']}")
        print(f"  Polarity      : {result['combined']['polarity']}")
        print(f"  Returns       : {result['returns']}")
        results.append(result)

    os.makedirs("data", exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Inject data into index.html so it works without a server
    if os.path.exists("index.html"):
        with open("index.html", 'r') as f:
            html = f.read()
        injected = json.dumps(results, indent=2, default=str)
        # Replace everything between the DATA markers
        import re
        html = re.sub(
            r'const DATA = \[.*?\];',
            f'const DATA = {injected};',
            html,
            flags=re.DOTALL
        )
        with open("index.html", 'w') as f:
            f.write(html)
        print(f"  Dashboard updated with latest data.")

    print(f"\n{'=' * 50}")
    print(f"Done. Results written to {OUTPUT_FILE}")
    print(f"Open index.html in your browser to see the dashboard.")
    print(f"{'=' * 50}")

if __name__ == "__main__":
    main()