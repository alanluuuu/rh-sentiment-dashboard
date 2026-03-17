# RH Earnings Sentiment Analyzer

A tool that scores sentiment from RH (Restoration Hardware) earnings call 
transcripts and correlates management tone with forward stock returns at 
7, 14, 21, and 30 days post-earnings.

## What it's doing...

- Extracts text from earnings call PDFs and splits each transcript into 
  Management Prepared Remarks and Q&A sections
- Scores sentiment using a finance-specific Loughran-McDonald word list 
  across five dimensions: positive, negative, caution, confidence, and uncertainty
- Cross-checks with TextBlob ML-based polarity scoring
- Maps sentiment scores against forward stock returns pulled live from Yahoo Finance
- Outputs an interactive HTML dashboard with charts and a full scorecard

## How to run it!

1. Clone the repo
2. Set up a virtual environment
```bash
   python3 -m venv .venv
   source .venv/bin/activate
```
3. Install dependencies
```bash
   pip install -r requirements.txt
```
4. Add earnings call PDFs to the `transcripts/` folder
5. Run the analysis
```bash
   python3 analyze.py
```
6. Open `index.html` in your browser

## Key Findings

Across 4 earnings calls from April to December 2025, higher net sentiment 
scores directionally preceded stronger 30-day returns in 3 out of 4 cases. 
The exception was Q4 FY2025 where Liberation Day tariffs were announced on 
the same day as the call, overriding any sentiment signal entirely.

The Q&A section consistently produced a cleaner signal than prepared remarks, 
suggesting off-script language carries more predictive value than the 
pre-written shareholder letter.

## Stack

- Python — transcript parsing and sentiment scoring
- Yahoo Finance via yfinance — live price data
- Chart.js — dashboard visualizations
- GitHub Pages — hosting

## Disclaimer

For research and educational purposes only. Not financial advice.