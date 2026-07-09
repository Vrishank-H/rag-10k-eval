"""Download 10-K filings from SEC EDGAR and save cleaned plain text.

SEC requires a real identifying User-Agent on every request (their servers
block generic ones) — set SEC_USER_AGENT below to "Your Name your@email.com"
before running this.

sec-edgar-downloader's on-disk layout has changed across versions; if
extract_all() doesn't find your files, run `find data/raw -name "*.htm*"`
and adjust the ticker-from-path logic below to match.
"""
import re
from pathlib import Path

from bs4 import BeautifulSoup
from sec_edgar_downloader import Downloader

from src.config import DATA_RAW, DATA_PROCESSED, TICKERS

SEC_USER_AGENT = "resume-rag-project your_email@example.com"


def download_filings(tickers=TICKERS, limit: int = 1):
    dl = Downloader("resume-rag-project", SEC_USER_AGENT, DATA_RAW)
    for ticker in tickers:
        print(f"Downloading latest 10-K for {ticker}...")
        dl.get("10-K", ticker, limit=limit)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_all():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    for filing_path in DATA_RAW.rglob("*.htm*"):
        # sec-edgar-downloader layout: data/raw/sec-edgar-filings/<ticker>/10-K/<accession>/file.htm
        parts = filing_path.parts
        ticker = parts[parts.index("10-K") - 1] if "10-K" in parts else filing_path.stem
        text = html_to_text(filing_path.read_text(errors="ignore"))
        if len(text) < 1000:
            continue  # skip exhibit/index files, keep the main filing doc
        out_path = DATA_PROCESSED / f"{ticker}.txt"
        out_path.write_text(text, encoding="utf-8")
        print(f"Saved {out_path} ({len(text):,} chars)")


if __name__ == "__main__":
    download_filings()
    extract_all()
