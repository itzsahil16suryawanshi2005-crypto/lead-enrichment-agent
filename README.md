# Autonomous Lead Enrichment Agent

A lightweight, resilient Python data pipeline that crawls company websites with headless Playwright, cleans HTML to Markdown, and extracts structured B2B lead intelligence using Groq + Instructor + Pydantic.

## Setup

1. **Create and activate a virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install Python dependencies and Playwright Chromium:**
   ```powershell
   pip install -r requirements.txt
   playwright install chromium
   ```
   *(If `playwright install chromium` cannot download, `crawler.py` automatically falls back to local Chrome or Edge channels.)*
3. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   GROQ_MODEL=openai/gpt-oss-20b
   ```

## Run Command

Run with the default domains (`postman.com`, `supabase.com`, `vapi.ai`):
```powershell
python main.py
```

Or pass custom domains and a custom output path:
```powershell
python main.py --domains postman.com supabase.com vapi.ai --output output.json
```

## Architecture

```
domains ─► crawler.py (Playwright) ─► HTML contact extraction ─► HTML-to-Markdown cleaner
                                                                        │
output.json ◄─ main.py ◄─ extractor.py (Groq + Instructor + Pydantic) ◄─┘
```

- **`crawler.py`**: Launches headless Chromium, fetches the homepage, discovers up to 5 internal links matching `about`, `team`, `company`, `contact`, `pricing`, or `careers` (max 6 pages/domain), extracts emails (`mailto:` and text) and LinkedIn URLs from the full HTML before stripping boilerplate (`<script>`, `<style>`, `<svg>`, `<nav>`, `<header>`, `<footer>`), and converts the remaining content to capped Markdown (`3,000` chars/page).
- **`schemas.py`**: Defines Pydantic models (`Leader`, `ExtractedLeadData`, `TokenUsage`, `LeadEnrichmentResult`).
- **`extractor.py`**: Sends cleaned Markdown (capped at `16,000` chars total to fit Groq's free-tier 8,000 TPM limit) to Groq via Instructor, enforces prompt-injection boundaries, filters extracted emails/LinkedIn URLs against fetched content, computes `confidence_score` deterministically in code, and logs input/output tokens and estimated USD cost.
- **`main.py`**: Orchestrates the domain loop with per-domain error isolation so one failed domain records its error and never stops the run.

## Design Choices

- **Pre-strip contact extraction**: Emails and LinkedIn links often live in `<footer>` or `<nav>` tags. Extracting them from raw HTML *before* stripping boilerplate preserves high-signal contacts while keeping the LLM prompt clean and cheap.
- **Deterministic grounding & confidence**: Post-extraction filtering ensures no hallucinated emails or LinkedIn URLs survive, and `confidence_score` is computed in Python (`0.30` for pages fetched + `0.70` for field completeness) rather than letting the LLM self-report confidence.
- **Groq + Instructor over heavy frameworks**: Direct `instructor.from_groq` with Pydantic gives strict schema validation, low latency, and transparent token/cost accounting without framework overhead.

## Honest Limitations

- **Public website coverage only**: If a company does not list leadership or contact emails on its public site (e.g., `supabase.com` uses web forms and lists no emails/team bios on the crawled pages), those fields remain empty.
- **Anti-bot walls**: Sites behind strict Cloudflare Turnstile or CAPTCHA challenges will fail gracefully and record an error rather than bypassing protections.
- **Free-tier TPM budget**: Truncating combined page Markdown to `16,000` chars keeps requests under Groq's 8,000 TPM limit, which means very long pages may have tail content omitted.
- **No external search**: Leadership LinkedIn URLs are only captured if linked directly on the company's own website.
