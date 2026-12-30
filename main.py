"""CLI entrypoint for the Autonomous Lead Enrichment Agent."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from crawler import crawl_domain
from extractor import extract_lead
from schemas import LeadEnrichmentResult

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]
DEFAULT_OUTPUT = Path(__file__).parent / "output.json"

logger = logging.getLogger(__name__)


def run_pipeline(domains: list[str], output_path: Path) -> list[LeadEnrichmentResult]:
    """Crawl and enrich each domain independently, saving results to JSON."""
    results: list[LeadEnrichmentResult] = []
    total_cost = 0.0

    for domain in domains:
        logger.info("=== Processing domain: %s ===", domain)
        try:
            crawl_result = crawl_domain(domain)
            lead_result = extract_lead(crawl_result)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled error for domain %s", domain)
            lead_result = LeadEnrichmentResult(domain=domain, error=str(exc))

        results.append(lead_result)
        total_cost += lead_result.token_usage.estimated_cost_usd

    payload = {
        "total_domains": len(results),
        "total_estimated_cost_usd": round(total_cost, 6),
        "results": [r.model_dump() for r in results],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved %d domain results to %s (total cost: $%.6f)", len(results), output_path, total_cost)
    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for domains and output file path."""
    parser = argparse.ArgumentParser(description="Autonomous Lead Enrichment Agent")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
        help="List of company domains to enrich (default: postman.com supabase.com vapi.ai)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to output JSON file (default: output.json)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    run_pipeline(args.domains, args.output)
