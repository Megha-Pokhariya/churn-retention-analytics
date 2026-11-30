"""
GenAI retention outreach: drafts a short, personalised retention message for each
high-risk customer using an LLM (Google Gemini), grounded in that customer's
model output (risk score, segment, key risk driver, recommended action).

Run the churn pipeline first, then:
    python src/genai_retention_messages.py --top 20 --dry-run   # preview prompts, no API call
    python src/genai_retention_messages.py --top 20             # needs GEMINI_API_KEY

Privacy: only non-identifying attributes are sent to the LLM (no names, no IDs).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")

SYSTEM_GUIDE = """You are a relationship manager at a retail financial-services firm.
Write a short retention message (max 90 words) to an existing customer.
Rules:
- Warm, professional and specific to the customer's situation; no pressure tactics.
- Address the key risk driver with the recommended action as a concrete, helpful offer.
- Never mention churn, risk scores, models or that the customer was flagged.
- Do not invent rates, fees or guarantees; use placeholders like [offer details] instead.
- End with one clear next step (call back, short meeting or app link).
Return only the message text."""


def build_prompt(row: pd.Series) -> str:
    profile = (f"Customer profile: age {row.Age}, based in {row.Geography}, holds {row.NumOfProducts} product(s), "
               f"{'active' if row.IsActiveMember == 1 else 'not active recently'}, "
               f"{'has a funded account' if row.Balance > 0 else 'account currently has zero balance'}.\n"
               f"Customer segment: {row.Segment}.\n"
               f"Main concern to address: {row.KeyRiskDriver}.\n"
               f"Recommended action: {row.RecommendedAction}.")
    return f"{SYSTEM_GUIDE}\n\n{profile}"


def generate(prompts: list[str], model: str) -> list[str]:
    from google import genai  # pip install google-genai

    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    out = []
    for i, p in enumerate(prompts, 1):
        try:
            resp = client.models.generate_content(model=model, contents=p)
            out.append((resp.text or "").strip())
        except Exception as e:  # keep going if one call fails
            out.append(f"[generation failed: {e}]")
        print(f"  generated {i}/{len(prompts)}")
        time.sleep(0.5)  # be gentle with free-tier rate limits
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Draft personalised retention messages with Gemini")
    ap.add_argument("--targets", default="reports/retention_target_list.xlsx")
    ap.add_argument("--top", type=int, default=20, help="number of highest-risk customers")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true", help="build prompts only, no API call")
    ap.add_argument("--out", default="reports/retention_messages.csv")
    args = ap.parse_args()

    tl = pd.read_excel(args.targets, sheet_name="Target List")
    top = tl[tl["RiskTier"] == "High"].sort_values("ChurnProbability", ascending=False).head(args.top).copy()
    top["Prompt"] = top.apply(build_prompt, axis=1)

    if args.dry_run or not os.getenv("GEMINI_API_KEY"):
        if not args.dry_run:
            print("GEMINI_API_KEY not set - running in dry-run mode (prompts only).")
        top["Message"] = "[dry run - no message generated]"
        print("\nExample prompt:\n" + "-" * 60 + f"\n{top['Prompt'].iloc[0]}\n" + "-" * 60)
    else:
        print(f"Generating {len(top)} messages with {args.model} ...")
        top["Message"] = generate(top["Prompt"].tolist(), args.model)

    cols = ["CustomerId", "ChurnProbability", "Segment", "KeyRiskDriver", "RecommendedAction", "Message"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    top[cols].to_csv(args.out, index=False)
    print(f"Saved {len(top)} rows -> {args.out}")


if __name__ == "__main__":
    main()
