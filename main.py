"""
CLI Entry Point — Run the Autonomous Due Diligence Agent from the command line.

Usage:
    python main.py
    python main.py --company "Stripe" --url "stripe.com" --context "Series E investment"
"""

import argparse
import sys
from agent.graph import run_due_diligence


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Due Diligence Agent — AI-powered investment research",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --company "Stripe" --url "stripe.com" --context "Series E investment"
  python main.py --company "Databricks" --url "databricks.com" --context "Pre-IPO analysis"
        """,
    )
    parser.add_argument("--company", type=str, help="Company name to analyze")
    parser.add_argument("--url", type=str, default="", help="Company website URL")
    parser.add_argument("--context", type=str, default="", help="Investment context")

    args = parser.parse_args()

    # Interactive mode if no arguments provided
    if not args.company:
        print("\n" + "=" * 60)
        print("  AUTONOMOUS DUE DILIGENCE AGENT")
        print("  AI-Powered Investment Research")
        print("=" * 60)

        company = input("\n  Enter company name (e.g. Stripe): ").strip()
        if not company:
            print("  [ERROR] Company name is required.")
            sys.exit(1)

        url = input("  Enter company website (e.g. stripe.com): ").strip()
        context = input("  Enter investment context (e.g. Series E investment): ").strip()

        if not context:
            context = f"General due diligence analysis of {company}"
    else:
        company = args.company
        url = args.url
        context = args.context or f"General due diligence analysis of {company}"

    print(f"\n  Starting analysis of {company}...")
    print(f"  This will take 2-5 minutes depending on your hardware.\n")

    try:
        final_state = run_due_diligence(
            company=company,
            company_url=url,
            investment_context=context,
        )

        # Print the report
        report = final_state.get("report", "")
        if report:
            print("\n" + "=" * 60)
            print("  INVESTMENT MEMO")
            print("=" * 60)
            print(report)
        else:
            print("\n  [ERROR] Failed to generate report. Check the logs above for errors.")

    except KeyboardInterrupt:
        print("\n\n  Analysis cancelled by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n  [ERROR] {e}")
        print("  Make sure Ollama is running (ollama serve) and Tavily API key is set.")
        sys.exit(1)


if __name__ == "__main__":
    main()
