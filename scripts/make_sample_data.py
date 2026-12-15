"""
Rebuild Section 10's sample data. You don't need to run this: the files are in the repo.
It is here so you can see exactly what is in them, and change them.

    # the CSVs only (no extra packages)
    uv run python scripts/make_sample_data.py --csv
    # the PDF too: it needs two packages DocuMind itself doesn't use
    uv run --with reportlab --with matplotlib python scripts/make_sample_data.py

It writes:
    data/sample/northwind_annual_report_2026.pdf   text, 2 tables and 2 charts (images).
        The charts' numbers are ONLY in the images: no text layer has them. So a question
        about them is answerable only if ingestion describes the images (Section 10).
    data/database/expense_claims.csv   ~300 expense claims: loaded as a database table
    data/database/budgets.csv          each department's 2026 budget per category
"""

import argparse
import csv
import io
import random
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "sample" / "northwind_annual_report_2026.pdf"
DATABASE = ROOT / "data" / "database"

# (employee id, department id) as in data/database/northwind.sql
EMPLOYEES = {1: 3, 2: 3, 3: 3, 4: 3, 5: 3, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 2, 12: 2, 13: 2,
             14: 2, 15: 2, 16: 3, 17: 3, 18: 3, 19: 3, 20: 4, 21: 4, 22: 4, 23: 4, 24: 5, 25: 5,
             26: 5, 27: 5, 28: 6, 29: 6, 30: 6, 31: 6}
CATEGORIES = {  # category: (lowest, highest amount in USD, how often)
    "travel": (180, 1900, 5), "lodging": (120, 1400, 4), "meals": (15, 160, 6),
    "training": (90, 1200, 2), "equipment": (40, 900, 2), "client entertainment": (60, 450, 2),
}
TRAVELLERS = {11, 12, 13, 14, 15, 28, 31}  # Sales, Marketing events: claim more travel


def write_csvs() -> None:
    rng = random.Random(2026)  # fixed seed: the same file every time
    claims, start = [], date(2026, 1, 5)
    names, weights = zip(*[(n, w) for n, (_, _, w) in CATEGORIES.items()], strict=True)
    for claim_id in range(1, 301):
        employee = rng.choice([e for e in EMPLOYEES for _ in range(3 if e in TRAVELLERS else 1)])
        category = rng.choices(names, weights)[0]
        low, high, _ = CATEGORIES[category]
        day = start + timedelta(days=rng.randrange(0, 340))
        status = rng.choices(["approved", "pending", "rejected"], [85, 9, 6])[0]
        if day > date(2026, 11, 20):
            status = "pending"  # recent claims are still waiting
        claims.append([claim_id, employee, day.isoformat(), category,
                       round(rng.uniform(low, high), 2), status])
    claims.sort(key=lambda c: (c[2], c[0]))
    for number, claim in enumerate(claims, start=1):
        claim[0] = number  # ids in date order
    with (DATABASE / "expense_claims.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["id", "employee_id", "claim_date", "category", "amount_usd", "status"])
        out.writerows(claims)

    budgets = []
    for department in range(1, 7):
        for category, (low, high, weight) in CATEGORIES.items():
            budget = (low + high) / 2 * weight * (6 if department in (2, 6) else 3)
            budgets.append([department, 2026, category, int(round(budget, -2))])
    with (DATABASE / "budgets.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["department_id", "year", "category", "budget_usd"])
        out.writerows(budgets)
    print(f"wrote {len(claims)} claims and {len(budgets)} budget lines to {DATABASE}")


# ---------------------------------------------------------------
# The PDF
# ---------------------------------------------------------------
def chart_png(draw) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    draw(ax)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def customer_mix(ax) -> None:
    shares = {"Enterprise": 52, "Mid-market": 31, "Small business": 17}
    ax.pie(shares.values(), labels=[f"{k}\n{v}%" for k, v in shares.items()], startangle=90,
           colors=["#1f5f8b", "#4f9bd1", "#b9d7ef"], wedgeprops={"edgecolor": "white"})
    ax.set_title("Revenue by customer segment, 2026")


def engagement(ax) -> None:
    offices = ["Seattle", "London", "Berlin", "Bengaluru", "Singapore"]
    y2025, y2026 = [74, 71, 76, 79, 70], [78, 75, 73, 83, 77]
    xs = range(len(offices))
    bars1 = ax.bar([x - 0.2 for x in xs], y2025, 0.4, label="2025", color="#b9d7ef")
    bars2 = ax.bar([x + 0.2 for x in xs], y2026, 0.4, label="2026", color="#1f5f8b")
    for bars in (bars1, bars2):
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(list(xs), offices)
    ax.set_ylim(60, 90)
    ax.set_ylabel("Engagement score (0-100)")
    ax.set_title("Employee engagement survey by office")
    ax.legend(loc="upper left", fontsize=8)


def write_pdf() -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    body, h1, h2 = styles["BodyText"], styles["Title"], styles["Heading2"]
    caption = styles["Italic"]

    def table(rows):
        t = Table(rows, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),  # ruled lines: easy to detect
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce9f5")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ]))
        return t

    def image(png):
        return Image(io.BytesIO(png), width=15 * cm, height=8 * cm)

    story = [
        Paragraph("Northwind Annual Report 2026", h1),
        Paragraph("1. The year in brief", h2),
        Paragraph("Northwind grew revenue to 16.1 million US dollars in 2026, up 14% on 2025. "
                  "Every region grew, and Asia-Pacific grew fastest. We opened no new offices "
                  "this year and focused on our five existing ones: Seattle, London, Berlin, "
                  "Bengaluru and Singapore.", body),
        Paragraph("2. Revenue by region", h2),
        Paragraph("Table 1: Revenue by region and quarter, in thousands of US dollars", caption),
        Spacer(1, 4),
        table([["Region", "Q1", "Q2", "Q3", "Q4", "Total"],
               ["Americas", "1,820", "1,905", "2,010", "2,240", "7,975"],
               ["Europe", "1,140", "1,180", "1,260", "1,410", "4,990"],
               ["Asia-Pacific", "640", "720", "810", "930", "3,100"],
               ["Total", "3,600", "3,805", "4,080", "4,580", "16,065"]]),
        Spacer(1, 10),
        Paragraph("The fourth quarter was the strongest in every region, driven by renewals of "
                  "multi-year enterprise contracts.", body),
        PageBreak(),
        Paragraph("3. Who our customers are", h2),
        Paragraph("Figure 1 shows how 2026 revenue splits across our three customer "
                  "segments.", body),
        image(chart_png(customer_mix)),
        Paragraph("Figure 1: Revenue by customer segment", caption),
        Paragraph("4. Operating costs", h2),
        Paragraph("Table 2: Operating costs by category, in thousands of US dollars", caption),
        Spacer(1, 4),
        table([["Category", "2025", "2026", "Change"],
               ["Salaries", "8,900", "9,650", "+8%"],
               ["Office rent", "1,450", "1,520", "+5%"],
               ["Travel", "610", "540", "-11%"],
               ["Software", "720", "860", "+19%"],
               ["Training", "180", "240", "+33%"]]),
        Spacer(1, 6),
        Paragraph("Travel costs fell after the new travel and expense policy took effect.", body),
        PageBreak(),
        Paragraph("5. Our people", h2),
        Paragraph("Each autumn every employee is invited to the engagement survey. Figure 2 "
                  "compares the scores of each office in 2025 and 2026.", body),
        image(chart_png(engagement)),
        Paragraph("Figure 2: Employee engagement survey by office", caption),
        Paragraph("The People team will share each office's detailed results with its office "
                  "manager in January.", body),
    ]
    doc = SimpleDocTemplate(str(PDF), pagesize=A4, title="Northwind Annual Report 2026",
                            author="Northwind", invariant=1)  # invariant: same bytes each run
    doc.build(story)
    print(f"wrote {PDF}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--csv", action="store_true", help="only the CSVs (no extra packages)")
    args = parser.parse_args()
    write_csvs()
    if not args.csv:
        try:
            write_pdf()
        except ImportError:
            sys.exit("The PDF needs reportlab and matplotlib: "
                     "uv run --with reportlab --with matplotlib python scripts/make_sample_data.py")
