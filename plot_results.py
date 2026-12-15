"""Draw SVG charts from the saved experiment summaries. No experiments are run."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "assets"
RUNS = [
    ("1000 / 42", RESULTS),
    ("5000 / 101", RESULTS / "run_5000_seed101"),
    ("5000 / 202", RESULTS / "run_5000_seed202"),
    ("5000 / 303", RESULTS / "run_5000_seed303"),
]
COLORS = {"pearson_with_fallback": "#6c9bd2", "raw_cosine": "#ef741d", "msd": "#8c929a"}
NAMES = {"pearson_with_fallback": "Pearson + RMSE", "raw_cosine": "Raw cosine", "msd": "MSD"}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def begin(title, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}" role="img">',
        f"<title>{escape(title)}</title>",
        f'<rect width="760" height="{height}" rx="12" fill="#151719"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#f2f2f2">',
        f'<text x="24" y="32" font-size="20" font-weight="bold">{escape(title)}</text>',
    ]


def mean_chart(field, title, filename):
    rows = [(label, read_rows(folder / "similarity_experiment_summary.csv")) for label, folder in RUNS]
    maximum = max(float(row[field]) for _, group in rows for row in group) * 1.18
    svg = begin(title, 380)
    for index, (method, name) in enumerate(NAMES.items()):
        x = 24 + index * 230
        svg.extend([
            f'<rect x="{x}" y="49" width="12" height="12" rx="2" fill="{COLORS[method]}"/>',
            f'<text x="{x + 19}" y="60" font-size="13">{name}</text>',
        ])
    for index, (label, group) in enumerate(rows):
        y = 82 + index * 73
        svg.append(f'<text x="24" y="{y + 20}" font-size="14">{label}</text>')
        values = {row["method"]: float(row[field]) for row in group}
        for j, method in enumerate(NAMES):
            value = values[method]
            width = value / maximum * 510
            yy = y + j * 17
            svg.extend([
                f'<rect x="145" y="{yy}" width="{width:.2f}" height="13" rx="3" fill="{COLORS[method]}"/>',
                f'<text x="{152 + width:.2f}" y="{yy + 11}" font-size="12">{value:.4f}</text>',
            ])
    svg.extend(["</g>", "</svg>"])
    (FIGURES / filename).write_text("\n".join(svg), encoding="utf-8")


def difference_chart():
    svg = begin("NDCG@3 difference from Pearson + RMSE", 375)
    svg.append('<text x="24" y="55" font-size="13" fill="#c1c4c7">Points show paired means. Lines show 95% confidence intervals.</text>')
    low, high, left, right = -0.06, 0.025, 150, 690

    def x(value):
        return left + (value - low) / (high - low) * (right - left)

    for tick in (-0.06, -0.04, -0.02, 0, 0.02):
        xx = x(tick)
        svg.extend([
            f'<line x1="{xx}" y1="77" x2="{xx}" y2="325" stroke="{"#eeeeee" if tick == 0 else "#414448"}" stroke-width="{2 if tick == 0 else 1}"/>',
            f'<text x="{xx}" y="345" text-anchor="middle" font-size="12">{tick:.2f}</text>',
        ])
    for index, (label, folder) in enumerate(RUNS):
        y = 100 + index * 59
        svg.append(f'<text x="24" y="{y + 5}" font-size="14">{label}</text>')
        for j, row in enumerate(read_rows(folder / "similarity_experiment_paired_differences.csv")):
            method = row["comparison"].split(" minus ")[0]
            color = COLORS[method]
            yy = y + j * 18
            mean = float(row["mean_ndcg_difference"])
            lo = float(row["difference_95pct_ci_low"])
            hi = float(row["difference_95pct_ci_high"])
            svg.extend([
                f'<line x1="{x(lo)}" x2="{x(hi)}" y1="{yy}" y2="{yy}" stroke="{color}" stroke-width="3"/>',
                f'<circle cx="{x(mean)}" cy="{yy}" r="5" fill="{color}"/>',
            ])
    svg.extend([
        '<circle cx="180" cy="362" r="5" fill="#ef741d"/><text x="190" y="367" font-size="12">Raw cosine</text>',
        '<circle cx="315" cy="362" r="5" fill="#8c929a"/><text x="325" y="367" font-size="12">MSD</text>',
        "</g>", "</svg>",
    ])
    (FIGURES / "ndcg-differences.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    mean_chart("mean_ndcg_at_3", "Mean NDCG@3", "ndcg-means.svg")
    mean_chart("mean_precision_at_3", "Mean Precision@3", "precision-means.svg")
    difference_chart()
    print("Saved three SVG charts in assets/.")
