"""Tabulate the paired, within-region evaluations without downloading CT or models."""

import argparse
import csv
import json
from html import escape
from itertools import groupby
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
NAMES = {
    "primary": "M7",
    "secondary": "ATLAS",
    "simple": "Simple mean",
    "fused": "Fusion",
}
METRICS = ("roc_auc", "ap", "radius2_auc", "support", "broad")
DEPTH = ("matched_broad", "matched_offset", "matched_central")
FILTERS = {"0841": "outside_surface_boxes", "1447": "outside_both"}


def fraction(x, key):
    if not isinstance(x, (int, float)) or not 0 <= x <= 1:
        raise ValueError(f"Invalid {key} value")
    return float(x)


def extract(code, region, subset, values, radius):
    if "reason" in values:
        raise ValueError(f"Cannot score {code}/{region}/{subset}: {values['reason']}")
    n, p = values["fused"]["points"], values["fused"]["positives"]
    if not 0 < p < n:
        raise ValueError("Both classes are required")
    for method in NAMES:
        d = values[method]
        if (d["points"], d["positives"]) != (n, p):
            raise ValueError("Methods must use the same samples")
        vals = (
            d["max_score"]["roc_auc"],
            d["max_score"]["average_precision"],
            d["radius2_max"]["roc_auc"],
            d["supported"],
            d["top_decile"]["fraction_broad"],
        )
        shared = d["matched_ink"]
        offset = shared["mean_abs_peak_offset"]
        if (
            shared["n"] != values["fused"]["matched_ink"]["n"]
            or not 0 < shared["n"] <= p
            or not 0 <= offset <= radius
        ):
            raise ValueError("Invalid common depth subset")
        yield dict(
            scroll=code,
            region=region,
            subset=subset,
            radius=radius,
            method=method,
            points=n,
            positives=p,
            matched_points=shared["n"],
            matched_broad=fraction(shared["fraction_broad"], "matched_broad"),
            matched_offset=offset,
            matched_central=fraction(shared["central_mass"], "matched_central"),
            **{k: fraction(v, k) for k, v in zip(METRICS, vals, strict=True)},
        )


def read(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    code = raw["scroll"]
    if code not in FILTERS or raw["score_radius"] != {"0841": 4, "1447": 5}[code]:
        raise ValueError("Unknown study or radius")
    if len(raw["regions"]) != {"0841": 3, "1447": 2}[code]:
        raise ValueError("Incomplete region list")
    for name, entries in raw["regions"].items():
        if not {"all", FILTERS[code]}.issubset(entries):
            raise ValueError("Required subset missing")
        for label, item in entries.items():
            yield from extract(code, name, label, item, raw["score_radius"])


def summarize(rows):
    """Give every region within a scroll the same weight. Sum only counts."""

    def key(r):
        return r["scroll"], r["subset"], tuple(NAMES).index(r["method"])

    if not rows:
        raise ValueError("Empty report")
    for _, group in groupby(sorted(rows, key=key), key=key):
        items = list(group)
        if len({r["region"] for r in items}) != len(items):
            raise ValueError("Repeated comparison")
        avg = items[0].copy()
        avg["region"] = "mean"
        for k in ("points", "positives", "matched_points"):
            avg[k] = sum(r[k] for r in items)
        for k in METRICS + DEPTH:
            avg[k] = fmean(r[k] for r in items)
        yield avg


def csv_table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow(
                {k: f"{v:.8f}" if k in METRICS + DEPTH else v for k, v in r.items()}
            )


def chart(rows):
    """Faceted dot plots. All metric scales run from 0 to 1."""
    selected = [r for r in rows if r["subset"] == "all"]
    codes = sorted({r["scroll"] for r in selected})
    height = 154 + 239 * len(codes) + 80
    width = 1080
    ink = "#16323b"
    muted = "#46636b"
    light = "#c6d9d7"
    accent = "#006653"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Performance on published annotations</title>',
        '<desc id="desc">Equal weight per segment or winding. The four numbers in each row are ROC AUC, average precision, support and fraction with a broad peak. Lower is preferable in the last column only.</desc>',
        '<rect width="100%" height="100%" fill="#f8faf7"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def label(x, y, s, size=18, color=ink, bold=False, anchor="start"):
        style = ' font-weight="700"' if bold else ""
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}"{style}>{escape(s)}</text>'
        )

    def rule(x1, y, x2, color=light, weight=1):
        out.append(
            f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{color}" stroke-width="{weight}"/>'
        )

    label(33, 47, "Raw CT predictions against published masks", 30, bold=True)
    label(
        34,
        79,
        "Development samples   /   Equal weight per region   /   All measures run from 0 to 1",
        18,
        muted,
    )
    axes = [
        (207, "roc_auc", "ROC AUC"),
        (425, "ap", "Avg. precision"),
        (643, "support", "Support"),
        (861, "broad", "Broad peaks ↓"),
    ]
    label(34, 127, "Pathway", 17, muted, True)
    for x, _, title in axes:
        label(x, 127, title, 17, muted, True)
    for j, code in enumerate(codes):
        top = 146 + 239 * j
        studies = [r for r in selected if r["scroll"] == code]
        if [r["method"] for r in studies] != list(NAMES):
            raise ValueError("Incomplete or unsorted aggregate")
        item = studies[0]
        rule(33, top, 1043)
        label(34, top + 32, "PHerc. " + code, 20, ink, True)
        label(
            207,
            top + 32,
            f"{item['points']:,} points   ·   {item['positives']:,} marked   ·   ±{item['radius']} voxels",
            17,
            muted,
        )
        for k, row in enumerate(studies):
            y = top + 69 + k * 43
            emph = row["method"] == "fused"
            color = accent if emph else ink
            if emph:
                out.append(
                    f'<rect x="24" y="{y - 18}" width="1028" height="38" fill="#dceee3" rx="6"/>'
                )
            label(34, y + 6, NAMES[row["method"]], 18, color, emph)
            for x, key, _ in axes:
                value = row[key]
                px = round(x + 120 * value, 2)
                rule(x, y, x + 120, light, 3)
                rule(x, y, px, accent if emph else "#617f87", 3)
                out.append(f'<circle cx="{px}" cy="{y}" r="5.5" fill="{color}"/>')
                label(x + 188, y + 6, f"{value:.3f}", 18, color, emph, "end")
    rule(33, height - 83, 1043)
    label(
        34,
        height - 51,
        "Broad peaks measure depth spread in the highest scoring tenth of locations.",
        17,
        muted,
    )
    label(
        34,
        height - 24,
        "They do not measure wrong-sheet assignments or character legibility.",
        17,
        muted,
    )
    return "\n".join(out + ["</g>", "</svg>", ""])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "files",
        type=Path,
        nargs="*",
        help="One comparison.json per scroll. Defaults to the checked-in results.",
    )
    cli.add_argument(
        "--out", type=Path, help="Write results.csv and comparison.svg here"
    )
    args = cli.parse_args()
    files = args.files or [HERE / "docs" / f"comparison-{s}.json" for s in FILTERS]
    rows = [r for f in files for r in read(f)]
    means = list(summarize(rows))
    print(
        "Scroll Subset                 Pathway          Points  AUC      AP     AUC@2  Support  Broad"
    )
    for r in means:
        print(
            f"{r['scroll']:6} {r['subset']:22} {r['method']:11} {r['points']:10,}",
            " ".join(f"{r[k]:.5f}" for k in METRICS),
        )
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        csv_table(args.out / "results.csv", rows + means)
        (args.out / "comparison.svg").write_text(
            chart(means), encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    main()
