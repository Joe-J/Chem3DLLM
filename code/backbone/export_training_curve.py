"""Export logged training diagnostics without importing the GPU stack."""
import argparse
import ast
import csv
from datetime import datetime, timezone
from html import escape
from pathlib import Path
import re


def parse_log(text):
    step = None
    records = {}
    for match in re.finditer(r"(?P<step>\d+)/\d+\s+\[|(?P<metrics>\{[^\r\n]*\})", text):
        if match.group("step") is not None:
            step = int(match.group("step"))
            continue
        try:
            data = ast.literal_eval(match.group("metrics"))
            if step is not None and "loss" in data:
                records[step] = {"step": step, **{
                    key: float(data[key]) for key in ("loss", "grad_norm", "learning_rate", "epoch")
                    if key in data}}
        except (ValueError, SyntaxError, TypeError):
            continue
    return [records[s] for s in sorted(records)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--output", required=True, help="Output filename stem")
    parser.add_argument("--representation", choices=["sdf", "rcmt"], default="sdf")
    args = parser.parse_args()
    rows = parse_log(Path(args.log).read_text(errors="replace"))
    if not rows:
        raise ValueError("No training metrics found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "loss", "grad_norm", "learning_rate", "epoch"])
        writer.writeheader()
        writer.writerows(rows)
    max_step = max(r["step"] for r in rows)
    max_loss = max(r["loss"] for r in rows) * 1.1
    max_loss = max(max_loss, 0.11)
    points = " ".join(f"{65 + 620*r['step']/max_step:.2f},{290-220*r['loss']/max_loss:.2f}" for r in rows)
    threshold_y = 290 - 220 * 0.1 / max_loss
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="740" height="390" viewBox="0 0 740 390">',
        '<rect width="740" height="390" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#222">',
        f'<text x="65" y="28">{args.representation.upper()} training loss — logged 10-step averages (snapshot)</text>',
        '<path d="M65 65V290H685" fill="none" stroke="#333"/>',
        f'<path d="M65 {threshold_y:.2f}H685" stroke="#888" stroke-dasharray="5 4"/>',
        f'<text x="575" y="{threshold_y-6:.2f}">reference 0.1</text>',
        f'<polyline points="{points}" fill="none" stroke="#1766ad" stroke-width="2"/>',
    ]
    for i in range(6):
        x = 65 + 620*i/5
        svg.append(f'<text x="{x:.1f}" y="312" text-anchor="middle">{max_step*i/5:.0f}</text>')
        y = 290 - 220*i/5
        svg.append(f'<text x="58" y="{y+4:.1f}" text-anchor="end">{max_loss*i/5:.2f}</text>')
    svg.extend([
        '<text x="335" y="333">Optimizer step</text>',
        '<text x="65" y="354">Training diagnostics only; not validation or molecule-quality metrics.</text>',
        f'<text x="65" y="377">Snapshot: {escape(datetime.now(timezone.utc).isoformat(timespec="seconds"))}</text>',
        '</g></svg>',
    ])
    output.with_suffix(".svg").write_text("\n".join(svg))
    print(f"Exported {len(rows)} logged points through step {max_step}; latest loss={rows[-1]['loss']}")


if __name__ == "__main__":
    main()
