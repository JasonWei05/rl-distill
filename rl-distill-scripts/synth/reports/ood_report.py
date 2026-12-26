"""The out-of-distribution page of the 500-token RL-vs-distillation studies: every frontier checkpoint
(reports/ood_points.py) evaluated on all three bands' validation puzzles (ood_eval.py: 32 samples a puzzle, pass@k).
Per study (a training band) and model size: pass@k on each band against training TFLOPs, the size's own RL frontier
(solid) and its distilled frontier (dashed: the best-so-far distilled student over every teacher, at teacher RL plus
distillation TFLOPs); and in-distribution against out-of-distribution pass@k of the same checkpoints. A toggle
switches pass@1 / pass@32.

    python reports/ood_report.py --points points.json --results DIR --html out.html

DIR: a local mirror of S3 runs/ood/<name> (the result files anywhere under it). Checkpoints without a result yet are
left out; the page says how many are in.
"""
import argparse
import glob
import html
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # synth/: its modules, from any directory
from ood_eval import out_name  # noqa: E402
from reports.ood_points import records  # noqa: E402

STUDIES = {"main-b1": ("Not start-matched", "B1"), "main-b2": ("Not start-matched", "B2"), "main-b3": ("Not start-matched", "B3"),
           "matched-b2": ("Start-matched, weight decay 0.1", "B2"), "matched-b3": ("Start-matched, weight decay 0.1", "B3")}
SIZES = ("10m", "20m", "50m", "100m")
BANDS = ("B1", "B2", "B3")
COLOR = {"B1": "#2F5DA8", "B2": "#D9622B", "B3": "#0E9F7E"}
KS = (1, 32)
INK = "#14213D"
W, H, L, R, T, B = 860, 456, 64, 772, 14, 390


def load(points, results):
    """The points with a result: each with "eval" = {band: {k: pass@k %}}; and (points with a result, all points)."""
    files = {os.path.basename(f): f for f in glob.glob(os.path.join(results, "**", "runs__*.json"), recursive=True)}
    cache, out = {}, []
    for p in points:
        f = files.get(out_name(p["ckpt"]))
        if f is None:
            continue
        if f not in cache:
            bands = json.load(open(f))["bands"]
            cache[f] = {b: {k: 100 * bands[b]["pass@k"][k - 1] for k in KS} for b in BANDS}
        out.append({**p, "eval": cache[f]})
    return out


def lines(pts, study, size):
    """(the size's RL frontier points, its distilled frontier points, all its distilled points) of a study, each in
    TFLOPs order."""
    mine = [p for p in pts if p["study"] == study and p["size"] == size]
    rl = sorted((p for p in mine if p["kind"] == "rl"), key=lambda p: p["tflops"])
    opd = [p for p in mine if p["kind"] == "opd"]
    front = [opd[i] for _, _, i in records([(p["tflops"], p["score"], i) for i, p in enumerate(opd)])]
    return rl, front, sorted(opd, key=lambda p: p["tflops"])


def axis(lo, hi):
    step = 10 if hi - lo > 40 else 5
    return step * math.floor((lo - 1) / step), step * math.ceil((hi + 1) / step), step


def curve_chart(rl, opd, k, home, label):
    """pass@k on each band against TFLOPs: RL solid, distilled dashed; the training band's lines heavier."""
    pts = rl + opd
    xs = [p["tflops"] for p in pts]
    lo, hi = min(xs) / 1.2, max(xs) * 1.2
    ylo, yhi, step = axis(min(p["eval"][b][k] for p in pts for b in BANDS), max(p["eval"][b][k] for p in pts for b in BANDS))
    x = lambda t: L + (math.log(t) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (R - L)
    y = lambda v: B - (v - ylo) / (yhi - ylo) * (B - T)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)}">']
    for v in range(ylo, yhi + 1, step):
        s.append(f'<line x1="{L}" x2="{R}" y1="{y(v):.0f}" y2="{y(v):.0f}" stroke="#E3E6EA"/>'
                 f'<text x="{L - 10}" y="{y(v) + 8:.0f}" font-size="22" fill="#6B7280" text-anchor="end">{v}</text>')
    for e in range(2, 8):
        for m in (1, 3):
            t = m * 10 ** e
            if lo <= t <= hi:
                s.append(f'<line x1="{x(t):.0f}" x2="{x(t):.0f}" y1="{T}" y2="{B}" stroke="#F0F1F3"/>'
                         f'<text x="{x(t):.0f}" y="{B + 30}" font-size="22" fill="#6B7280" text-anchor="middle">{m}e{e}</text>')
    ends = []
    for b in BANDS:
        for line, dash in ((opd, True), (rl, False)):
            if not line:
                continue
            d = "M" + "L".join(f"{x(p['tflops']):.1f},{y(p['eval'][b][k]):.1f}" for p in line)
            s.append(f'<path d="{d}" fill="none" stroke="{COLOR[b]}" stroke-width="{3.5 if b == home else 2}" stroke-linejoin="round"'
                     + (' stroke-dasharray="7 6"' if dash else "") + "/>")
            for p in line:
                who = "distilled from the " + p["teacher"].upper() if dash else "RL"
                s.append(f'<circle cx="{x(p["tflops"]):.1f}" cy="{y(p["eval"][b][k]):.1f}" r="7" fill="transparent">'
                         f'<title>{b} pass@{k} {p["eval"][b][k]:.1f}: {who}, {p["tflops"]:,.0f} TFLOPs</title></circle>')
        last = rl[-1] if rl else opd[-1]
        ends.append([y(last["eval"][b][k]), b])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 24)
    for ly, b in ends:
        s.append(f'<text x="{R + 10}" y="{ly + 7:.0f}" font-size="22" font-weight="600" fill="{COLOR[b]}">{b}{" ●" if b == home else ""}</text>')
    s.append(f'<text x="{(L + R) / 2:.0f}" y="{H - 2}" font-size="22" fill="#4A5568" text-anchor="middle">Training TFLOPs (log)</text></svg>')
    return "".join(s)


def scatter_chart(rl, opd, k, home, label):
    """Out-of-distribution pass@k (the two other bands) against in-distribution pass@k of the same checkpoint: RL filled,
    distilled rings."""
    pts, other = rl + opd, [b for b in BANDS if b != home]
    xlo, xhi, xstep = axis(min(p["eval"][home][k] for p in pts), max(p["eval"][home][k] for p in pts))
    ylo, yhi, step = axis(min(p["eval"][b][k] for p in pts for b in other), max(p["eval"][b][k] for p in pts for b in other))
    x = lambda v: L + (v - xlo) / (xhi - xlo) * (R - L)
    y = lambda v: B - (v - ylo) / (yhi - ylo) * (B - T)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(label)}">']
    for v in range(ylo, yhi + 1, step):
        s.append(f'<line x1="{L}" x2="{R}" y1="{y(v):.0f}" y2="{y(v):.0f}" stroke="#E3E6EA"/>'
                 f'<text x="{L - 10}" y="{y(v) + 8:.0f}" font-size="22" fill="#6B7280" text-anchor="end">{v}</text>')
    for v in range(xlo, xhi + 1, xstep):
        s.append(f'<line x1="{x(v):.0f}" x2="{x(v):.0f}" y1="{T}" y2="{B}" stroke="#F0F1F3"/>'
                 f'<text x="{x(v):.0f}" y="{B + 30}" font-size="22" fill="#6B7280" text-anchor="middle">{v}</text>')
    for b in other:
        for p in opd:
            s.append(f'<circle cx="{x(p["eval"][home][k]):.1f}" cy="{y(p["eval"][b][k]):.1f}" r="5" fill="#FFFFFF" fill-opacity=".6" stroke="{COLOR[b]}" '
                     f'stroke-width="2"><title>distilled from the {p["teacher"].upper()}: {home} {p["eval"][home][k]:.1f}, {b} {p["eval"][b][k]:.1f}</title></circle>')
        for p in rl:
            s.append(f'<circle cx="{x(p["eval"][home][k]):.1f}" cy="{y(p["eval"][b][k]):.1f}" r="5" fill="{COLOR[b]}" stroke="#FFFFFF" stroke-width="1">'
                     f'<title>RL: {home} {p["eval"][home][k]:.1f}, {b} {p["eval"][b][k]:.1f}</title></circle>')
        last = max(pts, key=lambda p: p["eval"][home][k])
        s.append(f'<text x="{R + 10}" y="{y(last["eval"][b][k]) + 7:.0f}" font-size="22" font-weight="600" fill="{COLOR[b]}">{b}</text>')
    s.append(f'<text x="{(L + R) / 2:.0f}" y="{H - 2}" font-size="22" fill="#4A5568" text-anchor="middle">In-distribution ({home}) pass@{k}, %</text></svg>')
    return "".join(s)


def at_level(line, home, k, level):
    """The first point of a line (TFLOPs order) whose in-distribution pass@k reaches level, or None."""
    return next((p for p in line if p["eval"][home][k] >= level), None)


def table_rows(pts):
    """Per study and size, per k: the RL frontier's end and the distilled frontier's end on every band; and, at the
    highest in-distribution level both reach, each line's first checkpoint there on the other bands."""
    rows = {k: [] for k in KS}
    for study, (name, home) in STUDIES.items():
        first = True
        for size in SIZES:
            rl, opd, _ = lines(pts, study, size)
            if not rl:
                continue
            for k in KS:
                cells = "".join(f'<td class="num{" home" if b == home else ""}">{rl[-1]["eval"][b][k]:.1f}</td>' for b in BANDS)
                cells += "".join(f'<td class="num{" home" if b == home else ""}">{opd[-1]["eval"][b][k]:.1f}</td>' if opd else '<td class="num">–</td>' for b in BANDS)
                gap = '<td class="num">–</td>' * 3
                if opd:
                    level = min(max(p["eval"][home][k] for p in rl), max(p["eval"][home][k] for p in opd))
                    a, d = at_level(rl, home, k, level), at_level(opd, home, k, level)
                    diff = [(b, d["eval"][b][k] - a["eval"][b][k]) for b in BANDS if b != home]
                    gap = f'<td class="num">{level:.1f}</td>' + "".join(f'<td class="num{" win" if v > 0 else ""}">{b} {v:+.1f}</td>' for b, v in diff)
                rows[k].append(f'<tr{" class=sep" if first else ""}><td class="study">{name + " " + home if first else ""}</td>'
                               f'<td>{size.upper()}</td>{cells}{gap}</tr>')
            first = False
    return rows


CSS = """
:root { --ink:#14213D; --body:#4A5568; --paper:#FFFFFF; --accent:#2F5DA8; --rule:#D5D9E0; color-scheme: light; }
body { margin:0; background:var(--paper); color:var(--ink); font-family:'Inter',Arial,sans-serif; font-size:16px; line-height:1.45; }
main { max-width:1500px; margin:0 auto; padding-block:32px 64px; padding-left:max(20px, env(safe-area-inset-left, 0px)); padding-right:max(20px, env(safe-area-inset-right, 0px)); }
h1,h2,h3 { font-family:'Space Grotesk',Arial,sans-serif; margin:0; text-wrap:balance; }
h1 { font-size:34px; line-height:1.1; } h2 { font-size:26px; line-height:1.15; }
h3 { font-size:15px; line-height:1.3; font-weight:600; margin-bottom:6px; }
p { margin:0; color:var(--body); } a { color:var(--accent); text-decoration:none; } a:hover { text-decoration:underline; }
.eyebrow { font-size:13px; letter-spacing:.08em; text-transform:uppercase; color:var(--accent); font-weight:600; margin-bottom:8px; }
.lede { font-size:17px; margin-top:12px; max-width:75ch; } nav { margin-top:16px; font-size:15px; }
section { margin-top:56px; padding-top:28px; border-top:2px solid var(--ink); }
.tablewrap { overflow-x:auto; margin-top:16px; }
table { border-collapse:collapse; width:100%; min-width:900px; }
th { font-family:'Space Grotesk',Arial,sans-serif; font-size:14px; text-align:left; color:var(--body); font-weight:600; padding:8px 10px; border-bottom:2px solid var(--ink); }
th.grp { text-align:center; border-bottom:1px solid var(--rule); }
td { font-size:15px; padding:7px 10px; border-bottom:1px solid var(--rule); font-variant-numeric:tabular-nums; }
td.num, th.num { text-align:right; } td.home { font-weight:600; background:#F3F5F8; } td.win { background:#E4ECF8; font-weight:600; }
td.study { vertical-align:top; color:var(--body); } tr.sep td { border-top:2px solid var(--rule); }
.legend { display:flex; flex-wrap:wrap; align-items:center; gap:8px 28px; margin-top:16px; font-size:15px; }
.legend .key { display:flex; align-items:center; gap:10px; } .legend svg { display:block; }
.panels { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr)); gap:28px; margin-top:20px; }
.panel { min-width:0; } .panel svg { width:100%; height:auto; display:block; }
h3.sub { font-size:19px; margin-top:36px; }
.notes { margin-top:56px; font-size:14px; max-width:95ch; } .notes p + p { margin-top:8px; }
.toggle { position:sticky; top:env(safe-area-inset-top, 0px); z-index:5; background:var(--paper); padding:12px 0; margin-top:20px; border-bottom:1px solid var(--rule); display:flex; flex-wrap:wrap; align-items:center; gap:8px 14px; font-size:15px; }
.toggle .seg { display:inline-flex; border:1.5px solid var(--ink); border-radius:8px; overflow:hidden; }
.toggle button { font:inherit; font-weight:600; padding:8px 14px; border:0; background:var(--paper); color:var(--ink); cursor:pointer; }
.toggle button + button { border-left:1.5px solid var(--ink); }
.toggle button[aria-pressed="true"] { background:var(--ink); color:#FFFFFF; }
.toggle button:focus-visible { outline:3px solid var(--accent); outline-offset:-3px; }
body:not(.k32) .k-32, body.k32 .k-1 { display:none; }
"""


def page(pts, total):
    sections = []
    for study, (name, home) in STUDIES.items():
        curves, scatters = [], []
        for size in SIZES:
            rl, opd, every = lines(pts, study, size)
            if not rl and not opd:
                continue
            who = f"{size.upper()}" + ("" if opd else " (RL only: the largest teacher)")
            curves.append(f'<div class="panel"><h3>{who}</h3>' + "".join(
                f'<div class="k-{k}">{curve_chart(rl, opd, k, home, f"{size.upper()} trained on {home}: pass@{k} on each band against training TFLOPs")}</div>' for k in KS) + "</div>")
            scatters.append(f'<div class="panel"><h3>{who}</h3>' + "".join(
                f'<div class="k-{k}">{scatter_chart(rl, every, k, home, f"{size.upper()} trained on {home}: out-of-distribution against in-distribution pass@{k}")}</div>' for k in KS) + "</div>")
        if curves:
            sections.append(f'<section id="{study}"><p class="eyebrow">{name}</p><h2>Trained on {home}</h2>'
                            f'<h3 class="sub">Each band against training compute</h3><div class="panels">{"".join(curves)}</div>'
                            f'<h3 class="sub">Out-of-distribution against in-distribution, same checkpoints</h3><div class="panels">{"".join(scatters)}</div></section>')
    rows = table_rows(pts)
    head = ('<thead><tr><th rowspan="2">Study</th><th rowspan="2">Model</th><th class="grp" colspan="3">RL frontier’s end</th>'
            '<th class="grp" colspan="3">Distilled frontier’s end</th><th class="grp" colspan="3">Distilled − RL at equal in-distribution score</th></tr><tr>'
            + "".join(f'<th class="num">{b}</th>' for b in BANDS) * 2 + '<th class="num">level</th><th class="num" colspan="2">the two other bands</th></tr></thead>')
    table = "".join(f'<div class="tablewrap k-{k}"><table>{head}<tbody>{"".join(rows[k])}</tbody></table></div>' for k in KS)
    nav = " · ".join(f'<a href="#{s}">{n.split(",")[0]} {b}</a>' for s, (n, b) in STUDIES.items())
    key = lambda b: f'<span class="key"><svg width="36" height="6"><line x1="0" x2="36" y1="3" y2="3" stroke="{COLOR[b]}" stroke-width="4"/></svg>{b} validation puzzles</span>'
    done = len({p["ckpt"] for p in pts})
    partial = "" if done == total else f" <b>Partial:</b> {done:,} of {total:,} checkpoints are evaluated so far; lines are missing the rest."
    return f"""<title>Out-of-distribution generalization</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@600;700&display=swap">
<style>{CSS}</style>
<main>
<p class="eyebrow">Chess · 500 tokens per parameter · 10M / 20M / 50M / 100M</p>
<h1>Out-of-distribution generalization of RL and distilled checkpoints</h1>
<p class="lede">Every frontier checkpoint of the RL-vs-distillation studies, evaluated on the validation puzzles of all three rating bands (B1 800–1199, B2 1200–1599, B3 1600–1999), not only the band it trained on. 300 puzzles a band, 32 samples a puzzle.{partial}</p>
<nav>{nav}</nav>
<div class="toggle"><span>Metric:</span><div class="seg" role="group" aria-label="Metric">
<button type="button" data-k="1" aria-pressed="true">pass@1</button><button type="button" data-k="32" aria-pressed="false">pass@32</button></div></div>
<section id="summary"><h2>Summary</h2>
<p class="lede">Scores in %, at the end of each frontier (the training band shaded). The last three columns compare the two lines where both first reach the same in-distribution score (the highest level both reach): the distilled checkpoint’s score minus the RL checkpoint’s on the two bands it was not trained on. Shaded where the distilled checkpoint is ahead.</p>
{table}
<div class="legend">{"".join(key(b) for b in BANDS)}
<span class="key"><svg width="36" height="6"><line x1="0" x2="36" y1="3" y2="3" stroke="{INK}" stroke-width="3"/></svg>RL</span>
<span class="key"><svg width="36" height="6"><line x1="0" x2="36" y1="3" y2="3" stroke="{INK}" stroke-width="3" stroke-dasharray="7 6"/></svg>distilled</span>
<span class="key">heavier line and ●: the training band</span>
<span class="key"><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="{INK}"/></svg>RL checkpoint (scatter)</span>
<span class="key"><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#FFFFFF" stroke="{INK}" stroke-width="2"/></svg>distilled checkpoint (scatter)</span></div></section>
{"".join(sections)}
<div class="notes">
<p><b>Checkpoints.</b> The RL line is each size’s RL frontier from the comparison pages: the checkpoints that set a new best in-distribution validation score (smoothed over three validations) as training compute grows. The distilled line is the same for the size as a student, over every teacher, at teacher RL plus distillation compute. The 100M is never a student, so it has only an RL line. The out-of-distribution scatter also shows the distilled frontier points of each single teacher and of the teacher-RL-only compute count.</p>
<p><b>Evaluation.</b> Sampling at temperature 1 in half precision with the training runs’ decoding settings; pass@k is the unbiased estimate from 32 samples a puzzle. In-distribution values here are re-sampled, so they differ slightly from the smoothed values on the comparison pages. One checkpoint’s value has a standard error of roughly 1 to 2 points; the lines are not smoothed.</p>
<p><b>Start-matched.</b> The 10M’s RL line is its not-start-matched ladder’s; the 20M, 50M and 100M start RL from students of the 10M.</p>
<p>Built {time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())}.</p></div>
</main>
<script>
document.querySelectorAll('.toggle button').forEach(function (b) {{
  b.addEventListener('click', function () {{
    document.body.classList.toggle('k32', b.dataset.k === '32');
    document.querySelectorAll('.toggle button').forEach(function (o) {{ o.setAttribute('aria-pressed', String(o === b)); }});
  }});
}});
</script>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--html", required=True)
    a = ap.parse_args(argv)
    points = json.load(open(a.points))
    pts = load(points, a.results)
    with open(a.html, "w") as f:
        f.write(page(pts, len({p["ckpt"] for p in points})))
    print(f"{len({p['ckpt'] for p in pts})} of {len({p['ckpt'] for p in points})} checkpoints evaluated")


if __name__ == "__main__":
    main()
