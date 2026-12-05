"""Cut the paper's data snapshots (data/*.json) out of saved copies of the result pages.

Every page carries its data as JSON inside the HTML; a snapshot is that JSON, decoded and written with json.dump.
Nothing is fetched: pass the page's HTML file (the builder's output, or a saved copy of the published artifact).

  python extract_snapshots.py scaling CHESS_RLS_HTML
      20m5b.json              the 20M-5B entry of sizes[] in the chess RL sweep page's data (the JSON in
                              <script type="application/json" id="data">), reduced by slim_scaling to what scaling/
                              reads. Page: chess_rls.html, built by synth/reports/rls_report.py on branch jiahaoz.
  python extract_snapshots.py chess CHESS_OPD_HTML CHESS_OPD_B2_HTML CHESS_OPD_B3_HTML
      chess_opd_pages.json    {"B1": D, "B2": D, "B3": D}: `const D = ` of each band's RL vs distillation page
                              (chess_opd.html, chess_opd_b2.html, chess_opd_b3.html; the synth report builders on
                              branch jiahaoz).
  python extract_snapshots.py matched MATCHED_HTML
      chess_matched_b3.json   `const D = ` of the B3 start-matched page (artifact WK1tNDQr6xQ4vs37RbkMpv).
  python extract_snapshots.py math BOARD_HTML
      math_rule_pareto.json   `const P=`, the one whose first panel is "1.7B student" (the page has two `const P=`);
                              filled by run-board/pareto_r3.py
      math_top5.json          `const P0=`; filled by run-board/cmp_r3.py
      math_curves_steps.json  `const CURVES=`; filled by run-board/build.py
      math_curvesf.json       `const CURVESF=`; filled by run-board/build.py
                              Page: the TIS rerun board (artifact 5mJzsXRcAjfgfcdZnV5KoM), built by
                              .scale_train_supervisors/run-board/build_tis_r3.py (gitignored).

Files go to data/ next to this script, or to --out DIR. A newer page changes the paper's figures and the numbers its
text quotes (README.md): re-extract only as a deliberate paper update, and re-read what the figure scripts print.
"""
import argparse
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / 'data'
BOARD = {'math_rule_pareto.json': ('const P=', '[{"title":"1.7B student'), 'math_top5.json': ('const P0=', ''),
         'math_curves_steps.json': ('const CURVES=', ''), 'math_curvesf.json': ('const CURVESF=', '')}


def embedded(html, marker, head=''):
    """The JSON value that follows marker in html; head, the value's first characters, picks one of several markers."""
    return json.JSONDecoder().raw_decode(html, html.index(marker + head) + len(marker))[0]


def slim_scaling(size):
    """A size's entry of the sweep page's data, reduced to what scaling/load.py and plot_sec4.py read: the lr grid and,
    per batch size and lr, the run's validations as [rollouts, pass@1 %, trained TFLOPs]. Left out: the per-step
    training curves (2.4 MB of the 2.7 MB entry), the page's own fits and its text."""
    def run(r):
        return r and {**{k: r[k] for k in ('lr', 'seeds') if k in r}, 'val': [v[:3] for v in r['val']]}
    return {'model': size['model'], 'updated': size['updated'], 'lrs': size['lrs'],
            'batches': [{'rollouts': b['rollouts'], 'runs': [run(r) for r in b['runs']]} for b in size['batches']]}


def scaling(html):
    data = embedded(html, '<script type="application/json" id="data">')
    size = next(s for s in data['sizes'] if s['model'] == '20M-5B')
    print(f'20M-5B entry updated {size["updated"]}, {sum(bool(r) for b in size["batches"] for r in b["runs"])} runs')
    return {'20m5b.json': slim_scaling(size)}


def page(html):
    d = embedded(html, 'const D = ')
    done = sum(r['done'] for r in d['runs'])
    print(f'built {d["built"]}, {done} of {len(d["runs"])} runs done, {d["planned"]} planned')
    return d


def chess(b1, b2, b3):
    return {'chess_opd_pages.json': {'B1': page(b1), 'B2': page(b2), 'B3': page(b3)}}


def matched(html):
    return {'chess_matched_b3.json': page(html)}


def math_board(html):
    stamp = re.search(r'updated (\d{4}-\d\d-\d\d \d\d:\d\d UTC)', html)
    print(f'board updated {stamp.group(1) if stamp else "(no stamp found)"}')
    return {name: embedded(html, marker, head) for name, (marker, head) in BOARD.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=DATA, help='directory to write the JSON files to (default: data/)')
    ap.add_argument('snapshot', choices=('scaling', 'chess', 'matched', 'math'))
    ap.add_argument('html', nargs='+', type=Path, help='the page(s), in the order given above')
    a = ap.parse_args(argv)
    extract = {'scaling': scaling, 'chess': chess, 'matched': matched, 'math': math_board}[a.snapshot]
    want = 3 if a.snapshot == 'chess' else 1
    if len(a.html) != want:
        ap.error(f'{a.snapshot} takes {want} page(s), got {len(a.html)}')
    files = extract(*(p.read_text(encoding='utf-8') for p in a.html))
    a.out.mkdir(parents=True, exist_ok=True)
    for name, obj in files.items():
        with open(a.out / name, 'w') as f:
            json.dump(obj, f)
        print(f'{a.out / name}  {(a.out / name).stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
