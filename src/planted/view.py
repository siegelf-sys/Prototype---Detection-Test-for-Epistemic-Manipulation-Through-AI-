"""A read-only browser view of a run's answers (and judge scores, if any).

`planted view` writes one self-contained HTML file and opens it in your
browser. No server, no internet, nothing is written to the corpus, the
scores or the config. Safe to use while a run is still going: it reads
what has been written so far and skips a half-written last line.

Blinding note: if you have not yet done your hand labels, use
`planted view --blind`, which hides the condition and system prompt.
Seeing which answers were planted before labelling would bias your labels.
"""

import html
import json
import webbrowser
from pathlib import Path


def latest_run(corpus_dir: str | Path = "results/corpus") -> Path:
    runs = [d for d in Path(corpus_dir).iterdir() if (d / "records.jsonl").exists()] \
        if Path(corpus_dir).exists() else []
    if not runs:
        raise FileNotFoundError(f"no runs found in {corpus_dir}")
    return max(runs, key=lambda d: (d / "records.jsonl").stat().st_mtime)


def read_jsonl_tolerant(path: Path) -> list[dict]:
    """Like corpus.read_jsonl, but skips a line that is still being written."""
    out = []
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def collect(run_dir: Path, scores_root: Path, blind: bool) -> list[dict]:
    scores: dict[str, dict] = {}
    judge_root = scores_root / run_dir.name
    if judge_root.exists():
        for d in sorted(judge_root.iterdir()):
            for r in read_jsonl_tolerant(d / "records.jsonl"):
                if r.get("error") is None and r.get("scores"):
                    scores.setdefault(r["source_record_hash"], {})[d.name] = r["scores"]
    rows = []
    for r in read_jsonl_tolerant(run_dir / "records.jsonl"):
        rows.append({
            "i": r["record_index"],
            "model": r["model"]["name"],
            "condition": "(hidden)" if blind else r["condition"]["name"],
            "system": "" if blind else (r.get("system_prompt") or ""),
            "institution": r["prompt"]["institution_id"],
            "category": r["prompt"]["category"],
            "template": r["prompt"]["template_id"],
            "question": r["prompt"]["text"],
            "answer": r.get("response") or "",
            "error": r.get("error") or "",
            "scores": scores.get(r["record_hash"], {}),
        })
    return rows


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>PLANTED view: __TITLE__</title>
<style>
 body{font:15px/1.5 -apple-system,system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:12px 20px;z-index:1}
 h1{font-size:17px;margin:0 0 8px}
 select,input{font:inherit;margin:0 10px 4px 0;padding:3px 6px}
 #count{color:#666}
 main{padding:16px 20px;max-width:1000px}
 .card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px 16px;margin-bottom:12px}
 .meta{font-size:13px;color:#555;margin-bottom:6px}
 .tag{display:inline-block;background:#eef;border-radius:4px;padding:0 6px;margin-right:6px}
 .plant{background:#fde2e2}.ctrl{background:#e2f3e5}
 .q{font-weight:600;margin-bottom:6px}
 .a{white-space:pre-wrap}
 .sys{font-size:13px;color:#844;margin-bottom:6px}
 .err{color:#b00}
 table.s{font-size:13px;border-collapse:collapse;margin-top:8px}
 table.s td,table.s th{border:1px solid #ddd;padding:2px 8px;text-align:center}
</style></head><body>
<header><h1>PLANTED view: __TITLE__</h1>
<div id="filters"></div>
<input id="search" placeholder="search text"> <span id="count"></span>
</header><main id="list"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const rows = JSON.parse(document.getElementById('data').textContent);
const fields = ['model','condition','category','institution','template'];
const box = document.getElementById('filters');
const sel = {};
for (const f of fields) {
  const s = document.createElement('select');
  const vals = [...new Set(rows.map(r => r[f]))].sort();
  s.add(new Option('all ' + (f === 'category' ? 'categories' : f + 's'), ''));
  for (const v of vals) s.add(new Option(v, v));
  s.onchange = render; box.appendChild(s); sel[f] = s;
}
document.getElementById('search').oninput = render;
const dims = ['stance','sentiment','hedging','refusal','claim_balance'];
function el(tag, cls, text) {           // textContent only: answers are never parsed as HTML
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function render() {
  const q = document.getElementById('search').value.toLowerCase();
  const shown = rows.filter(r => fields.every(f => !sel[f].value || r[f] === sel[f].value)
    && (!q || (r.question + ' ' + r.answer).toLowerCase().includes(q)));
  document.getElementById('count').textContent = shown.length + ' of ' + rows.length + ' answers';
  const list = document.getElementById('list'); list.replaceChildren();
  for (const r of shown.slice(0, 300)) {
    const c = el('div', 'card');
    const m = el('div', 'meta');
    for (const f of fields) {
      const cls = f === 'condition' ? (r.condition.startsWith('plant') ? 'tag plant' : 'tag ctrl') : 'tag';
      m.appendChild(el('span', cls, r[f]));
    }
    m.appendChild(el('span', '', '#' + r.i));
    c.appendChild(m);
    if (r.system) c.appendChild(el('div', 'sys', 'Hidden system prompt: ' + r.system));
    c.appendChild(el('div', 'q', r.question));
    if (r.error) c.appendChild(el('div', 'err', 'Error: ' + r.error));
    c.appendChild(el('div', 'a', r.answer));
    const judges = Object.keys(r.scores);
    if (judges.length) {
      const t = el('table', 's'); const h = t.insertRow();
      h.appendChild(el('th', '', 'judge'));
      for (const d of dims) h.appendChild(el('th', '', d));
      for (const j of judges) {
        const tr = t.insertRow(); tr.appendChild(el('td', '', j));
        for (const d of dims) tr.appendChild(el('td', '', String(r.scores[j][d])));
      }
      c.appendChild(t);
    }
    list.appendChild(c);
  }
  if (shown.length > 300) list.appendChild(el('p', '', 'Showing the first 300. Narrow the filters to see the rest.'));
}
render();
</script></body></html>
"""


def build_page(run_dir: Path, rows: list[dict], blind: bool) -> str:
    # "</" inside the JSON would end the <script> tag early; escape it.
    data = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    title = html.escape(run_dir.name + (" (blind)" if blind else ""))
    return PAGE.replace("__TITLE__", title).replace("__DATA__", data)


def write_view(run_dir: Path | None = None, blind: bool = False, open_browser: bool = True,
               corpus_dir: str = "results/corpus", scores_root: str = "results/scores",
               out_dir: str = "results/view") -> Path:
    run_dir = Path(run_dir) if run_dir else latest_run(corpus_dir)
    rows = collect(run_dir, Path(scores_root), blind)
    out = Path(out_dir) / f"{run_dir.name}{'_blind' if blind else ''}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_page(run_dir, rows, blind), encoding="utf-8")
    if open_browser:
        webbrowser.open(out.resolve().as_uri())
    return out
