import ast
import base64
import html
import json
import re
from datetime import timedelta
from urllib.parse import quote

import logging
import os
import time
import pickle

from datetime import datetime
from pathlib import Path


def setup_logger(output_directory, analysis_id_short):
    Path(output_directory).mkdir(parents=True, exist_ok=True)

    log_file = os.path.join(
        output_directory,
        f'{datetime.today().strftime("%Y%m%d")}_{analysis_id_short}.log'
    )

    # clear root handlers (important in notebooks)
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(log_file, encoding='utf-8')]
    )

    return logging.getLogger()  # optional: return root logger


def log_and_print(message):
    logging.info(message)
    print(message)

def save_as_pickle(data_to_save, output_directory, analysis_id_short, step):
    step_str = str(step).rjust(2, '0')
    pickle_file = os.path.join(output_directory, 
                 f'{datetime.today().strftime("%Y%m%d")}_{analysis_id_short}_{step_str}.pickle')
    
    with open(pickle_file, 'wb') as f:
        pickle.dump(data_to_save, f)

    logging.info(f'data_saved to {pickle_file}')
    print(f'\ndata_saved to {pickle_file}')


def log_args_and_time(func):
    def wrapper(*args, **kwargs):
        log_and_print(f"Time before: {time.ctime()}")
        log_and_print(f"Called {func.__name__} with args={args}, kwargs={kwargs}")
        result = func(*args, **kwargs)
        log_and_print(f"Time after: {time.ctime()}")
        return result
    return wrapper

def make_output_dir(*subdirs: str, base: Path = None) -> Path:
    base = base or Path(os.getenv('SMPP_INPUT_DIR'))
    date_str = datetime.now().strftime('%Y%m%d')
    out_dir = base.joinpath(*subdirs) / f"{date_str}_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

_IMG_MIME = {'.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}
_LOG_REC = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) ([A-Z]+) ?(.*)$')
_IMG_PATH = re.compile(r'([^\s\'"<>|]+\.(?:svg|png|jpe?g))\b', re.I)
_IMG_SUFFIX = re.compile(r'([\w\-.]*)\.(?:svg|png|jpe?g)\b', re.I)

_SUMMARY_CSS = '''
:root { color-scheme: light; }
body { font: 13px/1.45 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color: #1d1d1f; background: #fff; max-width: 1000px; margin: 24px auto; padding: 0 16px; }
h1 { font-size: 22px; margin: 28px 0 8px; }
h2 { font-size: 18px; margin: 26px 0 6px; border-bottom: 1px solid #ccc; padding-bottom: 3px; }
h3 { font-size: 15px; margin: 18px 0 4px; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; }
.span { font-size: 11px; font-weight: normal; color: #888; margin-left: 8px; }
.cell { font-size: 12px; color: #555; margin: 10px 0 2px; font-style: italic; }
pre { font: 11px/1.35 Consolas, Menlo, monospace; white-space: pre-wrap; word-break: break-word;
      background: #f6f6f6; border-left: 3px solid #ddd; padding: 6px 8px; margin: 2px 0 8px; }
pre .t { color: #999; } pre .w { color: #a15c00; } pre .e { color: #b00020; font-weight: bold; }
figure { margin: 8px 0 14px; break-inside: avoid; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 24cm; height: auto; display: block; }
figcaption { font-size: 11px; color: #777; margin-top: 3px; }
.note { color: #666; font-size: 12px; } .warn { color: #b00020; font-size: 12px; }
.empty { color: #aaa; font-size: 11px; margin: 0 0 4px; }
table.meta { border-collapse: collapse; margin: 8px 0 12px; }
table.meta th { text-align: left; font-weight: 600; padding: 2px 14px 2px 0; vertical-align: top; }
table.meta td { padding: 2px 0; word-break: break-word; }
a { color: #0b57d0; }
@page { margin: 12mm; }
@media print { body { margin: 0; max-width: none; } pre { background: none; } }
'''


def _read_log(log_path):
    records = []
    for line in Path(log_path).read_text(encoding='utf-8', errors='replace').splitlines():
        m = _LOG_REC.match(line)
        if m:
            t = datetime.strptime(m[1], '%Y-%m-%d %H:%M:%S') + timedelta(milliseconds=int(m[2]))
            records.append({'t': t, 'level': m[3], 'msg': m[4]})
        elif records:
            records[-1]['msg'] += '\n' + line          # multi-line messages, tracebacks
    return records


def _log_templates(src):
    """Static text parts of each log_and_print(...) argument; None marks a {placeholder}."""
    clean = '\n'.join('' if l.lstrip().startswith(('%', '!')) else l for l in src.splitlines())
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        fname = getattr(node.func, 'id', None) or getattr(node.func, 'attr', None)
        if fname != 'log_and_print':
            continue
        a = node.args[0]
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            out.append((a.value,))
        elif isinstance(a, ast.JoinedStr):
            out.append(tuple(v.value if isinstance(v, ast.Constant) else None for v in a.values))
    return out


def _notebook_structure(nb_path):
    """Sections (from markdown headings) and code cells with their section, label and match keys."""
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    sections = [{'level': 2, 'title': 'Before the first heading'}]
    raw = []
    for c in nb.get('cells', []):
        src = c.get('source', '')
        src = ''.join(src) if isinstance(src, list) else src
        if c.get('cell_type') == 'markdown':
            for line in src.splitlines():
                m = re.match(r'^(#{1,3})\s+(.+?)\s*#*\s*$', line)
                if m:                                  # first heading of the cell starts a section
                    sections.append({'level': len(m[1]), 'title': m[2]})
                    break
        elif c.get('cell_type') == 'code':
            label = next((l.lstrip('# ').strip() for l in src.splitlines() if l.strip().startswith('#')), '')
            sufs = {m.group(0) for m in _IMG_SUFFIX.finditer(src) if len(m.group(1)) >= 2}
            raw.append({'sec': len(sections) - 1, 'label': label, 'tpl': _log_templates(src), 'sufs': sufs})

    count = {}
    for cc in raw:
        for key in set(cc['tpl']):
            count[key] = count.get(key, 0) + 1
    code_cells = []
    for cc in raw:
        rx = []
        for key in set(cc['tpl']):
            static = sum(len(p.strip()) for p in key if p)
            if static >= 6 and count[key] < 3:         # templates shared by 3+ cells are not used
                rx.append(re.compile(''.join(re.escape(p) if p is not None else '.*?' for p in key), re.S))
        code_cells.append({'sec': cc['sec'], 'label': cc['label'], 'rx': rx, 'sufs': cc['sufs']})
    return sections, code_cells


def _fmt_size(n):
    return f'{n / 1e6:.1f} MB' if n >= 1e5 else f'{n / 1e3:.0f} kB'


_IMG_MIME = {'.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}
_LOG_REC = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) ([A-Z]+) ?(.*)$')
_IMG_PATH = re.compile(r'([^\s\'"<>|]+\.(?:svg|png|jpe?g))\b', re.I)
_IMG_SUFFIX = re.compile(r'([\w\-.]*)\.(?:svg|png|jpe?g)\b', re.I)

_SUMMARY_CSS = '''
:root { color-scheme: light; }
body { font: 13px/1.45 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
       color: #1d1d1f; background: #fff; max-width: 1000px; margin: 24px auto; padding: 0 16px; }
h1 { font-size: 22px; margin: 28px 0 8px; }
h2 { font-size: 18px; margin: 26px 0 6px; border-bottom: 1px solid #ccc; padding-bottom: 3px; }
h3 { font-size: 15px; margin: 18px 0 4px; }
h1, h2, h3 { break-after: avoid; page-break-after: avoid; }
.span { font-size: 11px; font-weight: normal; color: #888; margin-left: 8px; }
.cell { font-size: 12px; color: #555; margin: 10px 0 2px; font-style: italic; }
.cell.rerun { color: #a15c00; }
pre { font: 11px/1.35 Consolas, Menlo, monospace; white-space: pre-wrap; word-break: break-word;
      background: #f6f6f6; border-left: 3px solid #ddd; padding: 6px 8px; margin: 2px 0 8px; }
pre .t { color: #999; } pre .w { color: #a15c00; } pre .e { color: #b00020; font-weight: bold; }
figure { margin: 8px 0 14px; break-inside: avoid; page-break-inside: avoid; }
figure img { max-width: 100%; max-height: 24cm; height: auto; display: block; }
figcaption { font-size: 11px; color: #777; margin-top: 3px; }
.note { color: #666; font-size: 12px; } .warn { color: #b00020; font-size: 12px; }
.empty { color: #aaa; font-size: 11px; margin: 0 0 4px; }
table.meta { border-collapse: collapse; margin: 8px 0 12px; }
table.meta th { text-align: left; font-weight: 600; padding: 2px 14px 2px 0; vertical-align: top; }
table.meta td { padding: 2px 0; word-break: break-word; }
a { color: #0b57d0; }
@page { margin: 12mm; }
@media print { body { margin: 0; max-width: none; } pre { background: none; } }
'''


def _read_log(log_path):
    records = []
    for line in Path(log_path).read_text(encoding='utf-8', errors='replace').splitlines():
        m = _LOG_REC.match(line)
        if m:
            t = datetime.strptime(m[1], '%Y-%m-%d %H:%M:%S') + timedelta(milliseconds=int(m[2]))
            records.append({'t': t, 'level': m[3], 'msg': m[4]})
        elif records:
            records[-1]['msg'] += '\n' + line          # multi-line messages, tracebacks
    return records


def _log_templates(src):
    """Static text parts of each log_and_print(...) argument; None marks a {placeholder}."""
    clean = '\n'.join('' if l.lstrip().startswith(('%', '!')) else l for l in src.splitlines())
    try:
        tree = ast.parse(clean)
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.args):
            continue
        fname = getattr(node.func, 'id', None) or getattr(node.func, 'attr', None)
        if fname != 'log_and_print':
            continue
        a = node.args[0]
        if isinstance(a, ast.Constant) and isinstance(a.value, str):
            out.append((a.value,))
        elif isinstance(a, ast.JoinedStr):
            out.append(tuple(v.value if isinstance(v, ast.Constant) else None for v in a.values))
    return out


def _notebook_structure(nb_path):
    """Sections (from markdown headings) and code cells with their section, label and match keys."""
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    sections = [{'level': 2, 'title': 'Before the first heading'}]
    raw = []
    for c in nb.get('cells', []):
        src = c.get('source', '')
        src = ''.join(src) if isinstance(src, list) else src
        if c.get('cell_type') == 'markdown':
            for line in src.splitlines():
                m = re.match(r'^(#{1,3})\s+(.+?)\s*#*\s*$', line)
                if m:                                  # first heading of the cell starts a section
                    sections.append({'level': len(m[1]), 'title': m[2]})
                    break
        elif c.get('cell_type') == 'code':
            label = next((l.lstrip('# ').strip() for l in src.splitlines() if l.strip().startswith('#')), '')
            sufs = {m.group(0) for m in _IMG_SUFFIX.finditer(src) if len(m.group(1)) >= 2}
            raw.append({'sec': len(sections) - 1, 'label': label, 'tpl': _log_templates(src), 'sufs': sufs})

    count = {}
    for cc in raw:
        for key in set(cc['tpl']):
            count[key] = count.get(key, 0) + 1
    code_cells = []
    for cc in raw:
        rx = []
        for key in set(cc['tpl']):
            static = sum(len(p.strip()) for p in key if p)
            if static >= 6 and count[key] < 3:         # templates shared by 3+ cells are not used
                rx.append(re.compile(''.join(re.escape(p) if p is not None else '.*?' for p in key), re.S))
        code_cells.append({'sec': cc['sec'], 'label': cc['label'], 'rx': rx, 'sufs': cc['sufs']})
    return sections, code_cells


def _fmt_size(n):
    return f'{n / 1e6:.1f} MB' if n >= 1e5 else f'{n / 1e3:.0f} kB'


def write_run_summary(output_dir, notebook=None, log_file=None, run=-1, max_embed_mb=20,
                      slack_min=15, show_empty_sections=True, report_name=None):
    """
    Write a printable HTML summary of a pipeline run.

    Log records and figures are listed in run order under the markdown headings of the notebook.
    Figures are embedded in the HTML file. Only the standard library is used.

    Parameters
    ----------
    output_dir : str or Path
        Folder with the log file and the saved figures.
    notebook : str or Path, optional
        Notebook whose headings structure the summary. None: one flat section.
    log_file : str or Path, optional
        Log file, absolute or relative to output_dir. None: newest *.log in output_dir.
    run : int
        Index of the run within the log file; runs are split at 'output directory:' records.
    max_embed_mb : float
        Figures larger than this are linked instead of embedded.
    slack_min : float
        Minutes after the last log record in which figures without a log record are included.
    show_empty_sections : bool
        Show headings of sections without log records or figures.
    report_name : str, optional
        File name of the summary. None: <log name>_summary.html.

    Returns
    -------
    Path
        Path of the written HTML file.
    """
    esc = html.escape
    out_dir = Path(output_dir).expanduser()
    if not out_dir.is_dir():
        raise FileNotFoundError(f'Output folder not found: {out_dir}')

    # log
    if log_file:
        log_path = Path(log_file)
        if not log_path.is_absolute():
            log_path = out_dir / log_path
    else:
        logs = sorted(out_dir.glob('*.log'), key=lambda p: p.stat().st_mtime)
        if not logs:
            raise FileNotFoundError(f'No *.log file in {out_dir}')
        log_path = logs[-1]
    records = _read_log(log_path)
    if not records:
        raise ValueError(f'No log records found in {log_path}')

    starts = [i for i, r in enumerate(records) if r['msg'].lstrip().startswith('output directory:')]
    if not starts or starts[0] != 0:
        starts = [0] + starts
    bounds = list(zip(starts, starts[1:] + [len(records)]))
    run_no = range(len(bounds))[run]
    i0, i1 = bounds[run_no]
    run_recs = records[i0:i1]
    t_start, t_end = run_recs[0]['t'], run_recs[-1]['t']
    t_next = records[i1]['t'] if i1 < len(records) else None

    # events: log records and figures, in run order
    files = {p.name: p for p in out_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMG_MIME}
    events, logged_names = [], set()
    for r in run_recs:
        events.append({'kind': 'log', **r})
        for p in _IMG_PATH.findall(r['msg']):
            name = re.split(r'[\\/]', p)[-1]
            events.append({'kind': 'fig', 't': r['t'], 'name': name, 'logged': True})
            logged_names.add(name)

    win_end = t_end + timedelta(minutes=slack_min)
    if t_next is not None:
        win_end = min(win_end, t_next)
    unplaced = []
    for name, p in sorted(files.items()):
        if name in logged_names:
            continue
        mt = datetime.fromtimestamp(p.stat().st_mtime)
        if t_start - timedelta(minutes=1) <= mt <= win_end:
            events.append({'kind': 'fig', 't': mt, 'name': name, 'logged': False})
        else:
            unplaced.append(name)
    events.sort(key=lambda e: e['t'])                 # stable: log order kept for equal times

    # repeated warnings: first occurrence kept, with the total count
    warn_count = {}
    for e in events:
        if e['kind'] == 'log' and e['level'] == 'WARNING':
            warn_count[e['msg']] = warn_count.get(e['msg'], 0) + 1
    seen_warn, kept = set(), []
    for e in events:
        if e['kind'] == 'log' and e['level'] == 'WARNING':
            if e['msg'] in seen_warn:
                continue
            seen_warn.add(e['msg'])
            e['repeat'] = warn_count[e['msg']]
        kept.append(e)
    events = kept
    last_seen ={e['name']: k for k, e in enumerate(events) if e['kind'] == 'fig'}

    # notebook structure
    sections, code_cells, nb_note = [], [], 'not given: one flat section'
    if notebook:
        try:
            sections, code_cells = _notebook_structure(notebook)
            nb_note = Path(notebook).name
        except (OSError, ValueError) as err:
            nb_note = f'not read ({err}): one flat section'
    if not code_cells:
        sections = [{'level': 2, 'title': 'Run log'}]
        code_cells = [{'sec': 0, 'label': '', 'rx': [], 'sufs': set()}]

    # each event goes to the nearest matching cell at or after the current one;
    # a log record that matches only one earlier cell is labelled as a rerun of that cell
    cursor, cell_now, rerun_now = 0, 0, False
    for e in events:
        cands = []
        if e['kind'] == 'log':
            cands = [ci for ci, cc in enumerate(code_cells) if any(rx.fullmatch(e['msg']) for rx in cc['rx'])]
        else:
            best = 0
            for ci, cc in enumerate(code_cells):
                for s in cc['sufs']:
                    if e['name'].endswith(s):
                        if len(s) > best:
                            best, cands = len(s), [ci]
                        elif len(s) == best and ci not in cands:
                            cands.append(ci)
        fwd = [c for c in cands if c >= cursor]
        if fwd:
            cursor = cell_now = min(fwd)
            rerun_now = False
        elif e['kind'] == 'log' and len(cands) == 1:
            cell_now, rerun_now = cands[0], True
        e['cell'], e['rerun'] = cell_now, rerun_now
        e['sec'] = code_cells[cursor]['sec']

    # HTML
    def figure_html(k, e):
        name = e['name']
        if last_seen.get(name) != k:
            return f'<p class="note">{esc(name)}: saved again later in the run, shown there.</p>'
        p = files.get(name)
        if p is None:
            return f'<p class="warn">Figure not found in the output folder: {esc(name)}</p>'
        size = p.stat().st_size
        note = '' if e['logged'] else ' · no log record, placed by file time'
        cap = f'{esc(name)} · {_fmt_size(size)}{note}'
        if size > max_embed_mb * 1e6:
            return f'<p class="note">Not embedded (over {max_embed_mb} MB): <a href="{quote(name)}">{cap}</a></p>'
        try:
            data = base64.b64encode(p.read_bytes()).decode('ascii')
        except OSError as err:
            return f'<p class="warn">Figure not read: {esc(name)} ({esc(str(err))})</p>'
        mime = _IMG_MIME[p.suffix.lower()]
        return f'<figure><img src="data:{mime};base64,{data}" alt="{esc(name)}"><figcaption>{cap}</figcaption></figure>'

    def log_line_html(e):
        cls = {'WARNING': 'w', 'ERROR': 'e', 'CRITICAL': 'e'}.get(e['level'], '')
        lvl = '' if e['level'] == 'INFO' else f"{e['level']} "
        rep = f' <span class="t">×{e["repeat"]}</span>' if e.get('repeat', 1) > 1 else ''
        return f'<span class="{cls}"><span class="t">{e["t"]:%H:%M:%S}</span> {esc(lvl + e["msg"].strip(chr(10)))}{rep}</span>'

    by_sec = {}
    for k, e in enumerate(events):
        by_sec.setdefault(e['sec'], []).append((k, e))

    body = []
    for si, sec in enumerate(sections):
        evs = by_sec.get(si, [])
        if not evs and not show_empty_sections:
            continue
        h = min(max(sec['level'], 1), 3)
        times = [e['t'] for _, e in evs if e['kind'] == 'log']
        span = f' <span class="span">{min(times):%H:%M:%S}–{max(times):%H:%M:%S}</span>' if times else ''
        body.append(f'<h{h}>{esc(sec["title"])}{span}</h{h}>')
        if not evs:
            body.append('<p class="empty">No log records or figures.</p>')
            continue
        cell, buf = None, []
        for k, e in evs:
            key = (e['cell'], e['rerun'])
            if key != cell or e['kind'] == 'fig':
                if buf:
                    body.append('<pre>' + '\n'.join(buf) + '</pre>')
                    buf = []
            if key != cell:
                cell = key
                cc = code_cells[e['cell']]
                if e['rerun']:
                    body.append(f'<div class="cell rerun">▸ rerun from {esc(sections[cc["sec"]]["title"])}: '
                                f'{esc(cc["label"])}</div>')
                elif cc['label']:
                    body.append(f'<div class="cell">▸ {esc(cc["label"])}</div>')
            if e['kind'] == 'log':
                buf.append(log_line_html(e))
            else:
                body.append(figure_html(k, e))
        if buf:
            body.append('<pre>' + '\n'.join(buf) + '</pre>')

    n_warn = sum(r['level'] == 'WARNING' for r in run_recs)
    n_err = sum(r['level'] in ('ERROR', 'CRITICAL') for r in run_recs)
    n_fig = sum(1 for k, e in enumerate(events) if e['kind'] == 'fig' and last_seen[e['name']] == k)
    n_ckpt = sum('data_saved to' in r['msg'] for r in run_recs)
    missing = sorted(n for n in logged_names if n not in files)
    last_msg = run_recs[-1]['msg'].strip()
    last_msg = last_msg.splitlines()[0] if last_msg else ''
    rows = [
        ('Log file', log_path.name),
        ('Run', f'{run_no + 1} of {len(bounds)} in this log'),
        ('Notebook', nb_note),
        ('Start', f'{t_start:%Y-%m-%d %H:%M:%S}'),
        ('Last log record', f'{t_end:%Y-%m-%d %H:%M:%S} (after {str(t_end - t_start).split(".")[0]})'),
        ('Last message', last_msg[:200]),
        ('Log records', f'{len(run_recs)} ({n_warn} warnings, {len(warn_count)} distinct; {n_err} errors)'),
        ('Figures', f'{n_fig} shown, {len(missing)} missing, {len(unplaced)} outside this run'),
        ('Checkpoints', f'{n_ckpt} pickles written'),
    ]
    head = ['<table class="meta">'] + [f'<tr><th>{esc(a)}</th><td>{esc(b)}</td></tr>' for a, b in rows] + ['</table>']
    if missing:
        head.append('<p class="warn">Logged but not in the folder: ' + ', '.join(esc(n) for n in missing) + '</p>')
    if unplaced:
        head.append('<p class="note">Figures in the folder saved outside this run (by file time), not shown: '
                    + ', '.join(f'<a href="{quote(n)}">{esc(n)}</a>' for n in unplaced) + '</p>')

    title = f'Run summary · {log_path.stem}'
    page = '\n'.join([
        '<!doctype html>',
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{esc(title)}</title>',
        f'<style>{_SUMMARY_CSS}</style></head><body>',
        f'<h1>{esc(title)}</h1>',
        f'<p class="note">Generated {datetime.now():%Y-%m-%d %H:%M} from {esc(str(out_dir))}</p>',
        *head,
        *body,
        '</body></html>',
    ])

    report = out_dir / (report_name or f'{log_path.stem}_summary.html')
    report.write_text(page, encoding='utf-8')
    print(f'Run {run_no + 1}/{len(bounds)}: {len(run_recs)} log records, {n_fig} figures, '
          f'{n_warn} warnings, {n_err} errors')
    if missing:
        print(f'Missing figures: {missing}')
    print(f'Summary written to {report} ({_fmt_size(report.stat().st_size)})')
    return report