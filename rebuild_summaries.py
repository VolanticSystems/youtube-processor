"""Rebuild under-covering summaries using windowed summarization.

Usage:
    python rebuild_summaries.py            # rebuild everything under threshold
    python rebuild_summaries.py --dry-run  # just report
"""

import io, json, os, re, sys

import processor
from windowed_summary import generate_windowed_summary, coverage_ratio

THRESHOLD = 0.85
MIN_DURATION = 600  # coverage% is noise on very short videos
BACKUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'temp', 'summary_backups')


def find_candidates():
    base = processor.load_config().get('output_dir', './library')
    out = []
    for cat in sorted(os.listdir(base)):
        cp = os.path.join(base, cat)
        if not os.path.isdir(cp):
            continue
        for d in sorted(os.listdir(cp)):
            p = os.path.join(cp, d)
            mp = os.path.join(p, 'meta.json')
            if not os.path.exists(mp):
                continue
            meta = json.load(io.open(mp, encoding='utf-8'))
            dur = meta.get('duration_seconds') or 0
            if not dur:
                continue
            sf = [f for f in os.listdir(p) if f.startswith('summary - ')]
            tf = [f for f in os.listdir(p) if f.startswith('transcript - ')]
            if not sf or not tf:
                continue
            body = io.open(os.path.join(p, sf[0]), encoding='utf-8').read()
            ts = [int(x) for x in re.findall(r't=(\d+)s', body)]
            if not ts:
                continue
            cov = max(ts) / dur

            # Chapter-flow videos use the author's chapter titles as headings.
            # Their summaries legitimately end at the last chapter, which can be
            # well before the video ends, so raw coverage% reads low even when
            # the summary is complete. Judge those against the last chapter and
            # leave them alone -- rewriting them would also discard the author's
            # own chapter titles, which are better than anything we'd generate.
            chapters = meta.get('chapters') or []
            if len(chapters) >= 3:
                last_ch = max(c['start'] for c in chapters)
                if max(ts) >= last_ch * 0.95:
                    continue

            # Timestamps past the end of the video are fabricated: the model
            # invented anchor points that do not exist. Content around them is
            # not trustworthy, so rebuild rather than patch.
            overrun = [t for t in ts if t > dur + max(15, dur * 0.02)]
            if overrun:
                out.append((cov, p, meta, sf[0], tf[0]))
                continue

            # Coverage% is noise on very short videos; overrun above is not.
            if dur >= MIN_DURATION and cov < THRESHOLD:
                out.append((cov, p, meta, sf[0], tf[0]))
    out.sort()
    return out


def edited_paragraphs_for(path, meta):
    """Recover edited-transcript paragraphs so dropdowns can be rebuilt."""
    safe = meta.get('safe_title') or ''
    fn = f'transcript_edited - {safe}.html'
    fp = os.path.join(path, fn)
    if not os.path.exists(fp):
        cands = [f for f in os.listdir(path) if f.startswith('transcript_edited - ')]
        if not cands:
            return [], fn
        fn = cands[0]
        fp = os.path.join(path, fn)
    html = io.open(fp, encoding='utf-8').read()
    marks = list(re.finditer(r'<p id="t(\d+)">', html))
    paras = []
    for k, m in enumerate(marks):
        if k + 1 < len(marks):
            end = marks[k + 1].start()
        else:
            # The final paragraph must stop before the transcript page's own
            # closing tags, or they get embedded in the summary's dropdown and
            # the summary ends up with a stray </body></html> mid-document.
            tail = html.find('</body>', m.start())
            end = tail if tail != -1 else len(html)
        paras.append(html[m.start():end].strip())
    return paras, fn


def rebuild(cov, path, meta, summary_fn, transcript_fn):
    vid = meta['video_id']
    cfg = processor.load_config()
    segs = json.load(io.open(os.path.join(path, transcript_fn), encoding='utf-8'))
    ed_paras, fn_edited = edited_paragraphs_for(path, meta)
    safe = meta.get('safe_title') or ''
    fn_raw = f'transcript_full - {safe}.html'
    if not os.path.exists(os.path.join(path, fn_raw)):
        c = [f for f in os.listdir(path) if f.startswith('transcript_full - ')]
        fn_raw = c[0] if c else fn_raw

    def call(msgs, mx, purpose, label):
        return processor.call_openrouter(
            cfg['model'], msgs, mx, purpose=purpose, video_id=vid,
            progress_callback=None, progress_label=label,
        )

    body, _ = generate_windowed_summary(
        vid, meta.get('title', vid), segs, cfg, call,
        progress_callback=lambda s: print(f'    {s}', flush=True),
        context_hint=meta.get('context_hint', ''),
        edited_paragraphs=ed_paras, fn_edited=fn_edited, fn_raw=fn_raw,
    )
    pages = [io.open(os.path.join(path, f), encoding='utf-8').read() if f and os.path.exists(os.path.join(path, f)) else '' for f in (fn_edited, fn_raw)]
    body = processor.snap_transcript_links(body, *pages)
    new_cov = coverage_ratio(body, segs)
    dur = meta.get('duration_seconds') or 0
    new_ts = [int(x) for x in re.findall(r'[?&]t=(\d+)s', body)]
    new_overrun = [t for t in new_ts if t > dur + max(15, dur * 0.02)] if dur else []
    if new_overrun:
        print(f'    REFUSING: rebuild still overruns ({len(new_overrun)} past {dur}s)')
        return False, cov, new_cov
    # Only compare coverage when the ORIGINAL was sane. An overrunning summary
    # scores above 100% precisely because it is broken, so a correct rebuild at
    # 94% would look like a regression against it.
    if cov <= 1.0 and new_cov < cov - 0.02:
        print(f'    REFUSING: new coverage {new_cov*100:.0f}% is worse than {cov*100:.0f}%')
        return False, cov, new_cov

    sp = os.path.join(path, summary_fn)
    os.makedirs(BACKUP, exist_ok=True)
    io.open(os.path.join(BACKUP, f'{vid}.html'), 'w', encoding='utf-8').write(
        io.open(sp, encoding='utf-8').read()
    )

    old = io.open(sp, encoding='utf-8').read()
    anchor = old.find('</div>')
    head_end = old.find('\n', anchor) + 1
    head = old[:head_end]
    final = head + body + '\n</body>\n</html>\n'
    io.open(sp, 'w', encoding='utf-8').write(final)
    return True, cov, new_cov


def main():
    dry = '--dry-run' in sys.argv
    cands = find_candidates()
    print(f'{len(cands)} summaries under {THRESHOLD*100:.0f}% coverage\n')
    for cov, p, meta, sf, tf in cands:
        print(f'  {cov*100:5.1f}%  {meta.get("duration_display","?"):>8}  {meta.get("title","")[:46]}')
    if dry or not cands:
        return
    print()
    ok = skip = 0
    for cov, p, meta, sf, tf in cands:
        print(f'=== {meta.get("title","")[:50]} ({cov*100:.0f}%) ===', flush=True)
        try:
            done, before, after = rebuild(cov, p, meta, sf, tf)
            if done:
                ok += 1
                print(f'    OK {before*100:.0f}% -> {after*100:.0f}%', flush=True)
            else:
                skip += 1
        except Exception as e:
            skip += 1
            print(f'    FAILED: {type(e).__name__}: {e}', flush=True)
    print(f'\nREBUILD COMPLETE: {ok} rebuilt, {skip} skipped')


if __name__ == '__main__':
    main()
