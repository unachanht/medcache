"""Chunked cohort selection and cleaning adapted from the original MIMIC loaders."""
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .assembly import assemble, render_md, render_raw, subject_facts, template
from .io import new_output, read_json, write_json

LAB_COLUMNS = ['subject_id', 'hadm_id', 'itemid', 'charttime', 'valuenum', 'valueuom',
               'ref_range_lower', 'ref_range_upper']


def table_path(directory, table):
    for extension in ('.csv.gz', '.csv'):
        path = Path(directory).expanduser() / (table + extension)
        if path.is_file():
            return path
    raise FileNotFoundError(f'Missing {table}.csv.gz or {table}.csv in {directory}')


def clean_admissions(frame):
    frame = frame.copy()
    for name in ('subject_id', 'hadm_id'):
        frame[name] = pd.to_numeric(frame[name], errors='coerce')
    for name in ('admittime', 'dischtime'):
        frame[name] = pd.to_datetime(frame[name], errors='coerce')
    frame = frame.dropna(subset=['subject_id', 'hadm_id', 'admittime'])
    frame[['subject_id', 'hadm_id']] = frame[['subject_id', 'hadm_id']].astype('int64')
    return frame.drop_duplicates(subset=['subject_id', 'hadm_id'])


def cohort(admissions, pool=160, min_visits=8, subject_ids=None):
    counts = admissions.groupby('subject_id').hadm_id.nunique()
    eligible = sorted(int(s) for s in counts[counts >= min_visits].index)
    if subject_ids is not None:
        selected = sorted(set(int(s) for s in subject_ids))
        if not selected or not set(selected).issubset(eligible):
            raise ValueError('Explicit cohort is empty or includes subjects below the admission threshold.')
    else:
        selected = eligible[:pool]
    if not selected:
        raise ValueError('No patients meet the admission threshold.')
    first = admissions[admissions.subject_id.isin(selected)].groupby('subject_id').admittime.min().to_dict()
    return selected, first


def load_labs(path, subject_ids, chunksize=500_000):
    parts = []
    scanned = rejected = 0
    for chunk in pd.read_csv(path, usecols=LAB_COLUMNS, chunksize=chunksize):
        scanned += len(chunk)
        chunk['subject_id'] = pd.to_numeric(chunk.subject_id, errors='coerce')
        sub = chunk[chunk.subject_id.isin(subject_ids)].copy()
        before = len(sub)
        for col in ('hadm_id', 'itemid', 'valuenum'):
            sub[col] = pd.to_numeric(sub[col], errors='coerce')
        sub['charttime'] = pd.to_datetime(sub.charttime, errors='coerce')
        sub = sub.dropna(subset=['hadm_id', 'itemid', 'valuenum', 'charttime'])
        sub = sub[~sub.valuenum.isin([float('inf'), float('-inf')])]
        rejected += before - len(sub)
        if not sub.empty:
            parts.append(sub)
    if not parts:
        raise ValueError('No usable numeric lab records for the selected cohort.')
    return pd.concat(parts, ignore_index=True), {'lab_rows_scanned': scanned, 'invalid_lab_rows': rejected}


def text(value):
    return '' if pd.isna(value) else str(value).strip()


def load_prescriptions(path, subject_ids, chunksize=300_000):
    out = {}
    cols = ['subject_id', 'drug', 'dose_val_rx', 'dose_unit_rx', 'starttime', 'stoptime']
    for chunk in pd.read_csv(path, usecols=cols, chunksize=chunksize, low_memory=False):
        for row in chunk[chunk.subject_id.isin(subject_ids)].itertuples():
            start = pd.to_datetime(row.starttime, errors='coerce')
            stop = pd.to_datetime(row.stoptime, errors='coerce')
            if not text(row.drug) or pd.isna(start):
                continue
            out.setdefault(int(row.subject_id), []).append({
                'drug': text(row.drug), 'dose': f'{text(row.dose_val_rx)} {text(row.dose_unit_rx)}'.strip(),
                'start': start.date().isoformat(), 'stop': '' if pd.isna(stop) else stop.date().isoformat(),
            })
    return out


def load_notes(paths, subject_ids, max_words=260, chunksize=20_000):
    out = {}
    for path in paths:  # Preserve original radiology-before-discharge source order.
        for chunk in pd.read_csv(path, usecols=['subject_id', 'note_type', 'charttime', 'text'], chunksize=chunksize):
            for row in chunk[chunk.subject_id.isin(subject_ids)].itertuples():
                date = pd.to_datetime(row.charttime, errors='coerce')
                if pd.isna(date) or not text(row.text):
                    continue
                out.setdefault(int(row.subject_id), []).append({
                    'note_type': text(row.note_type), 'charttime': date.isoformat(),
                    'text': ' '.join(text(row.text).split()[:max_words]),
                })
    return out


def prepare(args):
    if args.n < 1 or args.pool < args.n or args.min_visits < 1 or args.chunksize < 1:
        raise ValueError('Require pool >= n >= 1, min-visits >= 1, and chunksize >= 1.')
    inputs = {name: table_path(args.mimic_hosp, name) for name in
              ('admissions', 'd_labitems', 'labevents', 'prescriptions')}
    inputs.update({name: table_path(args.mimic_note, name) for name in ('radiology', 'discharge')})
    admissions = clean_admissions(pd.read_csv(inputs['admissions'], usecols=['subject_id', 'hadm_id', 'admittime', 'dischtime']))
    explicit = read_json(args.cohort_file) if args.cohort_file else None
    if isinstance(explicit, dict):
        explicit = explicit['subject_ids']
    ids, first = cohort(admissions, args.pool, args.min_visits, explicit)
    labs, scan = load_labs(inputs['labevents'], ids, args.chunksize)
    items_frame = pd.read_csv(inputs['d_labitems'], usecols=['itemid', 'label']).dropna()
    items = dict(zip(items_frame.itemid.astype(int), items_frame.label.astype(str)))
    selected = []
    for sid in ids:
        facts = subject_facts(sid, labs, items, first)
        if facts:
            selected.append((sid, facts))
        if explicit is None and len(selected) == args.n:
            break
    if explicit is not None and len(selected) != len(ids):
        raise ValueError('Some explicitly selected subjects have no usable facts.')
    if not selected:
        raise ValueError('No usable patient facts after concept cleaning.')
    ids = [sid for sid, _ in selected]
    prescriptions = load_prescriptions(inputs['prescriptions'], ids)
    notes = load_notes([inputs['radiology'], inputs['discharge']], ids)
    out = new_output(args.out)
    counts = {'future_medications_excluded': 0, 'future_notes_excluded': 0}
    for sid, facts in selected:
        tq = max(f.arrival_time for f in facts) + 1.0
        cutoff = max(f.event_date for f in facts)
        meds = [m for m in prescriptions.get(sid, []) if m['start'] <= cutoff]
        ns = [n for n in notes.get(sid, []) if n['charttime'][:10] <= cutoff]
        counts['future_medications_excluded'] += len(prescriptions.get(sid, [])) - len(meds)
        counts['future_notes_excluded'] += len(notes.get(sid, [])) - len(ns)
        atoms, sections = assemble(sid, facts, tq, {sid: meds}, {sid: ns}, first[sid])
        write_json(out / f'patient_{sid}.record.json', {
            'patient_id': sid, 'record_cutoff': cutoff, 'first_admission': first[sid].isoformat(),
            'facts': [asdict(f) for f in facts], 'atoms': atoms,
        })
        (out / f'patient_{sid}.md').write_text(render_md(sid, cutoff, sections))
        (out / f'patient_{sid}.raw.txt').write_text(render_raw(sid, facts, {sid: meds}, {sid: ns}, cutoff))
        write_json(out / f'patient_{sid}.reviewer1.template.json', template(sid, atoms, cutoff))
    manifest = {
        'schema_version': 1, 'source': {'mimic_iv': '3.1', 'mimic_iv_note': '2.2'},
        'parameters': {'n': args.n, 'pool': args.pool, 'min_visits': args.min_visits, 'selection': 'explicit' if explicit is not None else 'lowest qualifying subject IDs'},
        'subject_ids': ids, 'n_patients': len(ids),
        'n_admissions': int(admissions[admissions.subject_id.isin(ids)].hadm_id.nunique()),
        'n_lab_rows': int(labs[labs.subject_id.isin(ids)].shape[0]),
        'n_lab_concepts': int(labs[labs.subject_id.isin(ids)].itemid.nunique()),
        'inputs': {name: {'path': str(p.resolve()), 'bytes': p.stat().st_size} for name, p in inputs.items()},
        'cleaning': {**scan, **counts, 'notes_max_words': 260, 'atoms_max_medications': 60, 'atoms_max_notes': 8},
    }
    write_json(out / 'manifest.json', manifest)
    print(f'Prepared {len(ids)} patients. Private records and manifest: {out}')
