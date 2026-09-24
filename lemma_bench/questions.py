"""Candidate construction and filtering adapted from build_mcq.py and verify_mcq.py."""
import collections
from datetime import date
import hashlib
import json
from pathlib import Path
import random
import re
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from . import curation
from .facts import Fact
from .io import digest, new_output, patient_files, read_json, write_json
from .prompts import FULL, cross_prompt, normalize, retr_prompt

GUIDELINES = Path(__file__).parent / 'guidelines'
CATEGORIES = ('retrieval', 'cross_time', 'cross_spec')


class Client:
    """OpenAI-compatible chat client for a user-selected, authorized endpoint."""
    def __init__(self, base_url, model, api_key='', seed=0):
        self.url = base_url.rstrip('/') + '/chat/completions'
        self.model, self.api_key, self.seed = model, api_key, seed

    def chat(self, prompt, max_tokens=1500):
        body = json.dumps({'model': self.model, 'messages': [{'role': 'user', 'content': prompt}],
                           'temperature': 0, 'seed': self.seed, 'max_tokens': max_tokens}).encode()
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        req = Request(self.url, data=body, headers=headers)
        try:
            with urlopen(req, timeout=300) as response:
                result = json.load(response)
        except (HTTPError, URLError) as exc:
            # Response bodies can contain patient prompts; do not print them.
            raise RuntimeError('Model request failed; check endpoint, model name, and local server logs.') from exc
        return result['choices'][0]['message']['content'] or ''


def guideline_texts(root=GUIDELINES):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    texts = {}
    for specialty, name in FULL.items():
        entry = manifest[name]
        path = root / entry['module_file']
        if digest(path) != entry['sha256']:
            raise ValueError(f'Guideline hash mismatch: {name}')
        texts[specialty] = path.read_text()
    return texts


def model_json(client, prompt):
    prompt += '\nReason briefly if needed, then output the JSON object last.'
    for _ in range(3):
        raw = client.chat(prompt)
        match = re.search(r'\{.*\}', raw, re.S)
        if match:
            try:
                obj = json.loads(match.group())
            except json.JSONDecodeError:
                continue
            obj = normalize(obj)
            if obj:
                return obj
    return None


def candidate_questions(record, client, modules):
    facts = [Fact(**f) for f in record['facts']]
    tq = max(f.arrival_time for f in facts) + 1
    mem = curation.build_specialist_memories(facts, tq)
    # The original candidate builder used this five-specialty core; evaluation uses ten.
    specs = [s for s in curation.SPECIALTIES[:5] if mem[s]]
    atoms, cutoff = record['atoms'], record['record_cutoff']
    questions = []
    if len(specs) >= 2:
        for i in range(3):
            s1, s2 = specs[i % len(specs)], specs[(i + 1) % len(specs)]
            obj = model_json(client, cross_prompt(atoms, s1, s2, modules[s1][:2200], modules[s2][:2200], cutoff))
            if obj and obj.get('cross_specialty') is not False:
                obj.update(kind='cross_reasoning', cross_specialty=True)
                questions.append(obj)
    for specialty in (specs[:2] if len(specs) >= 2 else specs * 2)[:2]:
        obj = model_json(client, retr_prompt(atoms, specialty, modules[specialty][:2200], cutoff))
        if obj:
            obj.update(kind='retrieval', cross_specialty=False)
            questions.append(obj)
    return questions


def generate(args, client):
    files = patient_files(args.records)
    modules = guideline_texts(args.guidelines)
    out = new_output(args.out)
    count = 0
    for path in files:
        record = read_json(path)
        qs = candidate_questions(record, client, modules)
        count += len(qs)
        write_json(out / f"patient_{record['patient_id']}.generated.json", {
            'patient_id': record['patient_id'], 'record_cutoff': record['record_cutoff'],
            'atoms': record['atoms'], 'mcqs': qs,
        })
    write_json(out / 'manifest.json', {'n_patients': len(files), 'n_candidates': count,
                                      'model': args.model, 'seed': args.seed,
                                      'guideline_manifest_sha256': digest(Path(args.guidelines) / 'manifest.json'),
                                      'record_sha256': {p.name: digest(p) for p in files}})
    print(f'Generated {count} candidate questions across {len(files)} patients: {out}')


def category(question, atoms):
    """The original evidence-based three-way split from scripts/design_cells.py."""
    if question.get('cross_specialty'):
        return 'cross_spec'
    by_concept = collections.defaultdict(set)
    for aid in question.get('supporting_atom_ids', []):
        atom = atoms[aid]
        match = re.search(r'—\s*([^:]+?)\s*:', atom['text'])
        concept = match.group(1).strip().lower() if match else atom['text'][:40].lower()
        by_concept[concept].add(atom.get('time'))
    return 'cross_time' if any(len(times) >= 2 for times in by_concept.values()) else 'retrieval'


def structural_errors(question, atoms):
    """Reject malformed options, missing citations, and evidence after the cutoff."""
    errors = []
    opts, gold = question.get('options'), question.get('gold_index')
    if not isinstance(question.get('question'), str) or not question['question'].strip():
        errors.append('missing_question')
    if not isinstance(opts, list) or len(opts) != 4 or not all(isinstance(o, str) and o.strip() for o in opts):
        errors.append('invalid_options')
    elif len(set(opts)) != 4 or type(gold) is not int or gold not in range(4) or question.get('gold_text') != opts[gold]:
        errors.append('invalid_gold_or_duplicate_options')
    cited = question.get('supporting_atom_ids')
    if not isinstance(cited, list) or not cited or not all(isinstance(a, str) and a in atoms for a in cited):
        errors.append('missing_or_unknown_citation')
    reqs = question.get('required_specialties')
    if not isinstance(reqs, list) or not reqs or not all(isinstance(s, str) and s in FULL for s in reqs):
        errors.append('invalid_specialties')
    elif question.get('cross_specialty') and len(set(reqs)) < 2:
        errors.append('cross_specialty_needs_two_owners')
    if type(question.get('cross_specialty')) is not bool:
        errors.append('invalid_cross_specialty_flag')
    try:
        cutoff = date.fromisoformat(question['record_cutoff'])
    except (ValueError, TypeError, KeyError):
        errors.append('invalid_cutoff')
        return errors
    if isinstance(cited, list):
        for aid in cited:
            if not isinstance(aid, str) or aid not in atoms:
                continue
            atom = atoms[aid]
            dates = [atom['time']] if atom.get('time') else []
            if atom.get('kind') == 'lab_traj':
                dates.extend(re.findall(r'@(\d{4}-\d{2}-\d{2})', atom['text']))
            if not dates:
                errors.append('undated_evidence')
            for stamp in dates:
                try:
                    if date.fromisoformat(stamp[:10]) > cutoff:
                        errors.append('evidence_after_cutoff')
                except (ValueError, TypeError):
                    errors.append('invalid_evidence_date')
    return sorted(set(errors))


def ask(client, context, question, options):
    body = context + '\nQuestion: ' + question + '\n' + '\n'.join(
        f'{"ABCD"[i]}. {option}' for i, option in enumerate(options))
    raw = client.chat(body + "\nReason step by step, then end with 'ANSWER: <A|B|C|D>'.", max_tokens=900)
    matches = re.findall(r'ANSWER\s*:\s*([ABCD])\b', raw, re.I)
    return 'ABCD'.index(matches[-1].upper()) if matches else None


def question_id(sid, question):
    return hashlib.sha256(f'{sid}\n{question}'.encode()).hexdigest()[:20]


def verify_question(sid, question, atoms, client, modules, seed=0):
    errors = structural_errors(question, atoms)
    if errors:
        return 'structural', None, errors
    qid = question_id(sid, question['question'])
    options = question['options'][:]
    rng = random.Random(int(hashlib.sha256(f'{seed}:{qid}'.encode()).hexdigest(), 16))
    rng.shuffle(options)
    gold = options.index(question['gold_text'])
    evidence = 'Cited patient evidence:\n' + '\n'.join('- ' + atoms[a]['text'] for a in question['supporting_atom_ids'])
    if question['cross_specialty']:
        evidence += '\n\nGuideline knowledge:\n' + '\n\n'.join(modules[s] for s in question['required_specialties'][:2])
    grounded = ask(client, evidence, question['question'], options)
    if grounded is None:
        return 'unparseable', None, ['grounded_answer_missing']
    if grounded != gold:
        return 'ungrounded', None, []
    without_record = ask(client, 'No patient record is available.', question['question'], options)
    if without_record is None:
        return 'unparseable', None, ['no_record_answer_missing']
    if without_record == gold:
        return 'guessable', None, []
    item = {key: question.get(key) for key in ('kind', 'question', 'gold_text', 'required_specialties',
            'supporting_atom_ids', 'supporting_guideline_ids', 'record_cutoff', 'cross_specialty')}
    item.update(qid=qid, patient_id=sid, options=options, gold_index=gold,
                category=category(question, atoms), review_status='model_verified')
    return 'kept', item, []


def verify(args, client):
    files = patient_files(args.candidates, 'generated')
    modules = guideline_texts(args.guidelines)
    out = new_output(args.out)
    counts, bench, report, seen = collections.Counter(), [], [], set()
    for path in files:
        record = read_json(path)
        atoms = {a['id']: a for a in record['atoms']}
        for original in record.get('mcqs', []):
            if not isinstance(original, dict):
                counts['n_generated'] += 1
                counts['structural'] += 1
                report.append({'verdict': 'structural', 'errors': ['question_must_be_object']})
                continue
            q = dict(original)
            q.setdefault('record_cutoff', record['record_cutoff'])
            counts['n_generated'] += 1
            qid = question_id(record['patient_id'], q.get('question', ''))
            if qid in seen:
                verdict, item, errors = 'duplicate', None, ['duplicate_question']
            else:
                seen.add(qid)
                verdict, item, errors = verify_question(record['patient_id'], q, atoms, client, modules, args.seed)
            counts[verdict] += 1
            report.append({'qid': qid, 'verdict': verdict, 'errors': errors})
            if item:
                bench.append(item)
    bench.sort(key=lambda m: (m['patient_id'], m['question']))
    write_json(out / 'benchmark.json', {'schema_version': 1, 'benchmark': bench,
        'n_patients': len({m['patient_id'] for m in bench}), 'report': dict(counts),
        'category_counts': dict(collections.Counter(m['category'] for m in bench)),
        'provenance': {'model': args.model, 'seed': args.seed,
            'guideline_manifest_sha256': digest(Path(args.guidelines) / 'manifest.json'),
            'candidate_sha256': {p.name: digest(p) for p in files}, 'review_status': 'model_verified_not_human_adjudicated'}})
    write_json(out / 'verification_report.json', report)
    print(f"Retained {len(bench)} of {counts['n_generated']} candidate questions: {out}")


def validate(args):
    records = {}
    for path in patient_files(args.records, getattr(args, "record_format", "record")):
        record = read_json(path)
        records[record['patient_id']] = {a['id']: a for a in record['atoms']}
    bench = read_json(args.benchmark)['benchmark']
    if not bench:
        raise ValueError('Benchmark is empty.')
    counts, errors, seen = collections.Counter(), [], set()
    for i, question in enumerate(bench):
        sid = question.get('patient_id')
        if sid not in records:
            errors.append((i, ['missing_patient_record']))
            continue
        found = structural_errors(question, records[sid])
        identity = question_id(sid, question.get('question', ''))
        if identity in seen:
            found.append('duplicate_question')
        seen.add(identity)
        if found:
            errors.append((i, found))
        else:
            label = category(question, records[sid])
            counts[label] += 1
            if question.get('category', label) != label:
                errors.append((i, ['category_mismatch']))
    summary = {'questions': len(bench), 'patients': len({q['patient_id'] for q in bench}),
               'category_counts': dict(counts), 'invalid_items': len(errors)}
    print(json.dumps(summary, indent=2))
    if errors:
        raise ValueError(f'Benchmark validation failed: {len(errors)} items. First errors (indices only): {errors[:5]}')
    if args.check_paper_counts and (len(bench) != 188 or summary['patients'] != 91 or dict(counts) != {'retrieval':82, 'cross_time':46, 'cross_spec':60}):
        raise ValueError('Counts differ from the frozen paper benchmark. A new generation run is a reconstructed benchmark.')
