"""Synthetic fixtures only: never import or copy MIMIC patient records into tests."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from lemma_bench import curation
from lemma_bench.io import read_json, write_json
from lemma_bench.questions import (GUIDELINES, category, generate, guideline_texts,
                                   structural_errors, validate, verify, verify_question)
from lemma_bench.records import cohort, prepare


class FakeModel:
    """Deterministic transport substitute; no clinical correctness claims."""
    def __init__(self):
        self.calls = 0

    def chat(self, prompt, max_tokens=1500):
        if 'Author ONE' in prompt:
            self.calls += 1
            cross = 'hard multiple-choice' in prompt
            return json.dumps({'question': f'Synthetic question {self.calls}?',
                'options': ['synthetic gold', 'synthetic distractor 1', 'synthetic distractor 2', 'synthetic distractor 3'],
                'gold_index': 0, 'gold_text': 'synthetic gold', 'supporting_atom_ids': ['L001'],
                'required_specialties': ['nephrology', 'cardiology'] if cross else ['nephrology'],
                'supporting_guideline_ids': [], 'record_cutoff': '2020-01-03', 'cross_specialty': cross})
        options = [line for line in prompt.splitlines() if len(line) > 3 and line[:3] in ('A. ', 'B. ', 'C. ', 'D. ')]
        correct = next(i for i, line in enumerate(options) if line[3:] == 'synthetic gold')
        chosen = (correct + 1) % 4 if 'No patient record is available.' in prompt else correct
        return f'ANSWER: {"ABCD"[chosen]}'


class ConstructionTests(unittest.TestCase):
    def fixture(self, root):
        hosp, notes = root / 'hosp', root / 'note'
        hosp.mkdir(); notes.mkdir()
        def csv(path, data):
            pd.DataFrame(data).to_csv(path, index=False)
        csv(hosp / 'admissions.csv.gz', [
            {'subject_id': sid, 'hadm_id': sid * 10 + visit, 'admittime': f'2020-01-0{visit}', 'dischtime': f'2020-01-0{visit + 1}'}
            for sid in (1, 2) for visit in (1, 2)])
        csv(hosp / 'd_labitems.csv', [{'itemid':1, 'label':'Creatinine'}, {'itemid':2,'label':'Troponin T'}, {'itemid':3,'label':'X'}])
        # Subjects are deliberately out of order and separated across chunks.
        labs = [{'subject_id':sid,'hadm_id':sid*10+1,'itemid':item,'charttime':stamp,'valuenum':value,'valueuom':'synthetic','ref_range_lower':0,'ref_range_upper':10}
                for sid,item,stamp,value in [(1,1,'2020-01-01',1),(2,1,'2020-01-01',2),(1,1,'2020-01-03',3),(1,2,'2020-01-02',4),(1,3,'2020-01-02',5),(1,1,'not a date',7),(1,1,'2020-01-02',float('inf'))]]
        csv(hosp / 'labevents.csv.gz', labs)
        csv(hosp / 'prescriptions.csv', [{'subject_id':1,'drug':'synthetic medicine','dose_val_rx':1,'dose_unit_rx':'unit','starttime':start,'stoptime':''} for start in ('2020-01-01','2020-02-01')])
        for kind in ('radiology','discharge'):
            csv(notes / f'{kind}.csv.gz', [{'subject_id':1,'note_type':kind,'charttime':date,'text':'  synthetic   note '+('word '*300)} for date in ('2020-01-02','2020-02-01')])
        return hosp, notes

    def test_end_to_end_synthetic_construction(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            hosp, notes = self.fixture(root)
            records, candidates, verified = root/'records', root/'candidates', root/'verified'
            args = argparse.Namespace(n=1,pool=2,min_visits=2,chunksize=1,mimic_hosp=hosp,mimic_note=notes,cohort_file=None,out=records)
            prepare(args)
            record = read_json(records/'patient_1.record.json')
            self.assertEqual(record['record_cutoff'],'2020-01-03')
            self.assertEqual(len(record['facts']),3)  # one-letter concepts and invalid numeric rows removed
            creat = [f for f in record['facts'] if f['keyword']=='Creatinine']
            self.assertEqual(creat[0]['valid_end'],48)
            self.assertIsNone(creat[1]['valid_end'])
            self.assertEqual([a['id'] for a in record['atoms'] if a['kind']=='med'],['M001'])
            self.assertEqual(len([a for a in record['atoms'] if a['kind']=='note']),2)
            self.assertIn('LTRAJ',[a['id'] for a in record['atoms']])
            self.assertNotIn('nan', json.dumps(record))
            manifest = read_json(records/'manifest.json')
            self.assertEqual(manifest['cleaning']['future_notes_excluded'],2)
            self.assertEqual(manifest['cleaning']['invalid_lab_rows'],2)
            with self.assertRaises(ValueError):
                prepare(args)  # no accidental overwrite
            gen_args = argparse.Namespace(records=records,out=candidates,model='synthetic',seed=0,guidelines=GUIDELINES)
            generate(gen_args, FakeModel())
            verify_args = argparse.Namespace(candidates=candidates,out=verified,model='synthetic',seed=0,guidelines=GUIDELINES)
            verify(verify_args, FakeModel())
            result = read_json(verified/'benchmark.json')
            self.assertEqual(len(result['benchmark']),5)
            self.assertEqual(result['category_counts'],{'cross_spec':3,'retrieval':2})
            validate(argparse.Namespace(records=records,benchmark=verified/'benchmark.json',check_paper_counts=False))
            with self.assertRaises(ValueError):
                validate(argparse.Namespace(records=records,benchmark=verified/'benchmark.json',check_paper_counts=True))
            self.assertTrue((records/'.gitignore').exists())

    def test_cohort_counts_distinct_admissions(self):
        frame=pd.DataFrame({'subject_id':[2,1,1,1,3], 'hadm_id':[20,10,10,11,30], 'admittime':pd.to_datetime(['2020-01-01']*5)})
        ids,_=cohort(frame,pool=2,min_visits=2)
        self.assertEqual(ids,[1])
        with self.assertRaises(ValueError):
            cohort(frame,min_visits=3)
        with self.assertRaises(ValueError):
            cohort(frame,min_visits=2,subject_ids=[2])

    def test_structural_and_temporal_validation(self):
        atoms={'L001':{'text':'Lab — Creatinine: 1','time':'2020-01-01','kind':'lab'},
               'L002':{'text':'Lab — Creatinine: 2','time':'2020-01-03','kind':'lab'},
               'LTRAJ':{'text':'creatinine trajectory: 1@2020-01-01; 2@2020-01-03','time':None,'kind':'lab_traj'}}
        q={'question':'Synthetic?','options':['synthetic gold','b','c','d'],'gold_index':0,'gold_text':'synthetic gold',
           'required_specialties':['nephrology'],'supporting_atom_ids':['L001','L002'],'record_cutoff':'2020-01-03','cross_specialty':False}
        self.assertFalse(structural_errors(q,atoms))
        self.assertEqual(category(q,atoms),'cross_time')
        self.assertEqual(category(dict(q,cross_specialty=True),atoms),'cross_spec')
        self.assertIn('missing_or_unknown_citation',structural_errors(dict(q,supporting_atom_ids=['L001','unknown']),atoms))
        self.assertIn('evidence_after_cutoff',structural_errors(dict(q,record_cutoff='2020-01-01'),atoms))
        self.assertIn('evidence_after_cutoff',structural_errors(dict(q,supporting_atom_ids=['LTRAJ'],record_cutoff='2020-01-01'),atoms))
        self.assertIn('invalid_gold_or_duplicate_options',structural_errors(dict(q,gold_index=True),atoms))
        self.assertIn('cross_specialty_needs_two_owners',structural_errors(dict(q,cross_specialty=True,required_specialties=['nephrology','nephrology']),atoms))
        class NoParse:
            def chat(self,*args,**kwargs): return 'No answer'
        self.assertEqual(verify_question(1,q,atoms,NoParse(),{})[0],'unparseable')
        first=verify_question(1,q,atoms,FakeModel(),{},seed=9)
        second=verify_question(1,q,atoms,FakeModel(),{},seed=9)
        self.assertEqual(first,second)
        self.assertEqual(first[0],'kept')
        class AlwaysCorrect(FakeModel):
            def chat(self, prompt, **kwargs):
                return super().chat(prompt.replace('No patient record is available.', 'Available evidence.'), **kwargs)
        class AlwaysWrong(FakeModel):
            def chat(self, prompt, **kwargs):
                return super().chat('No patient record is available.\n' + prompt, **kwargs)
        class NoRecordParseFailure(FakeModel):
            def chat(self, prompt, **kwargs):
                return 'No answer' if 'No patient record is available.' in prompt else super().chat(prompt, **kwargs)
        self.assertEqual(verify_question(1,q,atoms,AlwaysCorrect(),{})[0],'guessable')
        self.assertEqual(verify_question(1,q,atoms,AlwaysWrong(),{})[0],'ungrounded')
        self.assertEqual(verify_question(1,q,atoms,NoRecordParseFailure(),{})[0],'unparseable')

    def test_guideline_integrity_and_ten_specialties(self):
        self.assertEqual(len(curation.SPECIALTIES),10)
        self.assertEqual(len(guideline_texts()),10)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_json(root/'manifest.json',read_json(GUIDELINES/'manifest.json'))
            for path in GUIDELINES.glob('*.txt'):
                (root/path.name).write_bytes(path.read_bytes())
            with (root/'nephrology_full.txt').open('a') as stream:
                stream.write('changed')
            with self.assertRaises(ValueError):
                guideline_texts(root)


if __name__=='__main__':
    unittest.main()
