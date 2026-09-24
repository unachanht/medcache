"""Paper memory and execution checks using invented facts and no model calls."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / 'system', ROOT / 'system/experiments', ROOT / 'system/scripts'):
    sys.path.insert(0, str(directory))

from clinical_facts import make_fact
from pipeline import specialist_memory as SM
from pipeline.guideline_registry import GuidelineRegistry
from scripts.main_table_gated import answer_sys
from scripts.smoke_mimic_pipeline import RecordingBackend


class PaperSystemTests(unittest.TestCase):
    def test_validity_overlap_and_future_cutoff(self):
        facts = [
            make_fact('old', 'Lab — sodium: 130', 'sodium', 'lab', 1),
            make_fact('new', 'Lab — sodium: 140', 'sodium', 'lab', 2),
            make_fact('shared', 'Lab — potassium: 4', 'potassium', 'lab', 2),
            make_fact('expired', 'Medication — ibuprofen', 'ibuprofen', 'medication', 1, valid_end=3),
            make_fact('future', 'Lab — troponin: 99', 'troponin', 'lab', 9),
        ]
        with patch.dict(os.environ, {'MEDCACHE_VALIDITY_K': '1', 'MEDCACHE_RAW_PARTITIONS': '0'}):
            memories = SM.build_specialist_memories(facts, 3)
        all_ids = {f.id for group in memories.values() for f in group}
        self.assertEqual(all_ids, {'new', 'shared'})
        self.assertIn('shared', {f.id for f in memories['nephrology']})
        self.assertIn('shared', {f.id for f in memories['cardiology']})
        self.assertNotIn('cardiology', SM.route([facts[-1]], 3))

    def test_local_gate_union_and_coordinated_path(self):
        shared = make_fact('shared', 'Lab — potassium: 4', 'potassium', 'lab', 1)
        renal = make_fact('renal', 'Lab — creatinine: 2', 'creatinine', 'lab', 1)
        cardiac = make_fact('cardiac', 'Lab — troponin: 0.1', 'troponin', 'lab', 1)
        patient = {'ext': [shared, renal, cardiac], 'curated': [shared, renal, cardiac],
                   'mems': {'nephrology': [shared, renal], 'cardiology': [shared, cardiac]},
                   'active': {'nephrology', 'cardiology'},
                   'mod': {'nephrology': 'renal guideline', 'cardiology': 'cardiac guideline'}}
        question = {'stem': 'Which observation is current?', 'options': ['A', 'B', 'C', 'D'],
                    'specialty': 'nephrology', 'gate_owner': 'cardiology', 'kind': 'local'}
        backend = RecordingBackend()
        prompts = []
        original = backend.client.chat
        def capture(system, user, **kwargs):
            prompts.append(user)
            return original(system, user, **kwargs)
        backend.client.chat = capture
        pred, cost = answer_sys(backend, 'Ours', patient, question, backend.ntok)
        self.assertEqual(pred, 0)
        self.assertEqual(cost['calls'], 1)
        self.assertEqual(prompts[0].count('potassium: 4'), 1)
        self.assertIn('troponin: 0.1', prompts[0])
        question['kind'] = 'cross'
        backend = RecordingBackend()
        pred, cost = answer_sys(backend, 'Ours', patient, question, backend.ntok)
        self.assertEqual(pred, 0)
        self.assertEqual(cost['calls'], 3)
        self.assertEqual([c['stage'] for c in backend.client.calls],
                         ['specialist_assessment', 'specialist_assessment', 'coordinator'])

    def test_all_guideline_hashes(self):
        manifest = ROOT / 'system/data/guideline_modules/manifest.json'
        modules = [name for name in json.loads(manifest.read_text()) if not name.startswith("_")]
        registry = GuidelineRegistry(modules)
        self.assertTrue(all(registry.module_text(name) for name in modules))


if __name__ == '__main__':
    unittest.main()
