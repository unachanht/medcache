# LEMMA-Bench construction code provenance

The public code was extracted and adapted from the authors' internal research repository. No patient records, cached cohorts, completed annotations, generated questions, or experiment outputs were copied.

| Released component | Original source | Adaptation |
| --- | --- | --- |
| `lemma_bench/facts.py` | `medmem_loader.py: Fact` | Keep the common field contract; describe MIMIC times in hours |
| `lemma_bench/records.py` | `mimic_loader.py: labitems`, `mimic_longhorizon.py: longhorizon_cohort`, `scripts/annotate_prepare.py: load_prescriptions`, `pipeline/real_notes.py: load_notes` | Configurable input paths; CSV/gzip support; full chunked scans; input validation; no private caches |
| `lemma_bench/assembly.py` | `mimic_longhorizon.py: subject_facts`, `experiments/_evidence_extractor.py: _fval, _matches`, `scripts/annotate_prepare.py: assemble, render_md, render_raw, template` | Local imports; stable lab timestamp ordering; reuse the original fact/atom format and authoring limits |
| `lemma_bench/curation.py` | `pipeline/specialist_memory.py` | Freeze the construction validity policy and ten-specialty ownership registry independently of the answer-method presets |
| `lemma_bench/prompts.py` | `scripts/build_mcq.py: FULL, GVER, normalize, atom_block, cross_prompt, retr_prompt` | Port the authoring prompts, module mapping, and option normalization |
| `lemma_bench/questions.py` | `scripts/build_mcq.py`, `scripts/verify_mcq.py`, `scripts/design_cells.py: category` | Standalone HTTP backend; original authoring sequence and filter stages; explicit failures, stable shuffling, validation and provenance |
| `lemma_bench/guidelines/` | `data/guideline_modules/specialists/*_full.txt` and selected manifest entries | Copy only the nine required patient-independent modules; preserve content bytes and hashes; make manifest paths local |

The new CLI replaces private absolute paths and the original scripts' imports of unrelated model/evaluation modules. Record preparation needs only pandas; generation and verification additionally need an available, authorized model endpoint. Nothing outside this repository is imported at runtime.

## Deliberate differences from the original scripts

- No bounded 130-million-row lab scan or early stop based on a chunk's smallest subject ID. Complete scans support unsorted input and avoid silent truncation.
- Invalid timestamps, missing medication/note text, and non-finite laboratory values are handled explicitly. Admission counts use unique admission IDs.
- Same-time laboratory readings preserve CSV order. The original pandas sort did not request a stable tie order.
- Medications starting after the record cutoff and notes charted after it are excluded before atom numbering. This can shift atom IDs relative to the original annotation bundle.
- Missing input modalities and nonempty output directories fail explicitly. There is no reuse of the original notes cache, whose key did not uniquely encode all extraction settings.
- Structural validation rejects every unknown cited ID, duplicate required specialties for cross-specialty questions, and future or undated support. The original verifier silently discarded unknown IDs if at least one valid citation remained.
- Invalid verifier output is rejected, including in the no-record pass. A parsing failure does not demonstrate that the record was necessary.
- SHA-256-derived option shuffling replaces Python's process-randomized `hash()`. The gold remains tied to the answer text.
- Generated question sets record model verification separately from any subsequent human review. Original sources include both automated construction and clinician-authoring utilities; their presence does not establish that all frozen questions were independently human-adjudicated.

For exact frozen-question work, use the original authorized benchmark **and its associated atoms**, rather than attaching its atom IDs to newly cleaned records. For a new construction, retain the local manifests and report the newly observed counts. The source data and all derived artifacts remain subject to their applicable access terms.
