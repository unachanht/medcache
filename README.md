# MedCache

## Efficient and Temporally Valid Memory for Longitudinal Clinical Agents

**Hei Ting (Una) Chan\*, Chenwei Wu\*, Xueshen Liu, Boyuan Zheng, Liyue Shen, Jiasi Chen, Z. Morley Mao**

University of Michigan, Ann Arbor

\*Equal contribution

**Paper:** to appear at AAAI-27. Extended version with appendix: [arXiv:2608.29528](https://arxiv.org/abs/2608.29528)

MedCache is a hybrid memory framework for clinical agents that reason over patient histories spanning multiple visits and specialties. It maintains a temporally valid patient state, organizes evidence into overlapping specialty memories, routes queries to the relevant evidence owners, and adaptively invokes a single reader or coordinated specialists.

This repository releases the **LEMMA-Bench construction and record-cleaning code**, alongside the MedCache memory and reasoning package. Start with the [MIMIC data-access and construction guide](docs/LEMMA_BENCH.md). Patient records and patient-derived annotations are not included.

## Overview

Longitudinal clinical reasoning requires more than retrieving a relevant fact: an agent must determine whether that fact is still valid, recover evidence across time, and reconcile constraints from different specialties.

The paper studies four memory design choices: **curation, organization, retrieval, and memory-augmented reasoning**. Its central findings are:

- **Temporal validity matters.** Retaining more history can expose agents to outdated or superseded evidence.
- **Specialty memories need overlap.** Focused views reduce context, but exclusive partitions can hide shared evidence.
- **Memory access and agent activation are separate decisions.** One reader can integrate evidence from several memories; coordinated specialists are useful when distinct clinical constraints must be reconciled.

MedCache implements these principles in two stages:

```mermaid
flowchart LR
    A[Longitudinal patient record] --> B[Temporal memory curation]
    B --> C[Overlapping specialty memories]
    Q[Clinical query] --> R[Learned owner router]
    C --> R
    R --> E[Routed evidence]
    E --> S[Single reader]
    E --> M[Specialist assessments and coordination]
    S --> V[Answer verification]
    M --> V
```

1. **Memory construction and updates:** normalize clinical facts, track temporal validity, retain clinically relevant trajectories, and organize evidence into overlapping specialty views with shared source identifiers.
2. **Query-time execution:** select evidence owners, assemble deduplicated evidence, and choose the appropriate reasoning path. Stable guideline prefixes support reuse through prefix caching. In the paper, verification checks the generated answer and records agreement or a review flag without rewriting it. In this release the verification utilities are in [`system/pipeline/verifier.py`](system/pipeline/verifier.py); the evaluation drivers score the reader or coordinator answer directly and do not run a post-answer verification pass.

## LEMMA-Bench

The paper introduces **LEMMA-Bench: Longitudinal EHR Memory for Medical Agents Benchmark**, constructed from de-identified MIMIC-IV v3.1 records.

| Property | Size |
| --- | ---: |
| Patients | 91 |
| Admissions | 1,152 |
| Average record span | 5.8 years |
| Laboratory measurements | 193,394 |
| Laboratory concepts | 381 |
| Specialties | 10 |
| Final multiple-choice questions | 188 |

The final questions cover **long-context evidence retrieval** (82), **cross-time evidence aggregation** (46), and **cross-specialty clinical reasoning** (60). Questions are linked to the record entries needed to answer them. The released construction code provides the original authoring prompts and structural, grounding, and record-necessity filters; human review is a separate step and is not inferred from an automated pass.

## Reproduce LEMMA-Bench construction

**The patient records are extracted from MIMIC-IV 3.1 and MIMIC-IV-Note 2.2. They are not released on GitHub.** We release the code to select the cohort, clean the source records, assemble evidence atoms, generate candidate questions, and filter them locally.

First obtain credentialed access, complete the required training, and sign the respective data use agreements on [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/2.2/). Download these source tables through PhysioNet:

- **MIMIC-IV 3.1 `hosp/`:** admissions, lab item definitions, lab events, and prescriptions.
- **MIMIC-IV-Note 2.2 `note/`:** radiology and discharge notes.

With Python 3.10+ and the downloaded CSV or CSV.gz files, run from this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lemma.txt

export MIMIC_DATA=/secure/path/mimiciv/3.1/hosp
export MIMIC_NOTE_DATA=/secure/path/mimic-iv-note/2.2/note

python -m lemma_bench prepare --n 100 --pool 160 --min-visits 8
```

This selects patients with at least eight admissions and writes cleaned records, evidence atoms, authoring templates, and a construction manifest under `outputs/lemma/records/`. That directory and all generated patient artifacts are excluded from Git. Record preparation requires no model server.

With an authorized local model endpoint serving the paper backbone as `qwen36`:

```bash
python -m lemma_bench generate --base-url http://localhost:8000/v1 --model qwen36
python -m lemma_bench verify --base-url http://localhost:8000/v1 --model qwen36
python -m lemma_bench validate
```

See the [full construction guide](docs/LEMMA_BENCH.md) for exact filenames, extraction rules, output schemas, review steps, and using an authorized frozen annotation bundle. See [code provenance](docs/LEMMA_PROVENANCE.md) for how the construction code maps to the original research scripts and what was changed for portability.

**Rebuilding candidates does not guarantee the exact 188 questions.** Exact-question reproduction requires the frozen patient-derived benchmark and its associated atoms through authorized access. The public code validates those artifacts locally; it does not redistribute them. The paper-system evaluation entry points are included under `system/` and `experiments/`; see the [paper-system setup guide](docs/PAPER_SYSTEM.md).

## Results reported in the paper

On LEMMA-Bench with **Qwen 3.6-35B-A3B**, MedCache achieves **93.6% overall accuracy** using **8.7k input tokens per query**. Compared with ClinicalAgents, this is a numerical improvement of **2.1 percentage points** with **3.6× fewer input tokens**.

| System | Overall accuracy | Mean input tokens / query |
| --- | ---: | ---: |
| Long-Context | 70.5% | 29.7k |
| RAG | 48.9% | 14.5k |
| Zep | 73.1% | 3.9k |
| MemGPT | 61.1% | 4.1k |
| Mem0 | 38.1% | 1.6k |
| MDAgents | 86.2% | 23.9k |
| Med-SRAF | 78.7% | 8.8k |
| ClinicalAgents | 91.5% | 31.5k |
| **MedCache** | **93.6%** | **8.7k** |

Baseline values are from Table 1; MedCache values are from the main results and Table 7. Input tokens for multi-agent systems are summed across agents. The paper describes MemGPT, Zep, and Mem0 as policy-level implementations behind a common interface.

Additional findings:

- **Cross-backbone evaluation:** on Mistral-24B, MedCache matches all-active-memory accuracy at 92.0% while reducing mean input tokens from 10.7k to 8.4k (Table 7).
- **Serving efficiency:** with 24 guideline modules, median time to first token is 0.165 seconds for MedCache versus 0.716 seconds for centralized execution, a 4.34× advantage in the evaluated setting (Table 6).
- **External evaluation:** on eICU-CRD, MedCache achieves 85.6% overall accuracy while reading 27.5% of patient memory. On EHRNoteQA and LongHealth, it is more robust to added distractors, although full context performs better on the clean note datasets.

These are manuscript results, not results generated from this checkout. The separate fixed-seed component ablation reports 92.0% for full MedCache (Table 5); the three-seed gate evaluation reports 91.9% ± 0.7 percentage points.

## Run the paper system

The default method is **Ours** (MedCache). The paper implementation includes temporal curation, overlapping specialty memories, learned owner routing, single-reader and coordinated-specialist execution, and experiment recipes.

```bash
python -m pip install -r requirements.txt
bash experiments/00_validate.sh
```

Model evaluation additionally requires the authorized MIMIC inputs, the frozen benchmark and matching annotations, a configured model server, and a GPU for gate embeddings. Follow the [paper-system setup guide](docs/PAPER_SYSTEM.md), then run:

```bash
bash experiments/prepare_local_data.sh
bash experiments/01_main_results.sh
```

`01_main_results.sh` evaluates **Ours** by default. Set `MEDCACHE_ONLY_SYS=all` to include the implemented main-table comparison systems. The separate [experiment recipes](experiments/README.md) cover ablations, multi-agent comparisons, external validation, serving measurements, and cross-backbone evaluation. Generated results remain local under the ignored `experiment_data/` directory.

## Repository contents

| Path | Purpose |
| --- | --- |
| [`system/pipeline/`](system/pipeline/) | Paper memory curation, specialty ownership, routing, evidence assembly, readers, coordination support, and verification |
| [`system/scripts/`](system/scripts/) | Paper evaluation drivers and comparison methods |
| [`system/clinical_facts.py`](system/clinical_facts.py) | Shared clinical fact schema |
| [`system/configs/`](system/configs/) | Model and experiment configurations |
| [`system/data/guideline_modules/`](system/data/guideline_modules/) | Patient-independent, hash-verified guideline modules |
| [`experiments/`](experiments/) | Shell recipes for paper experiments |
| [`lemma_bench/`](lemma_bench/) | MIMIC cohort extraction, record cleaning, question construction, and validation |
| [`docs/LEMMA_BENCH.md`](docs/LEMMA_BENCH.md) | Credentialed data access and construction instructions |
| [`docs/LEMMA_PROVENANCE.md`](docs/LEMMA_PROVENANCE.md) | Construction-code provenance and portability changes |
| [`docs/PAPER_SYSTEM.md`](docs/PAPER_SYSTEM.md) | Paper-system setup, source provenance, and reproduction limits |
| [`tests/`](tests/) | Checks using invented records; no patient data |

## License

The code and the hand-authored guideline modules in this repository are released under the [MIT License](LICENSE). The license does not cover MIMIC-IV, eICU-CRD, or any other patient-derived data, which are not distributed here and remain subject to their own data use agreements.

## Citation

If you use this work, please cite the paper:

```bibtex
@inproceedings{chan2027medcache,
  title     = {{MedCache}: Efficient and Temporally Valid Memory for Longitudinal Clinical Agents},
  author    = {Chan, Hei Ting (Una) and Wu, Chenwei and Liu, Xueshen and
               Zheng, Boyuan and Shen, Liyue and Chen, Jiasi and Mao, Z. Morley},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  note      = {Extended version: arXiv:2608.29528}
}
```
