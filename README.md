<div align="center">

<h1>MedCache</h1>

<em>Efficient and Temporally Valid Memory for Longitudinal Clinical Agents</em>

<p>
<a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue"></a>
<a href="https://arxiv.org/abs/2608.29528"><img alt="arXiv 2608.29528" src="https://img.shields.io/badge/arXiv-2608.29528-b31b1b"></a>
<img alt="AAAI 2027" src="https://img.shields.io/badge/AAAI-2027-1f6feb">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

<p>
Hei Ting (Una) Chan*, Chenwei Wu*, Xueshen Liu, Boyuan Zheng, Liyue Shen, Jiasi Chen, Z. Morley Mao<br>
University of Michigan, Ann Arbor &nbsp;·&nbsp; *Equal contribution
</p>

</div>

MedCache is a hybrid memory framework for clinical agents that reason over patient histories spanning many visits and specialties. It keeps a temporally valid patient state, organizes evidence into overlapping specialty memories, routes each query to the memories that own the evidence, and calls either one reader or several coordinated specialists depending on the question.

This repository contains the MedCache paper system and the code that builds **LEMMA-Bench** from MIMIC-IV. Patient records and patient-derived annotations are not included.

## MedCache at a Glance

<div align="center">
<img src="assets/accuracy_context.png" width="520" alt="Accuracy versus context efficiency on LEMMA-Bench for MedCache and eight baselines">
<br>
<b>On LEMMA-Bench, the paper reports 93.6% accuracy at 8.7k input tokens per query for MedCache, against 91.5% at 31.5k for the strongest baseline.</b>
</div>

<br>

These are results reported in the paper with Qwen 3.6-35B-A3B, not results generated from this checkout. The paper also reports a fixed-seed rerun at 92.0% and a three-seed mean of 91.9% ± 0.7 points.

## How It Works

<div align="center">
<img src="assets/overview.png" width="100%" alt="MedCache overview: memory curation and organization, then routed memory access and reasoning">
</div>

- **Temporal memory curation.** Structured and free-text EHR entries become clinical facts with validity intervals. A new measurement supersedes the previous value of the same concept, so stale evidence stays out of the answering context.
- **Overlapping specialty memories.** A concept-to-specialty registry places each valid fact in one or more of ten specialty memories. Shared facts keep one identifier, so combined memories deduplicate cleanly.
- **Routed memory access.** A learned owner gate picks the specialty memories that hold the evidence for a query. Each specialist reads a stable guideline prefix, which the server can cache, followed by the routed patient evidence.
- **Adaptive reasoning.** The gate scores every specialty from the question text. When one specialty is needed, a single reader answers over the routed union; when more than one is needed, several specialists and a coordinator are activated.

The verification utilities are in [`system/pipeline/verifier.py`](system/pipeline/verifier.py). The evaluation drivers in this release score the reader or coordinator answer directly and do not run a post-answer verification pass.

## LEMMA-Bench

LEMMA-Bench (Longitudinal EHR Memory for Medical Agents Benchmark) is built from de-identified MIMIC-IV v3.1 records and tests long-context evidence retrieval, cross-time aggregation, and cross-specialty reasoning.

| Patients | Admissions | Avg. record span | Lab measurements | Specialties | Questions |
| ---: | ---: | ---: | ---: | ---: | --- |
| 91 | 1,152 | 5.8 years | 193,394 | 10 | 188 (82 retrieval, 46 cross-time, 60 cross-specialty) |

## Requirements

- Python 3.10+
- Credentialed PhysioNet access to [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) and [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/)
- For the paper experiments: an OpenAI-compatible vLLM server with prefix caching that serves Qwen 3.6-35B-A3B, and a GPU for the gate embeddings
- For the exact 188 paper questions: the frozen benchmark bundle, which is patient-derived and shared only through authorized access

## Installation

```bash
git clone https://github.com/unachanht/medcache.git
cd medcache
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # full paper system
# pip install -r requirements-lemma.txt  # benchmark construction only
```

vLLM is installed separately on the serving host, because its version must match the CUDA and PyTorch stack.

## Usage

### Build LEMMA-Bench

```bash
export MIMIC_DATA=/secure/path/mimiciv/3.1/hosp
export MIMIC_NOTE_DATA=/secure/path/mimic-iv-note/2.2/note

python -m lemma_bench prepare --n 100 --pool 160 --min-visits 8
python -m lemma_bench generate --base-url http://localhost:8000/v1 --model qwen36
python -m lemma_bench verify --base-url http://localhost:8000/v1 --model qwen36
python -m lemma_bench validate
```

`prepare` needs no model server. Everything is written under `outputs/lemma/`, which Git ignores. Rebuilding produces new candidate questions, not the exact 188 from the paper, and human review is a separate step. See the [construction guide](docs/LEMMA_BENCH.md).

### Run the Paper System

```bash
cp .env.example .env                      # set dataset paths and model options
bash experiments/prepare_local_data.sh    # link the authorized annotation bundle
bash experiments/01_main_results.sh       # MedCache ("Ours") on the frozen benchmark
```

Set `MEDCACHE_ONLY_SYS=all` to add the main-table comparison systems. Ablations, multi-agent baselines, external datasets, serving measurements, and the cross-backbone run each have a script in [`experiments/`](experiments/README.md). See the [paper-system guide](docs/PAPER_SYSTEM.md) for model setup and reproduction limits.

## Testing

```bash
bash experiments/00_validate.sh
```

This runs on CPU with invented records. It checks imports, memory behavior, the construction pipeline, and guideline hashes, and it uses no patient data and no model.

## Repository Layout

| Path | Contents |
| --- | --- |
| [`system/pipeline/`](system/pipeline/) | Memory curation, specialty ownership, routing, evidence assembly, readers, coordination |
| [`system/scripts/`](system/scripts/) | Evaluation drivers and comparison methods |
| [`system/data/guideline_modules/`](system/data/guideline_modules/) | Hand-authored, hash-verified guideline modules |
| [`lemma_bench/`](lemma_bench/) | MIMIC cohort extraction, record cleaning, question construction, validation |
| [`experiments/`](experiments/) | Shell recipes for the paper experiments |
| [`docs/`](docs/) | Construction guide, paper-system guide, code provenance |

## Citation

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

## License

Code and guideline modules are released under the [MIT License](LICENSE). The license does not cover MIMIC-IV, eICU-CRD, or any other patient-derived data, which are not distributed here and remain subject to their own data use agreements.
