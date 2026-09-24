# Constructing LEMMA-Bench from MIMIC

This repository releases the **record extraction, cleaning, evidence assembly, question construction, and filtering code** from `medcache-org` as the independent `lemma_bench` package. It runs from this repository without the original experiment repository.

**Patient records are extracted from MIMIC, not distributed with this repository.** Raw tables, extracted histories, evidence atoms, patient-linked questions, annotations, and generated model outputs remain local. The paper uses MIMIC-IV **3.1** hospital records; discharge summaries and radiology reports come from MIMIC-IV-Note **2.2**.

## 1. Obtain access and download the source tables

1. Create a PhysioNet account, obtain credentialed access, and complete the required **CITI Data or Specimens Only Research** training.
2. Sign the data use agreement for [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) and separately for [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/).
3. Once approved, use the authenticated download instructions in each project's **Files** section. Download the following tables to your authorized local storage. Keep the pinned versions for reproduction.

| Source | Tables used |
| --- | --- |
| MIMIC-IV 3.1, `hosp/` | `admissions.csv.gz`, `d_labitems.csv.gz`, `labevents.csv.gz`, `prescriptions.csv.gz` |
| MIMIC-IV-Note 2.2, `note/` | `radiology.csv.gz`, `discharge.csv.gz` |

Uncompressed `.csv` files are also accepted. The ICU module is not required for this construction pipeline. Both note tables are required so that a missing modality cannot silently produce an incomplete benchmark.

Do not upload MIMIC-derived artifacts to GitHub. PhysioNet specifies that derived datasets should be shared under the source data's agreement through its controlled-access process. See the [MIMIC derived-data guidance](https://physionet.org/content/mimiciv/3.1/). Cleaning and de-identification do not make these records public-release artifacts.

## 2. Install and configure

Use Python 3.10 or newer. From this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lemma.txt

export MIMIC_DATA=/secure/path/mimiciv/3.1/hosp
export MIMIC_NOTE_DATA=/secure/path/mimic-iv-note/2.2/note
```

These variables point to the table directories, not the parent dataset directories. No credentials are stored by this code, and it does not download patient records automatically.

## 3. Select the cohort and clean the records

```bash
python -m lemma_bench prepare \
  --n 100 --pool 160 --min-visits 8 \
  --out outputs/lemma/records
```

The original candidate builder selects the lowest 160 qualifying subject IDs with at least eight distinct hospital admissions, then takes the first 100 subjects with usable laboratory facts. **Visits here mean distinct `hadm_id` values.** The paper's final 91 patients are the subset contributing at least one retained question, not a separate initial sampling target.

The release performs the following steps:

- Read admissions, remove invalid identifiers/times and duplicate admission rows, and establish each patient's first admission.
- Scan laboratory rows in chunks, retain the candidate subjects, and drop rows without an admission, numeric value, item identifier, or valid chart time. Non-finite numeric values are excluded.
- Map `itemid` to its label, skip labels shorter than three characters, and form chronological facts across admissions. A later measurement of the same item closes the preceding fact's validity interval. Times are measured in hours since the first admission.
- Build the original construction view: the latest value of each laboratory concept, up to six creatinine readings, and a compact trajectory of up to eight creatinine readings. Evidence IDs use `L001`, `L002`, etc., plus `LTRAJ`.
- Extract prescription names, doses, start dates, and stop dates; normalize missing text rather than writing `nan`. Include up to 60 prescription entries in the authoring view, preserving source order.
- Join notes by `subject_id`, normalize whitespace, and retain up to 260 words per note. The authoring view takes up to eight notes in the original radiology-then-discharge source order. It does not guarantee that both note types occur in every patient's eight-note view.
- Use the last usable laboratory date as the default record cutoff. Exclude medications starting after it and notes charted after it. The construction manifest records these exclusions.

No measurement rescaling, clinical outlier correction, or conversion of MIMIC's shifted dates is performed. Prescription entries describe recorded orders, not verified administrations. Event-date cutoffs reproduce the record-based setting; this is not a simulation of real-time note availability using `storetime`.

Outputs include:

| Output | Contents |
| --- | --- |
| `patient_<id>.record.json` | Normalized lab facts, curated evidence atoms, first-admission time, and record cutoff |
| `patient_<id>.md` | Curated record for question authoring or review |
| `patient_<id>.raw.txt` | All extracted lab facts and available prescription/note excerpts, before authoring-view caps; note text is still truncated to 260 words |
| `patient_<id>.reviewer1.template.json` | Blank authoring template with evidence references |
| `manifest.json` | Local cohort IDs, extraction settings, input paths/sizes, counts, and cleaning exclusions |

All of these contain, or link to, restricted data. Default outputs live under the ignored `outputs/` directory. Each chosen output directory also receives a `.gitignore` excluding its contents. Commands reject nonempty output directories rather than mixing runs or overwriting annotations.

For an authorized fixed cohort, supply a private JSON list of subject IDs, or an object containing `subject_ids`:

```bash
python -m lemma_bench prepare \
  --cohort-file /secure/path/cohort.json \
  --out outputs/lemma/fixed-cohort-records
```

Explicit IDs replace the automatic `n`/`pool` selection; all must meet the admission threshold and have usable facts. No patient-ID list is included in the public code.

## 4. Construct candidate questions

The original authoring prompts and nine patient-independent guideline modules are included. The modules are curated summaries/paraphrases with their original version metadata and SHA-256 hashes; they are not patient records or complete clinical guideline publications.

Use a local or otherwise authorized OpenAI-compatible endpoint permitted for your data. The following assumes your endpoint already serves the paper's Qwen 3.6-35B-A3B model under the name `q36c`:

```bash
python -m lemma_bench generate \
  --records outputs/lemma/records \
  --base-url http://localhost:8011/v1 --model q36c --seed 0 \
  --out outputs/lemma/candidates
```

If the endpoint requires authentication, set `LEMMA_API_KEY`. The code sends evidence to the endpoint you specify; it does not select an external service for you.

For each patient, the original prompts attempt three cross-specialty and two single-specialty questions, with four options, a canonical gold answer, supporting atom IDs, a cutoff, and required specialties. The candidate builder uses the original five-specialty core in its original order; the included ownership registry has the ten specialties used for paper evaluation. Generation uses the original 2,200-character guideline excerpts, while grounding verification uses the relevant full modules.

Generation can return fewer than five valid candidates per patient. The manifest records input-record hashes, guideline-manifest hash, model name, seed, and actual candidate count. Outputs and prompts containing patient evidence remain private.

## 5. Filter and validate

```bash
python -m lemma_bench verify \
  --candidates outputs/lemma/candidates \
  --base-url http://localhost:8011/v1 --model q36c --seed 0 \
  --out outputs/lemma/verified

python -m lemma_bench validate \
  --records outputs/lemma/records \
  --benchmark outputs/lemma/verified/benchmark.json
```

The filters follow the original construction sequence:

1. **Structure and temporal support:** require four distinct nonempty options, a matching gold answer, known cited atoms, valid specialty labels, and support no later than the cutoff.
2. **Grounded answerability:** the verifier must recover the gold answer from the cited evidence, plus the relevant guideline modules for cross-specialty questions.
3. **Record necessity:** reject the item if the verifier still answers correctly with the question and options alone.

Unparseable model answers and duplicate questions are rejected. Option shuffling uses a stable seed and question hash, and remaps the gold by answer text. The three-way category follows the original `design_cells.py` implementation: the cross-specialty flag takes precedence; otherwise, at least two cited atoms for the same concept at different times produce `cross_time`; the remainder is `retrieval`. A single composite `LTRAJ` atom alone does not satisfy that original two-atom test.

The output contains `benchmark.json` and `verification_report.json`. Automatic filtering marks questions as **model-verified**, not human-adjudicated. Have reviewers check gold correctness, ambiguity, evidence sufficiency, task labels, and temporal validity before describing a newly constructed set as human-reviewed. The authoring templates support that work; the commands do not manufacture reviewer decisions.

## 6. Rebuilding versus matching the frozen paper benchmark

The original frozen bundle contains 474 generated candidates, with 2 structural, 207 grounding, and 77 record-necessity rejections, leaving **188 questions from 91 patients**: 82 retrieval, 46 cross-time, and 60 cross-specialty questions.

**Re-running a generator is a reconstruction, not a guarantee of the same questions or scores.** Exact-question reproduction requires the authorized frozen `annotations/benchmark_100.json` and its associated evidence atoms under `annotations/gen/`, as well as the matching MIMIC data. Those patient-derived artifacts are deliberately not copied into this public repository; obtain them through an authorized controlled-access distribution from the authors. This repository does not provide a public download or promise access approval.

If you already hold that bundle, validate it directly without copying it into the repository:

```bash
python -m lemma_bench validate \
  --records /secure/path/annotations/gen --record-format generated \
  --benchmark /secure/path/annotations/benchmark_100.json \
  --check-paper-counts
```

The count check verifies composition, not question identity, clinical correctness, or model accuracy. Validation also reports structural/temporal defects if present; it never silently repairs a frozen artifact. Preserve the original bundle and model configuration when comparing against reported results.

This portable release intentionally fixes several construction hazards: it scans complete tables instead of assuming globally sorted subject IDs or stopping at a row cap; uses stable timestamp tie ordering; excludes malformed/future evidence; rejects every unknown citation; and replaces process-dependent Python `hash()` shuffling with SHA-256. These changes can alter reconstructed atoms, option order, and retained counts. [Source provenance](LEMMA_PROVENANCE.md) records the code origins and changes. This release supports **benchmark construction and validation**; it does not yet contain the complete LEMMA-Bench model-evaluation suite that produced every paper table.

## 7. Test without MIMIC data

```bash
python -m unittest discover -s tests -v
```

Tests create entirely synthetic CSV inputs in temporary directories, exercise extraction through candidate verification and validation with a mock model, and check unsorted files, supersession, cutoff filtering, unknown citations, deterministic shuffling, and guideline integrity. No MIMIC records or credentials are needed.
