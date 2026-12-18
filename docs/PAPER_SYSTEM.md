# Running the MedCache paper system

This release contains the paper implementation and LEMMA-Bench construction tools. **Ours** is the default MedCache method. Other system names denote comparison methods or ablations.

## Install and check

Use Python 3.10+ in a virtual environment, from the repository root:

```bash
python -m pip install -r requirements.txt
bash experiments/00_validate.sh
```

Validation uses invented records and a recording backend; it does not access patient data, call a model, or measure clinical accuracy. Construction-only users can install `requirements-lemma.txt` instead. The CPU validation checks also work with that smaller dependency set.

## Obtain the data locally

Follow [LEMMA-Bench data access](LEMMA_BENCH.md) to obtain credentialed MIMIC-IV 3.1 and MIMIC-IV-Note 2.2 access. The paper's patient records are extracted from those datasets. This repository releases the extraction and cleaning code, not the patient records.

For the paper evaluation adapters, retain the original compressed files:

- `MIMIC_DATA`: `admissions.csv.gz`, `d_labitems.csv.gz`, `labevents.csv.gz`, `prescriptions.csv.gz` in the MIMIC-IV `hosp/` directory.
- `MIMIC_NOTE_DATA`: `radiology.csv.gz` and `discharge.csv.gz` in the MIMIC-IV-Note `note/` directory.

Exact-question evaluation additionally requires the authorized frozen annotation bundle, including `benchmark.json` and `gen/patient_*.generated.json` with the matching evidence atoms. Place it locally at `experiment_data/restricted/mimic/annotations/`, then run:

```bash
bash experiments/prepare_local_data.sh
```

This creates an ignored local link at `system/annotations`. Neither the bundle nor the underlying MIMIC tables are distributed here. Having access to MIMIC does not itself supply the frozen annotations; they must be obtained separately through an authorized sharing process. Alternatively, build a new benchmark with `python -m lemma_bench`; regenerated candidates are not the frozen paper questions. The construction output format and the legacy evaluation bundle format differ, so do not point the frozen evaluation recipes at freshly generated output without adapting and checking its schema.

Copy `.env.example` to `.env` and set the dataset paths. The experiment recipes load it automatically. Direct Python commands require the corresponding exported environment variables.

## Configure the model

The default configuration is `system/configs/reproduction_qwen.yaml`. It specifies the paper backbone, the served model name `qwen36`, and an OpenAI-compatible endpoint at `http://localhost:8000/v1`. Install a compatible vLLM build on your serving machine separately and start that model with prefix caching enabled. Configure device placement and tensor parallelism for your hardware; vLLM is not installed by `requirements.txt`.

On a new machine, two things commonly stop the first run. The evaluation client counts tokens with the backbone tokenizer and only looks in the local Hugging Face cache: set `MEDCACHE_ALLOW_TOKENIZER_DOWNLOAD=1` to let it download, or `MEDCACHE_TOKENIZER` to a local tokenizer directory. Each driver also waits for the model server to answer before starting, up to `MEDCACHE_SERVER_WAIT_SECONDS` (default 900), and then exits with an error naming the endpoint.

Keep the model identifier, served name, and endpoint synchronized with the configuration. The learned owner gate also loads the configured backbone locally for frozen query embeddings; `EMBED_GPU=0` selects that GPU. `MEDCACHE_EMBED_MODEL` can override the embedding backbone for a separately reported experiment.

## Run

```bash
bash experiments/01_main_results.sh
```

This runs **Ours** on the authorized frozen benchmark. The gate reads only the question text and makes two decisions for each question:

- **Execution path.** The gate scores every specialty. When more than one score reaches the threshold (`MEDCACHE_PATH_TAU`, default 0.5), the question takes the multi-specialist path: active specialty memories, specialist assessments, and a coordinator. Otherwise it takes the single-reader path.
- **Evidence owner.** On the single-reader path, the gate predicts the owner, and one reader answers over the requesting/selected-owner memory union.

Both heads are trained with five patient-disjoint folds, so a question is always routed by heads that never saw its patient. The benchmark's `cross_specialty` label is a training target for the other folds and the key for per-type reporting; it is not read when a question is routed. The run prints how often the inferred path agrees with that label and saves the counts to `main_table_path_selector.json`. Set `MEDCACHE_PATH_SELECT=label` to take the path from the label instead, which isolates the effect of path selection. Ten specialties are enabled by default.

To run the implemented main-table comparison systems as well:

```bash
MEDCACHE_ONLY_SYS=all bash experiments/01_main_results.sh
```

Multi-agent comparison recipes are separate; see [experiments](../experiments/README.md).

Results and caches go under the ignored `experiment_data/` directory. `MEDCACHE_OUTPUT_DIR` can point to another private location. No pretrained gate weights, patient records, frozen annotations, or reported experiment outputs are shipped.

## Source and reproduction scope

The implementation was imported from the authors' internal snapshot of the paper code. Only Python source, shell recipes, model configurations, and patient-independent guideline modules were brought over. The source snapshot's datasets, caches, Git history, and reported outputs were excluded.

Release adaptations:

- The path selector (single reader or several specialists) in `system/router.py` was re-implemented for this release, because the script used for the paper experiments is no longer available. It follows the same rule, more than one specialty score above a threshold, but regenerated accuracies can differ from the reported ones.
- The shared `Fact` contract lives in `clinical_facts.py`; unrelated dataset adapters and a synthetic pilot generator were excluded.
- The common medication/note fact helper no longer labels real source records as synthetic. Its text, timestamps, validity windows, and concept/status fields are preserved.
- The final gated method is named **Ours** and is the default; comparison methods require explicit selection. Latency probes honor that selection.
- The ten-specialty registry is the default for direct imports as well as the experiment recipes. Set `MEDCACHE_EXPAND_K=0` only for the five-specialty sensitivity setting.
- The legacy pilot-only runner was removed from the shared reasoning module; its paper reasoning functions remain in use by the evaluation drivers.
- Validation no longer requires private frozen result files. Host-specific example paths were replaced with portable commands.

The paper evaluation loaders retain the snapshot's original cohort scan bounds and note truncation rules. The standalone construction package deliberately improves input validation and full-file scanning; those differences are documented in [construction provenance](LEMMA_PROVENANCE.md). Keep each run's extraction settings and annotation provenance together.

The source also includes verification utilities. The main evaluation driver does not invoke a post-answer verifier; its score is based on the reader/coordinator answer. Do not infer an additional verification pass from the presence of those utilities.

CPU validation demonstrates imports, memory behavior, and call flow. It does not establish the reported paper accuracy, gate quality, or GPU serving measurements. Reproducing those requires the authorized data, model runs, and matched experimental settings. Report the actual model revision, software versions, hardware, seeds, and observed results.
