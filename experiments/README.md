# Paper experiment recipes

Run these scripts from the repository root after following [paper-system setup](../docs/PAPER_SYSTEM.md). Scripts are independent; validation does not start an expensive experiment.

| Script | Purpose | Prerequisites |
| --- | --- | --- |
| `00_validate.sh` | CPU checks with invented records | Construction dependencies |
| `00_mimic_pipeline_smoke.sh` | Real MIMIC memory and reasoning flow with a recording backend | Authorized MIMIC inputs and local annotation bundle |
| `01_main_results.sh` | Ours by default; main-table comparison systems with `MEDCACHE_ONLY_SYS=all` | MIMIC inputs, matching frozen annotations, model server, embedding GPU |
| `02_ablation_and_routing.sh` | Component ablations, multi-seed gate and routing comparisons | Same MIMIC/model setup |
| `03_external_validation.sh` | eICU, EHRNoteQA, and LongHealth evaluations | Authorized external datasets and model setup |
| `04_serving.sh` | Prefix-cache serving sweep | Model server with prefix caching and configured tokenizer |
| `05_mas_adaptations.sh` | MDAgents, Med-SRAF, and ClinicalAgents policy adaptations | Same MIMIC/model setup |
| `06_cross_model.sh` | Ours with the Mistral configuration | MIMIC inputs, annotations, matching Mistral server and embedding GPU |

```bash
bash experiments/00_validate.sh
bash experiments/prepare_local_data.sh
bash experiments/01_main_results.sh
```

`.env` is loaded by the model/data recipes. It contains dataset paths and optional controls for workers, GPUs, and model configuration. Ten specialties and **Ours** are the defaults. Set `MEDCACHE_ONLY_SYS=all` to include main-table comparison systems; multi-agent adaptations have their own recipe.

New outputs are written under `experiment_data/generated/`; caches use `experiment_data/cache/`. The entire `experiment_data/` tree is ignored by Git. Reported results and patient-derived data are not included in this release.

The paper's fixed benchmark has 188 questions from 91 patients: 82 evidence-retrieval, 46 cross-time, and 60 cross-specialty questions. Exact-question evaluation requires the authorized frozen benchmark and matching atoms. Rebuilding questions is a separate construction experiment.

Record model revisions, software versions, GPUs, seeds, and concurrency with regenerated results. Latency is hardware- and scheduler-dependent. A recording-backend smoke run checks software flow only and does not measure model quality.
