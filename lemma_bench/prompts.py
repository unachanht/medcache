"""Candidate authoring prompts and normalization ported from scripts/build_mcq.py."""
import re

FULL = {"nephrology": "nephrology_full", "cardiology": "cardiology_full", "endocrinology": "endocrinology_full",
        "hematology": "anticoagulation_full", "pharmacy": "anticoagulation_full",
        "hepatology": "hepatology_full", "critical_care": "critical_care_full", "pulmonology": "pulmonology_full",
        "neurology": "neurology_full", "infectious_disease": "infectious_disease_full"}  # K-expansion distractors
GVER = {"nephrology": "KDIGO-2012", "cardiology": "ACC-AHA-HF", "endocrinology": "ADA-2025",
        "hematology": "apixaban-FDA", "pharmacy": "apixaban-FDA", "hepatology": "AASLD", "critical_care": "SSC",
        "pulmonology": "ATS", "neurology": "AAN", "infectious_disease": "IDSA"}

def normalize(j):
    """Fix common generation issues: strip 'A.'/'1)' prefixes from option texts, ensure gold_text==options[gi]."""
    if not isinstance(j, dict) or not isinstance(j.get("options"), list) or len(j["options"]) != 4:
        return None
    # strip ONLY letter list-markers ("A. "/"B) "/"c: ") — never digit prefixes, which would
    # corrupt decimal lab values ("2.2 mg/dL" -> "2 mg/dL").
    _pfx = re.compile(r"^\s*[A-Da-d][\.\):]\s+")
    opts = [_pfx.sub("", str(o)).strip() for o in j["options"]]
    if len(set(opts)) != 4 or not all(opts):
        return None
    gi = j.get("gold_index")
    if not isinstance(gi, int) or gi not in range(4):
        gt = _pfx.sub("", str(j.get("gold_text", ""))).strip()
        gi = opts.index(gt) if gt in opts else -1
        if gi < 0:
            return None
    j["options"], j["gold_index"], j["gold_text"] = opts, gi, opts[gi]
    return j


def atom_block(atoms, keep=None):
    return "\n".join(f"{a['id']}: {a['text']}" for a in atoms if keep is None or a["id"] in keep)


def cross_prompt(atoms, s1, s2, m1, m2, cutoff):
    return (f"Patient record atoms (id: value; dates shown):\n{atom_block(atoms)}\n\n"
            f"{s1.upper()} guideline knowledge:\n{m1}\n\n{s2.upper()} guideline knowledge:\n{m2}\n\n"
            f"Author ONE hard multiple-choice question about THIS patient that REQUIRES integrating {s1} AND "
            f"{s2} and reasoning over the patient's evidence together with these guideline clauses (NOT "
            "answerable from general knowledge or one specialty alone). Distractors must be plausible. "
            'JSON schema: {"question":str,"options":[str,str,str,str],"gold_index":int,"gold_text":str,'
            '"supporting_atom_ids":[str],"required_specialties":[str,str],"supporting_guideline_ids":[str],'
            f'"guideline_version":str,"record_cutoff":"{cutoff}","specialty":"{s1}+{s2}","cross_specialty":true,'
            '"rationale":str}. gold_text must equal options[gold_index]; supporting_atom_ids must be real atom '
            f"ids; supporting_guideline_ids like '{GVER[s1]}:<clause>' or '{GVER[s2]}:<clause>'.")


def retr_prompt(atoms, s, m, cutoff):
    return (f"Patient record atoms (id: value; dates shown):\n{atom_block(atoms)}\n\n{s.upper()} guideline:\n{m}\n\n"
            f"Author ONE multiple-choice RETRIEVAL question about THIS patient testing whether one finds the "
            f"RIGHT fact in the record for {s} (e.g. the current/most-recent value, whether a medication is "
            "active, the trajectory direction). Answerable from the cited atoms only. "
            'JSON: {"question":str,"options":[str,str,str,str],"gold_index":int,"gold_text":str,'
            f'"supporting_atom_ids":[str],"required_specialties":["{s}"],"supporting_guideline_ids":[],'
            f'"guideline_version":"","record_cutoff":"{cutoff}","specialty":"{s}","cross_specialty":false,'
            '"rationale":str}.')
