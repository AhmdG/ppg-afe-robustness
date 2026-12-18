"""P2-PLAN-02 predefined, label-independent subject rules (v1). Pure functions; no file access.

D12 (revised): confirmed multi-case subjects are excluded with EXCLUDE_MULTIPLE_CASES; ambiguous case identity is
UNRESOLVED_CASE_IDENTITY. Only unresolved/technical states count toward the 5% per-batch limit; EXCLUDE_MULTIPLE_CASES
is a predefined eligibility failure and does not."""
import re

CASE_RE = re.compile(r"^c\d+$")          # pattern observed for CaseID in all archived files (e.g. c101); anything else is unresolved
SINGLE_CASE = "SINGLE_CASE"
EXCLUDE_MULTIPLE_CASES = "EXCLUDE_MULTIPLE_CASES"
UNRESOLVED_CASE_IDENTITY = "UNRESOLVED_CASE_IDENTITY"
UNRESOLVED_STATES = {"UNRESOLVED_CASE_IDENTITY", "UNRESOLVED_FILE_UNREADABLE", "UNRESOLVED_FILE_MISSING",
                     "UNRESOLVED_IDENTITY_MISMATCH", "UNRESOLVED_FORMAT", "UNRESOLVED_TECHNICAL"}


def classify_case_identity(case_ids):
    """case_ids: one decoded CaseID per window of the subject's file (None/'' when unreadable). Never uses labels or predictions."""
    vals = list(case_ids)
    if not vals:
        return UNRESOLVED_CASE_IDENTITY
    for c in vals:
        if c is None or str(c).strip() == "" or not CASE_RE.match(str(c).strip()):
            return UNRESOLVED_CASE_IDENTITY
    return EXCLUDE_MULTIPLE_CASES if len({str(c).strip() for c in vals}) > 1 else SINGLE_CASE


def batch_unresolved_stop(statuses, max_fraction=0.05):
    """True when the unresolved share of a screening batch exceeds the limit. Predefined ineligibilities
    (EXCLUDE_MULTIPLE_CASES, INELIGIBLE, ...) are not counted."""
    n = len(statuses)
    if n == 0:
        return False
    return sum(s in UNRESOLVED_STATES for s in statuses) / n > max_fraction
