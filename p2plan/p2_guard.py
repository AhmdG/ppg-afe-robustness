"""P2 recording gate (v1). No new-subject recording path can be obtained unless (1) the protocol is FROZEN and its SHA-256
equals the freeze record, (2) the subject is in the current stage list, and (3) the subject is not a pilot and not in the
protected reserve. Screening code must obtain every recording path through this gate."""
import hashlib, os, re


class AuthorizationError(RuntimeError):
    pass


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class RecordingGate:
    def __init__(self, protocol_path, freeze_sha256, reserve_ids, pilots, screening_order, stage_ids, recordings_dir):
        if not os.path.isfile(protocol_path):
            raise AuthorizationError("protocol file missing")
        if not re.search(r"^status:\s*FROZEN\s*$", open(protocol_path, encoding="utf-8").read(), re.M):
            raise AuthorizationError("protocol is not FROZEN: no recording may be opened")
        if _sha(protocol_path) != freeze_sha256:
            raise AuthorizationError("protocol hash differs from the freeze record")
        self.reserve, self.pilots, self.order = set(reserve_ids), set(pilots), list(screening_order)
        stage = list(stage_ids)
        if not set(stage) <= set(self.order):
            raise AuthorizationError("stage list contains subjects outside the screening order")
        if set(stage) & (self.reserve | self.pilots):
            raise AuthorizationError("stage list contains reserve or pilot subjects")
        self.stage, self.dir, self.opened = set(stage), recordings_dir, []

    def path_for(self, subject_id):
        if subject_id in self.reserve:
            raise AuthorizationError(f"{subject_id} is in the protected reserve")
        if subject_id in self.pilots:
            raise AuthorizationError(f"{subject_id} is a pilot")
        if subject_id not in self.stage:
            raise AuthorizationError(f"{subject_id} is not in the current authorized stage list")
        self.opened.append(subject_id)
        return os.path.join(self.dir, subject_id + ".mat")
