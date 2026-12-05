#!/usr/bin/env python3
from trainer_core import run

# 🔴 The corrected static dispatch is a graph-safe-shape reference, not a measured fast
#    sparse kernel. Do not hot-reload it into an existing D trajectory and pool endpoints
#    with historical sparse dispatch without declaring the intervention.
#
# 🟡 The supplied logs do not establish "only seed differs": all eight jobs resumed,
#    at different prior steps, and the supplied logs omit their pre-resume histories.
#    1302/1302 tensor transfer establishes shape/name compatibility, not checkpoint seed,
#    data identity, optimizer moments, sampler history, or effective settings.
#
# 🟡 A particularly plausible NON-artifactual explanation for D_s31337 is a parity
#    shortcut. The sign homomorphism S5 -> {+1,-1} halves the label set to 60:
#    ln(60)=4.09434 and chance within a parity class is 1/60=.01667. Its long plateau
#    near total loss 4.20 and accuracy .01-.02 is consistent with CE near ln(60) plus
#    auxiliary penalties. D_s4243 may also learn such a shortcut. This is a hypothesis,
#    not a finding: saved predictions grouped by permutation parity are needed to test it.
#
# 🔴 "loss" previously mixed CE, aux and z, but was compared with ln(120). Log all
#    components separately. The classifier also has 122 outputs (including EQ/PAD):
#    a uniform INITIAL classifier has CE ln(122), whereas the task's legal-label chance
#    baseline is ln(120). Preserving the 122-way head avoids changing existing treatments.
#
# 🟡 The current table is not at one identical step: s2024 is at 19k, others at 18k.
#    Its L*=6 already appears at 18k, but exact paired endpoint inference must use the
#    specified completed-update endpoint, not a wall-clock snapshot or best checkpoint.
if __name__ == "__main__":
    raise SystemExit(run("moe"))
