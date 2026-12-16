"""The verify capability: an executable, authoritative verification turn.

``centaur_verify`` runs the repo's own checks (the entry points the implement discover stage found,
carried on the repo guide) in a WRITABLE sandbox and judges the change against an explicit rubric
(acceptance criteria + focus hints supplied by the caller). Its verdict carries the objective
evidence it ran — so it is "verify", not
a diff-only "review". The implement graph keeps a cheaper read-only review pass for its fast inner
self-correction loop; this standalone capability is the executable, authoritative one.
"""
