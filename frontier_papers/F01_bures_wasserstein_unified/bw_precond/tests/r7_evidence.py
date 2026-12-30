"""Units for the scoped verifier: count predicates, never infer residuals."""


def record(groups, label, passed, *, unit):
    if not passed:
        raise AssertionError(label)
    row = groups.setdefault(label, dict(kind="predicate", unit=unit, count=0))
    if row["unit"] != unit:
        raise ValueError("inconsistent check unit")
    row["count"] += 1
