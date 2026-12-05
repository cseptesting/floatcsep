import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import reference  # noqa: E402


@unittest.skipUnless(
    os.getenv("FLOATCSEP_REFERENCE"), "set FLOATCSEP_REFERENCE=1 to rerun the tutorials"
)
class ReferenceTest(unittest.TestCase):
    """Reruns the tutorials and compares against tests/artifacts/reference. Figure
    differences are reported but do not fail."""

    def check(self, case):
        reference.WORK.mkdir(parents=True, exist_ok=True)
        rows = reference.compare(case)
        reference.report({case: rows})
        diffs = [r for r in rows if r[2] == "DIFF"]
        self.assertFalse(diffs, "\n".join(f"{r[0]}: {r[1]} {r[3]}" for r in diffs))


for _c in reference.CASES:
    setattr(ReferenceTest, f"test_case_{_c}", lambda self, c=_c: self.check(c))
