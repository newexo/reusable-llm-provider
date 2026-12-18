"""What must hold for the lock file the development install and CI use.

The lock is not shipped: projects that install this package resolve their own
versions. But a broken lock breaks this repository's own CI, quietly at first,
because CI caches its virtualenv by the lock's hash and only a change to the
lock forces a fresh install.
"""

import tomllib
from collections import Counter
from pathlib import Path

import pytest

# Two levels up from the shipped tests, and only a checkout has a poetry.lock.
_LOCK = Path(__file__).resolve().parents[2] / "poetry.lock"


@pytest.mark.skipif(
    not _LOCK.exists(),
    reason="poetry.lock is not shipped; this can only run from a checkout",
)
def test_no_package_is_locked_twice():
    """Every package has one locked version.

    Poetry can lock two versions of a package under different extras. If an
    install selects extras that satisfy both markers, as ``all`` does, it
    installs both into the same place: in sequence the second wins, and in
    parallel (as in CI) their files are mixed, so the package fails to import.
    tenacity did this once, because google-genai (``vertex``) caps it below 9.2
    and langchain-core does not.
    """
    with _LOCK.open("rb") as f:
        names = Counter(p["name"] for p in tomllib.load(f)["package"])
    assert [n for n, count in names.items() if count > 1] == []
