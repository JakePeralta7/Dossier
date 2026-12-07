"""Open a Dossier-generated ``show.db.seed`` with Pensieve and print what it sees.

This is the M8 compatibility proof. It is deliberately *not* a project
dependency: run it with Pensieve's own environment (or any interpreter that can
``import pensieve``)::

    E:\\Git\\Pensieve\\.venv\\Scripts\\python.exe tools\\check_pensieve_seed.py <seed>

    # or, if the Pensieve package is comparable and installable on the path:
    python tools/check_pensieve_seed.py <seed> --pensieve-src E:\\Git\\Pensieve\\src

The seed is copied to a temporary directory first, because Pensieve's
``open_show_db`` switches the file to WAL; the exported seed itself is never
modified. Exit codes: 0 the seed opens and matches, 1 a check failed, 2 the
Pensieve package is not importable here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools/check_pensieve_seed.py")
    parser.add_argument("seed", type=Path, help="path to show.db.seed")
    parser.add_argument(
        "--pensieve-src",
        type=Path,
        default=None,
        help="Pensieve checkout src/ to prepend to sys.path",
    )
    parser.add_argument("--expect-people", type=int, default=None)
    parser.add_argument("--expect-seats", type=int, default=None)
    parser.add_argument("--expect-mics", type=int, default=None)
    args = parser.parse_args(argv)

    if args.pensieve_src is not None:
        sys.path.insert(0, str(args.pensieve_src))
    try:
        from pensieve.store import db as store_db
        from pensieve.store.layout import ShowPaths
        from pensieve.store.schema import info, open_show_db
        from pensieve.store.show import ShowRepo
    except ImportError as exc:
        print(f"cannot import pensieve here: {exc}", file=sys.stderr)
        return 2

    if not args.seed.is_file():
        print(f"no seed at {args.seed}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        db_path = root / "show.db"
        shutil.copyfile(args.seed, db_path)
        connection = open_show_db(db_path)
        try:
            metadata = info(connection)
            problems = store_db.integrity(connection)
        finally:
            connection.close()

        repo = ShowRepo(ShowPaths(root=root))
        people = repo.people()
        seats = repo.seats()
        mics = repo.mics()

    counts = metadata["tables"]
    assert isinstance(counts, dict)
    failures: list[str] = []
    if metadata["application_id"] != f"{store_db.APPLICATION_ID:#x}":
        failures.append(f"application_id is {metadata['application_id']}")
    if metadata["user_version"] != 1:
        failures.append(f"user_version is {metadata['user_version']}")
    for table in ("voiceprint", "faceprint"):
        if counts.get(table, 0) != 0:
            failures.append(f"{table} is not empty ({counts.get(table)})")
    if problems:
        failures.extend(problems)
    for label, actual, expected in (
        ("people", len(people), args.expect_people),
        ("seats", len(seats), args.expect_seats),
        ("mics", len(mics), args.expect_mics),
    ):
        if expected is not None and actual != expected:
            failures.append(f"{label}: expected {expected}, Pensieve read {actual}")

    report = {
        "application_id": metadata["application_id"],
        "user_version": metadata["user_version"],
        "tables": counts,
        "people": [person.name for person in people],
        "seats": [f"{seat.person_id}/{seat.camera_key}" for seat in seats],
        "mics": mics,
        "problems": problems,
        "failures": failures,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
