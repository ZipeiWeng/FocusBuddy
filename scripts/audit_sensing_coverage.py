"""Audit only explicitly named CSVs; does not start any data collector."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.sensing_coverage_audit import CoverageAuditError, CoverageInput, audit_coverage


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for kind in ("pc", "phone", "camera"):
        parser.add_argument("--" + kind, action="append", default=[], metavar="CSV",
                            help="Explicit input path; repeat for additional files. No directory scan.")
    parser.add_argument("--bin-seconds", type=int, default=60,
                        help="Predeclared fixed UTC bin, 1–86400 seconds; not a sampling-period inference.")
    parser.add_argument("--output-parent", default="data/Camera/comparison_exports")
    args = parser.parse_args(argv)
    inputs = [CoverageInput(path, kind) for kind in ("pc", "phone", "camera") for path in getattr(args, kind)]
    try:
        folder, result = audit_coverage(inputs, args.output_parent, bin_seconds=args.bin_seconds)
    except CoverageAuditError as error:
        parser.exit(2, "Coverage audit stopped: " + str(error) + "\n")
    print(str(folder))
    print("Files: %d; logical sources: %d; bin: %ds. Metadata only; no synchronized acquisition claim."
          % (len(result["files"]), len(result["sources"]), result["bin_seconds"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
