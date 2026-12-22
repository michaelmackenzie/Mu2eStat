"""Worker process of `selection_test.check_candidates`: builds the model and runs the limits of one refilled candidate
(`python -m mu2estat.studies._check_worker <args.json>`); the result is written to <workdir>/result.json."""

import json
import sys


def main(argv):
    with open(argv[0]) as f:
        a = json.load(f)
    from .selection_test import _finish
    res = _finish(a["model"], a["workdir"], ctx=a["ctx"], reports=a["reports"], limit=a["limit"])
    return 0 if res["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
