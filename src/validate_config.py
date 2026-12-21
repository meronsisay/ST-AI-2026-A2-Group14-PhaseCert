"""Validate a PhaseCert configuration from the command line."""

import argparse
import sys

from phasecert.config import CONFIG, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=CONFIG)
    args = parser.parse_args()
    try:
        load_config(args.path)
    except (ValueError, OSError) as error:
        print(f"Invalid configuration: {error}", file=sys.stderr)
        return 2
    print(f"Valid configuration: {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
