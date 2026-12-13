"""Download the real CT and MRI sample scans used in the figures and notebooks.

Examples:
    python scripts/download_sample_data.py --list
    python scripts/download_sample_data.py
    python scripts/download_sample_data.py --keys head_ct volunteer_t1 brats_pat0001_flair
"""

import argparse

from medimg import sample_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list the samples and their licences, then exit")
    ap.add_argument("--keys", nargs="*", default=None, help="download only these samples")
    ap.add_argument("--cache", default=None, help="download folder (default data/samples)")
    args = ap.parse_args()
    if args.list:
        sample_data.describe()
        return
    for key in args.keys or list(sample_data.SAMPLES):
        path = sample_data.fetch(key, args.cache)
        print(f"{key:22s} -> {path}")


if __name__ == "__main__":
    main()
