"""Page-rounded logical demand. No estimate of device bytes or safe concurrency."""

import argparse
import csv
from pathlib import Path


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=positive, default=16, help="output allowance")
    parser.add_argument("--page", type=positive, default=128)
    parser.add_argument("--context", type=positive, default=8192)
    parser.add_argument("--chunk", type=positive, default=4096, help="per worker")
    parser.add_argument("--copies", type=positive, default=1, help="requests of each type")
    parser.add_argument("--prompt", type=positive, help="one observed input length")
    args = parser.parse_args()
    if args.prompt:
        cases = [("custom", args.prompt)]
    else:
        with Path(__file__).with_name("cases.csv").open(encoding="utf-8") as f:
            cases = [(row["case"], int(row["prompt"])) for row in csv.DictReader(f)]

    print("case     input   total   pages   slots   all_slots   whole_inputs")
    for name, prompt in cases:
        length = prompt + args.output
        if length > args.context:
            print(f"{name:<8} {prompt:5d} {length:7d}   exceeds context {args.context}")
            continue
        pages = (length + args.page - 1) // args.page
        slots = pages * args.page
        print(f"{name:<8} {prompt:5d} {length:7d} {pages:7d} {slots:7d}"
              f" {slots * args.copies:11d} {args.chunk // prompt:14d}")


if __name__ == "__main__":
    main()
