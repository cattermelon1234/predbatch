"""List the lease sweep arms and build vLLM's additional config for each arm."""

import argparse
import itertools
import json


def sweep_cases():
    cases = {
        f"lease-fcfs-{steps}": ({"mode": "fixed"}, steps)
        for steps in (2, 4, 8, 16, 32)
    }
    cases["lease-sjf-whole"] = ({"mode": "whole"}, 8)
    for statistic, cap, fallback, replacement in itertools.product(
        ("minimum", "p10"), (8, 32, None), (1, 8), ("sjf", "fcfs", "hrrn")
    ):
        name = f"lease-adaptive-{statistic}-{cap or 'uncapped'}-fallback{fallback}-{replacement}"
        cases[name] = ({
            "mode": "adaptive", "statistic": statistic, "cap": cap,
            "fallback": fallback, "replacement": replacement,
        }, 8)
    return cases


def main():
    cases = sweep_cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=cases)
    parser.add_argument("predictor", nargs="?")
    parser.add_argument("prediction_log", nargs="?")
    args = parser.parse_args()
    if args.case is None:
        print("\n".join(cases))
        return
    if args.predictor is None or args.prediction_log is None:
        parser.error("config requires a predictor path and a prediction log path")
    settings, steps = cases[args.case]
    predictor_config = {"lease_iterations": steps}
    if settings["mode"] == "fixed":
        predictor_config["predictor_disabled"] = True
    else:
        predictor_config.update(
            predictor_checkpoint=args.predictor, prediction_log_file=args.prediction_log
        )
    print(json.dumps({"lease_sweep": settings, "length_aware_scheduler": predictor_config}))


if __name__ == "__main__":
    main()
