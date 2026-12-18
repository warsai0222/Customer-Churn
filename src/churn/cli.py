"""Command line: python -m churn <step>. Steps run in order: bronze -> silver -> gold -> train -> score."""
from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

STEPS = ["bronze", "silver", "gold", "train", "score"]


def _run(step: str, as_of: pd.Timestamp | None = None, retrain_if_needed: bool = False) -> dict:
    if step == "bronze":
        from . import bronze
        return bronze.ingest()
    if step == "silver":
        from . import silver
        return silver.build(as_of)
    if step == "gold":
        from . import features, marts
        return {**features.build(as_of), **marts.build_customers()}
    if step == "train":
        from . import model
        r = model.train(as_of=as_of)
        champ = r["cv"]["XGBoost, + usage"]
        return {"run_id": r["run_id"], "model_version": r["model_version"], "snapshots": r["snapshots"], "customers": r["customers"],
                "cv_auc": round(champ["auc_all"], 3), "cv_pr_auc": round(champ["pr_auc"], 3),
                "forward_auc": round(r["forward"]["XGBoost, + usage"]["forward_auc"], 3)}
    if step == "init-db":
        from . import db
        db.init_schemas()
        return {"schemas": ["bronze", "silver", "gold"]}
    if step == "monitor":
        from . import monitor
        return monitor.run(as_of, retrain_if_needed=retrain_if_needed)
    if step == "score":
        from . import scoring
        return scoring.run(as_of)
    raise ValueError(step)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="churn", description="Churn risk platform pipeline")
    p.add_argument("step", choices=[*STEPS, "init-db", "monitor", "all"], help="pipeline step to run ('all' runs bronze..score; 'monitor' checks for drift; 'init-db' creates the schemas in a new database)")
    p.add_argument("--as-of", help="data as-of date, YYYY-MM-DD (default: AS_OF_DATE in .env)")
    p.add_argument("--retrain-if-needed", action="store_true", help="monitor only: retrain, and promote the new model if it is not worse")
    args = p.parse_args(argv)
    as_of = pd.Timestamp(args.as_of) if args.as_of else None
    for step in STEPS if args.step == "all" else [args.step]:
        t0 = time.time()
        print(f"\n== {step} ==", flush=True)
        try:
            result = _run(step, as_of, args.retrain_if_needed)
        except Exception as e:  # noqa: BLE001  (deliberate: report which step failed, exit non-zero)
            print(f"step '{step}' failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2, default=str))
        print(f"-- {step} done in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
