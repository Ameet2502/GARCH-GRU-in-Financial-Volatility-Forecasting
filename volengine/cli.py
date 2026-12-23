"""Command line: python -m volengine <command> ...

  train      --owner NAME [--model-id ID]       train and register a bundle (SHADOW)
  status                                          every model and its status
  approve    MODEL --to ACTIVE|LIMITED --actor NAME --role validator --reason TEXT
  set-status MODEL --to REVIEW|BLOCKED|RETIRED --actor NAME --role ROLE --reason TEXT
  forecast   [--asof DATE] [--portfolio VALUE]    one forecast, logged
  run-daily  [--asof DATE] [--portfolio VALUE]    forecast + outcomes + monitor (for cron)
  replay     --start DATE [--end DATE]            simulate daily operation over history
  report     [--model-id ID]                      write model card + validation report
  update-data                                     append new FRED data (refuses silent revisions)
  verify                                          check bundle hashes and log chains
  serve      [--host H] [--port P]                start the REST API
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import load_config


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="volengine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--owner", required=True); t.add_argument("--model-id")
    sub.add_parser("status")
    for name in ("approve", "set-status"):
        a = sub.add_parser(name)
        a.add_argument("model_id"); a.add_argument("--to", required=True); a.add_argument("--actor", required=True)
        a.add_argument("--role", required=True); a.add_argument("--reason", required=True)
    for name in ("forecast", "run-daily"):
        f = sub.add_parser(name); f.add_argument("--asof"); f.add_argument("--portfolio", type=float)
    r = sub.add_parser("replay"); r.add_argument("--start", required=True); r.add_argument("--end")
    r.add_argument("--out", default="reports/replay.csv")
    rp = sub.add_parser("report"); rp.add_argument("--model-id"); rp.add_argument("--replay-start", default=None)
    sub.add_parser("verify")
    sub.add_parser("update-data")
    s = sub.add_parser("serve"); s.add_argument("--host", default="0.0.0.0"); s.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "update-data":
        from .datafeed import update_all
        rep = update_all(cfg)
        _print(rep)
        return 1 if any(v["status"] in ("FETCH_FAILED", "REVISION_DETECTED") for v in rep.values()) else 0

    if args.cmd == "train":
        from .training import train_bundle
        _print(train_bundle(cfg, owner=args.owner, model_id=args.model_id))
        return 0

    from .registry import GovernanceError, Registry
    reg = Registry(cfg.resolve(cfg["governance"]["registry_dir"]), cfg.resolve(cfg["governance"]["logs_dir"]))

    if args.cmd == "status":
        _print({"serving": reg.serving_model(),
                "models": {m: reg.status(m) for m in reg.list_models()}})
        return 0
    if args.cmd in ("approve", "set-status"):
        try:
            rec = reg.transition(args.model_id, args.to, args.actor, args.role, args.reason)
        except GovernanceError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        _print(rec)
        return 0
    if args.cmd == "verify":
        from .audit import HashChainLog
        out = {"bundles": {}, "logs": {}}
        from .training import code_version
        current_code = code_version()
        for m in reg.list_models():
            try:
                man = reg.verify(m)
                out["bundles"][m] = "OK"
                if man.get("code_version") != current_code:
                    out.setdefault("warnings", []).append(
                        f"{m}: code changed since training ({man.get('code_version', '')[:12]} -> {current_code[:12]}); "
                        "retrain or re-validate before approval")
            except Exception as exc:  # noqa: BLE001 - report every failure
                out["bundles"][m] = f"FAILED: {exc}"
        logs = cfg.resolve(cfg["governance"]["logs_dir"])
        for name in ("governance.jsonl", "predictions.jsonl", "outcomes.jsonl", "data_updates.jsonl"):
            out["logs"][name] = HashChainLog(os.path.join(logs, name)).verify()
        _print(out)
        ok = all(v == "OK" for v in out["bundles"].values()) and all(v["ok"] for v in out["logs"].values())
        return 0 if ok else 1

    from .engine import ForecastEngine
    if args.cmd == "forecast":
        _print(ForecastEngine(cfg).forecast(args.asof, portfolio_value=args.portfolio))
        return 0
    if args.cmd == "run-daily":
        from .ops import run_daily
        res = run_daily(cfg, args.asof, args.portfolio)
        _print({"forecast": {k: res["forecast"][k] for k in ("asof", "model_id", "status", "served_model",
                                                              "sigma_pct", "risk_pct", "fallback_reasons")},
                "monitor": {k: res["monitor"][k] for k in ("overall", "review_reasons", "status_after")}})
        return 0
    if args.cmd == "replay":
        from .ops import replay
        res = replay(cfg, args.start, args.end)
        os.makedirs(os.path.dirname(cfg.resolve(args.out)), exist_ok=True)
        res["history"].to_csv(cfg.resolve(args.out))
        _print({"summary": res["summary"], "events": res["events"], "csv": args.out})
        return 0
    if args.cmd == "report":
        from .ops import replay
        from .reporting import model_card, validation_report
        eng = ForecastEngine(cfg, model_id=args.model_id)
        rep = replay(cfg, args.replay_start or cfg["splits"]["test"][0], engine=eng)
        out_dir = cfg.resolve("reports")
        os.makedirs(out_dir, exist_ok=True)
        paths = {}
        for name, text in (("MODEL_CARD.md", model_card(cfg, eng)), ("VALIDATION_REPORT.md", validation_report(cfg, eng, rep))):
            path = os.path.join(out_dir, name)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
            paths[name] = path
        rep["history"].to_csv(os.path.join(out_dir, "replay.csv"))
        from .audit import file_sha256
        reg.gov.append("report", {"model_id": eng.model_id,
                                  "files": {k: file_sha256(v) for k, v in paths.items()}})
        _print({"written": list(paths.values()), "replay": rep["summary"]})
        return 0
    if args.cmd == "serve":
        import uvicorn
        uvicorn.run("volengine.api:app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
