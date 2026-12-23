"""Lightweight Optuna-based Bayesian hyperparameter search (paper Sec. 4.1:
'hyperparameter tuning is conducted using the Optuna framework'). Given the
sandboxed CPU budget, the search space and trial count here are deliberately
small; see README for the full-scale search the paper itself performs."""
from __future__ import annotations
import optuna
from .train import train_one, DEFAULT_HP


def tune(model_name: str, ds, window: int, horizon: int, n_trials: int = 8,
         seed: int = 0) -> dict:
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial):
        hp = dict(DEFAULT_HP)
        hp["hidden_size"] = trial.suggest_categorical("hidden_size", [8, 16, 32])
        hp["lr"] = trial.suggest_float("lr", 5e-3, 3e-2, log=True)
        hp["dropout"] = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2])
        hp["batch_size"] = trial.suggest_categorical("batch_size", [64, 128])
        hp["max_epochs"] = 40
        hp["patience"] = 5
        res = train_one(model_name, ds, window, horizon, hp, seed=seed)
        return res["mse"]

    study = optuna.create_study(direction="minimize",
                                 sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_hp = dict(DEFAULT_HP)
    best_hp.update(study.best_params)
    return best_hp
