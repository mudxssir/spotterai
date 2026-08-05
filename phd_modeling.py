import numpy as np
import optuna
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

class PhDOptimizer:
    def __init__(self, X, y, feature_names, sample_weights, raw_months,
                 n_trials=50):
        """
        X and y must be sorted chronologically before passing.
        raw_months is used for Semantic Seasonal Splitting.
        """
        self.X = X
        self.y = y
        self.feature_names = feature_names
        self.sample_weights = sample_weights
        self.raw_months = raw_months
        self.n_trials = n_trials
        
        # Monotonic Constraints
        # CRITICAL: Target is posted_rate (TOTAL DOLLARS), not rate-per-mile.
        # Longer distance = higher total cost → distance must be +1 (increasing)
        # Heavier weight  = higher total cost → weight must be +1 (increasing)
        self.monotone_constraints = {}
        for col in self.feature_names:
            if col == 'distance':
                self.monotone_constraints[col] = 1   # longer haul = more total $
            elif col == 'weight':
                self.monotone_constraints[col] = 1   # heavier load = more total $
            else:
                self.monotone_constraints[col] = 0
        self.monotone_str = str(tuple(
            self.monotone_constraints[col] for col in self.feature_names
        ))

    def objective(self, trial):
        param = {
            "n_estimators": 300,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "objective": "reg:tweedie",
            "tweedie_variance_power": 1.5,
            "monotone_constraints": self.monotone_str,
            "random_state": 42,
        }

        # Dataset-Grounded Semantic Splits
        f1_train = self.raw_months.isin([1, 2, 3])
        f1_val   = self.raw_months.isin([4, 5, 6])
        f2_train = self.raw_months.isin([1, 2, 3, 4, 5, 6])
        f2_val   = self.raw_months.isin([7, 8, 9, 10])

        splits = [(f1_train, f1_val), (f2_train, f2_val)]
        fold_scores = []

        for train_mask, val_mask in splits:
            X_tr, X_va = self.X[train_mask], self.X[val_mask]
            y_tr, y_va = self.y[train_mask], self.y[val_mask]
            w_tr = self.sample_weights[train_mask]

            model = XGBRegressor(**param)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                sample_weight=w_tr,
                verbose=False
            )
            preds = model.predict(X_va)
            fold_scores.append(mean_absolute_error(y_va, preds))

        return np.mean(fold_scores)

    def optimize(self):
        optuna.logging.set_verbosity(optuna.logging.INFO)
        study = optuna.create_study(direction="minimize")
        study.optimize(self.objective, n_trials=self.n_trials)
        return study.best_params, study.best_value
