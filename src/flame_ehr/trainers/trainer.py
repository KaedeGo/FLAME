from pathlib import Path

import matplotlib.pyplot as plt

from flame_ehr.evaluation import (
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_BOOTSTRAP_SEED,
    METRIC_NAMES,
    evaluate_predictions,
)


class Trainer:
    def __init__(self, args, start_epoch):
        self.args = args
        self.start_epoch = start_epoch
        self.epoch = -1  # -1 for eval mode
        self.patience = args.patience
        self.best_threshold = 0.5

    def fit(self):
        pass

    def train_epoch(self):
        pass

    def validate(self):
        pass

    def eval(self):
        pass

    def get_metric(self, y_true, predictions, sensitive_attributes, test=False):
        """Evaluate a split, reusing validation thresholds for test data."""

        bootstrap_iterations = (
            getattr(
                self.args,
                "bootstrap_iterations",
                DEFAULT_BOOTSTRAP_ITERATIONS,
            )
            if test
            else 0
        )
        bootstrap_seed = getattr(
            self.args,
            "bootstrap_seed",
            getattr(self.args, "seed", DEFAULT_BOOTSTRAP_SEED),
        )
        if bootstrap_seed is None:
            bootstrap_seed = getattr(self.args, "seed", DEFAULT_BOOTSTRAP_SEED)
        return evaluate_predictions(
            y_true,
            predictions,
            sensitive_attributes,
            threshold=self.best_threshold if test else None,
            bootstrap_iterations=bootstrap_iterations,
            bootstrap_seed=bootstrap_seed,
            print_attr_metric=test,
        )

    def plot_stats(self, key="loss", filename="training_stats.pdf"):
        for loss in self.epochs_stats:
            if key in loss:
                plt.plot(self.epochs_stats[loss], label=f"{loss}")

        plt.xlabel("epochs")
        plt.ylabel(key)
        plt.title(key)
        plt.legend()
        plt.savefig(f"{self.args.model_save_path}/{filename}")
        plt.close()

    def print_and_write(self, ret, prefix="val", isbest=False, filename="results.txt"):
        precision = 4 if isbest else 6
        label = "best results" if isbest else "results"
        parts = [f"{prefix} {self.epoch:<3} {label}:"]
        for name in METRIC_NAMES:
            parts.append(f"{name}: {float(ret[f'{name}_score']):.{precision}f}")
            lower, upper = ret[f"ci_{name}"]
            if isbest and not (lower != lower or upper != upper):
                parts[-1] += f" (95% CI: {lower:.4f}, {upper:.4f})"
        threshold = ret["threshold"]
        if isinstance(threshold, (tuple, list)):
            threshold_text = (
                "[" + ", ".join(f"{value:.4f}" for value in threshold) + "]"
            )
        else:
            threshold_text = f"{float(threshold):.4f}"
        parts.append(f"threshold: {threshold_text}")
        parts.append(f"aggregation: {ret.get('aggregation', 'binary')}")
        line = " | ".join(parts) + "\n"
        path = Path(self.args.model_save_path) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as results_file:
            print(line, end="")
            results_file.write(line)
