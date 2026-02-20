import os
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt


MODES = ["fixed", "adaptive_sigmoid", "adaptive_linear", "learned"]
MODE_LABELS = {
    "fixed": "Fixed",
    "adaptive_sigmoid": "Sigmoid",
    "adaptive_linear": "Linear",
    "learned": "Learned",
}


def read_summary(path):
    rows = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mode = row.get("mode", "").strip()
            if mode:
                rows[mode] = row
    return rows


def build_graphsage_data(graphsage_main_summary, graphsage_learned_summary):
    main_rows = read_summary(graphsage_main_summary)
    learned_rows = read_summary(graphsage_learned_summary)

    merged = {}
    for mode in ["fixed", "adaptive_sigmoid", "adaptive_linear"]:
        if mode in main_rows:
            merged[mode] = main_rows[mode]
    if "learned" in learned_rows:
        merged["learned"] = learned_rows["learned"]
    return merged


def build_gat_data(gat_summary):
    return read_summary(gat_summary)


def extract_metric(rows_by_mode, metric_key):
    values = []
    for mode in MODES:
        row = rows_by_mode.get(mode)
        if row is None:
            values.append(np.nan)
            continue
        values.append(float(row[metric_key]))
    return np.asarray(values, dtype=np.float64)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_single_model_chart(output_path, title, v2i_values):
    labels = [MODE_LABELS[m] for m in MODES]
    x = np.arange(len(labels))

    plt.figure(figsize=(8, 5))
    bars = plt.bar(x, v2i_values, color=["#4e79a7", "#59a14f", "#f28e2b", "#e15759"])
    plt.xticks(x, labels)
    plt.ylabel("V2I Communication Rate")
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, v2i_values):
        if np.isnan(value):
            continue
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}",
                 ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_all_methods_chart(output_path, title, ylabel, gs_values, gat_values):
    labels = [
        "GS-DDQN\nFixed", "GS-DDQN\nSigmoid", "GS-DDQN\nLinear", "GS-DDQN\nLearned",
        "GAT-A2C\nFixed", "GAT-A2C\nSigmoid", "GAT-A2C\nLinear", "GAT-A2C\nLearned",
    ]
    values = np.concatenate([gs_values, gat_values])
    x = np.arange(len(labels))
    colors = ["#4e79a7"] * 4 + ["#e15759"] * 4

    plt.figure(figsize=(11, 5.5))
    bars = plt.bar(x, values, color=colors)
    plt.xticks(x, labels)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        if np.isnan(value):
            continue
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}",
                 ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graphsage_main_summary",
        type=str,
        default="experiments/density_compare_20260219_082145/summary.csv",
        help="GraphSAGE+DDQN summary with fixed/adaptive modes",
    )
    parser.add_argument(
        "--graphsage_learned_summary",
        type=str,
        default="experiments_learned/density_compare_20260219_120924/summary.csv",
        help="GraphSAGE+DDQN summary with learned mode",
    )
    parser.add_argument(
        "--gat_summary",
        type=str,
        default="experiments_paper_exact/density_compare_20260219_133732/summary.csv",
        help="GAT+A2C summary with fixed/adaptive/learned modes",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="analysis_plots_vehicle20",
        help="Directory for output charts",
    )
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    gs_rows = build_graphsage_data(args.graphsage_main_summary, args.graphsage_learned_summary)
    gat_rows = build_gat_data(args.gat_summary)

    gs_v2i = extract_metric(gs_rows, "mean_v2i_rate_mean")
    gs_fail = extract_metric(gs_rows, "fail_percent_mean")
    gs_success = 1.0 - gs_fail

    gat_v2i = extract_metric(gat_rows, "mean_v2i_rate_mean")
    gat_fail = extract_metric(gat_rows, "fail_percent_mean")
    gat_success = 1.0 - gat_fail

    save_single_model_chart(
        os.path.join(args.output_dir, "graphsage_ddqn_vehicle20_modes_v2i.png"),
        "GraphSAGE+DDQN (Vehicle=20): Mode Comparison (V2I)",
        gs_v2i,
    )
    save_single_model_chart(
        os.path.join(args.output_dir, "gat_a2c_vehicle20_modes_v2i.png"),
        "GAT+A2C (Vehicle=20): Mode Comparison (V2I)",
        gat_v2i,
    )

    save_all_methods_chart(
        os.path.join(args.output_dir, "all_methods_vehicle20_v2i.png"),
        "All 8 Methods (Vehicle=20): V2I Communication Rate",
        "V2I Communication Rate",
        gs_v2i,
        gat_v2i,
    )
    save_all_methods_chart(
        os.path.join(args.output_dir, "all_methods_vehicle20_v2v_success.png"),
        "All 8 Methods (Vehicle=20): V2V Communication Success Rate",
        "V2V Communication Success Rate",
        gs_success,
        gat_success,
    )

    print("Saved charts to:", os.path.abspath(args.output_dir))


if __name__ == "__main__":
    main()
