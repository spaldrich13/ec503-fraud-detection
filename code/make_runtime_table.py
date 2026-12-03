"""Tables for E4 (time split) and E5 (cost and runtime), from saved results.

    python3 make_runtime_table.py

Reads whichever of these exist in results/ and writes results/runtime_table.csv
and results/time_split_table.csv:
    supervised_real.csv, unsupervised_real.csv, unsupervised_real_more.csv,
    supervised_time.csv, unsupervised_time.csv
"""
import pandas as pd

from fraudlab.harness import RESULTS_DIR
from fraudlab.metrics import ci95

FILES = ["supervised_real", "unsupervised_real", "unsupervised_real_more",
         "supervised_time", "unsupervised_time"]


def fmt(values, digits=3):
    mean, half_width = ci95(values)
    if pd.isna(half_width):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {half_width:.{digits}f}"


def load():
    frames = [pd.read_csv(RESULTS_DIR / f"{name}.csv") for name in FILES
              if (RESULTS_DIR / f"{name}.csv").exists()]
    return pd.concat(frames, ignore_index=True)


def runtime_table(df):
    rows = []
    for method, group in df[df["split"] == "random"].groupby("method", sort=False):
        rows.append({"method": method,
                     "n_seeds": len(group),
                     "fit_time_s": fmt(group["fit_time_s"], 2),
                     "score_us_per_row": fmt(group["score_us_per_row"], 1),
                     "cost_c5_dollars": fmt(group["cost_c5"], 0)})
    return pd.DataFrame(rows)


def time_split_table(df):
    random_auprc = df[df["split"] == "random"].groupby("method")["test_auprc"].mean()
    rows = []
    for method, group in df[df["split"] == "time"].groupby("method", sort=False):
        rows.append({"method": method,
                     "auprc_random": round(random_auprc.get(method, float("nan")), 3),
                     "auprc_time": round(group["test_auprc"].mean(), 3)})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["change"] = (table["auprc_time"] - table["auprc_random"]).round(3)
    return table


if __name__ == "__main__":
    df = load()

    runtime = runtime_table(df)
    runtime.to_csv(RESULTS_DIR / "runtime_table.csv", index=False)
    print("Cost and runtime, real data, random split (E5):")
    print(runtime.to_string(index=False))

    time_table = time_split_table(df)
    if time_table.empty:
        print("\nNo time-split results yet (run: python3 run_unsupervised.py time)")
    else:
        time_table.to_csv(RESULTS_DIR / "time_split_table.csv", index=False)
        print("\nAUPRC, random split vs time split (E4):")
        print(time_table.to_string(index=False))
