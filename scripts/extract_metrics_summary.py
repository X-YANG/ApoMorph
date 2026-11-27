import os
import pandas as pd

ROOT_DIR = "/path/to/the/results/"  # TODO: change to your actual path
OUTPUT_CSV = "/path/to/the/results_postdata/metrics_summary.csv"    # TODO: change to your actual path
OUTPUT_CSV_wide = "/path/to/the/results_postdata/metrics_summary_wide.csv" # TODO: change to your actual path


TARGET_METRICS = [
    "medchem.valid",
    "medchem.connected",
    "dataset.usable",
    "uniqueness",
    "novelty",
    "internal_diversity",
    "murcko_scaffold_diversity",
    "fcd",
    "posebusters.minimum_distance_to_protein",
    "posebusters.all",
    "better_vina.better_vina_fraction",
    "strain.strain_energy"
]

CSV_NAME = "metrics_aggregated.csv"
SUBDIR = "evaluation"
# ================================


def main():
    all_rows = []
    missing = []

    for sub in sorted(os.listdir(ROOT_DIR)):
        sub_path = os.path.join(ROOT_DIR, sub)
        if not os.path.isdir(sub_path):
            continue

        csv_path = os.path.join(sub_path, SUBDIR, CSV_NAME)
        if not os.path.isfile(csv_path):
            missing.append(csv_path)
            continue

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[读取失败] {csv_path}: {e}")
            continue

        df.columns = [c.strip() for c in df.columns]
        if "metric" not in df.columns:
            print(f"[跳过] 无 metric 列: {csv_path}")
            continue

        df = df[df["metric"].isin(TARGET_METRICS)].copy()

        order = {m: i for i, m in enumerate(TARGET_METRICS)}
        df["_order"] = df["metric"].map(order)
        df = df.sort_values("_order").drop(columns="_order")

        df.insert(0, "folder", sub)

        all_rows.append(df)

    if not all_rows:
        print("没有找到任何数据。")
        return

    result = pd.concat(all_rows, ignore_index=True)

    keep_cols = ["folder", "metric"] + [
        c for c in ["value", "std"] if c in result.columns
    ]

    extra = [c for c in result.columns if c not in keep_cols and c != "folder"]
    result = result[keep_cols + extra]

    result.to_csv(OUTPUT_CSV, index=False)
    print(f" 已生成: {OUTPUT_CSV}")
    print(f" 共 {result['folder'].nunique()} 个子文件夹, {len(result)} 行")

    if missing:
        print(f"\n 以下 {len(missing)} 个路径未找到 {CSV_NAME}:")
        for m in missing:
            print("   -", m)

    counts = result.groupby("folder")["metric"].nunique()
    incomplete = counts[counts < len(TARGET_METRICS)]
    if not incomplete.empty:
        print("\n 以下文件夹缺少部分目标指标（指标数 < 期望值）:")
        for folder, n in incomplete.items():
            present = set(result[result["folder"] == folder]["metric"])
            lack = set(TARGET_METRICS) - present
            print(f"   - {folder}: {n}/{len(TARGET_METRICS)}，缺少 {sorted(lack)}")

    wide = result.pivot_table(
        index="folder",
        columns="metric",
        values="value",
        aggfunc="first",
    )

    wide = wide[[m for m in TARGET_METRICS if m in wide.columns]]
    wide.to_csv(OUTPUT_CSV_wide)


if __name__ == "__main__":
    main()
    print("Finished.")

