"""Recompute the DualPathOcc supplementary results with Python's standard library."""
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, reference, label):
    require(isclose(actual, float(reference), rel_tol=0, abs_tol=1e-10), label)


def verify_files():
    records = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for entry in records:
        expected, relative = entry.split("  ", 1)
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT), f"Invalid path in manifest: {relative}")
        require(sha256(path.read_bytes()).hexdigest() == expected, f"Digest mismatch: {relative}")
    print(f"Verified {len(records)} file digests.")


def miou(matrix):
    require(len(matrix) == 18 and all(len(row) == 18 for row in matrix), "Expected an 18 by 18 matrix")
    require(all(isinstance(v, int) and v >= 0 for row in matrix for v in row), "Invalid confusion count")
    intersection = [matrix[i][i] for i in range(17)]
    union = [sum(matrix[i]) + sum(r[i] for r in matrix) - matrix[i][i] for i in range(17)]
    require(all(x > 0 for x in union), "Every scored class must have positive union")
    return mean(100 * a / b for a, b in zip(intersection, union))


def summarize(values, recorded, name):
    require(len(values) == 3, f"Expected three seeds for {name}")
    for actual, expected in zip(values, recorded["by_seed"], strict=True):
        close(actual, expected, name)
    close(mean(values), recorded["mean"], name)
    close(stdev(values), recorded["sample_sd"], name)
    print(f"{name:45} {mean(values):+.4f} +/- {stdev(values):.4f}")


def log_records(job_id, event):
    lines = (ROOT / "training_logs" / f"slurm-{job_id}.log").read_text(encoding="utf-8").splitlines()
    return [dict(field.split("=", 1) for field in line.split()[1:] if "=" in field)
            for line in lines if line.startswith(event + " ")]


def training_results():
    run_rows = rows("training_runs.csv")
    stage_rows = rows("job_accounting.csv")
    epochs = defaultdict(list)
    for epoch in rows("epoch_records.csv"):
        epochs[epoch["run_id"]].append(epoch)

    matrices = load("training_confusion_matrices.json")["matrices"]
    reported = load("training_summary.json")
    protocols = load("protocols.json")
    jobs = {r["job_id"]: r for r in stage_rows}
    require(len(run_rows) == len(matrices) == 21, "Expected 21 distinct training runs")
    require(len(jobs) == 25 and len(stage_rows) == 25, "Expected 24 training stages and one replay job")
    require(len(epochs) == 21, "Expected 21 checkpoint timelines")
    require(len(list((ROOT / "training_logs").glob("slurm-*.log"))) == 24, "Expected 24 training log excerpts")
    require(all(r["state"] == "COMPLETED" and r["exit_code"] == "0:0" for r in stage_rows),
            "Unexpected job status")
    values = defaultdict(dict)
    expected_support = None
    for record in run_rows:
        name, arm = record["run_id"], record["configuration"]
        history = sorted(epochs[name], key=lambda row: int(row["epoch"]))
        require([int(r["epoch"]) for r in history] == list(range(1, 25)), f"Epoch sequence: {name}")
        require(all(int(r["optimizer_updates"]) == 880 * int(r["epoch"]) for r in history),
                f"Optimizer-update continuity: {name}")
        require(all(int(r["ema_counter"]) == 10560 + int(r["optimizer_updates"]) for r in history),
                f"EMA-counter continuity: {name}")
        require(record["final_epoch"] == "24" and record["optimizer_updates"] == "21120"
                and record["ema_counter"] == "31680" and record["validation_frames"] == "6019",
                f"Final counters or validation size: {name}")
        require(
            protocols["arms"][arm]["resolved_config_sha256"] == record["resolved_config_sha256"]
            and protocols["arms"][arm]["registered_parameters"] == int(record["registered_parameters"]),
            f"Configuration fingerprint or parameter count: {name}",
        )
        stage_ids = record["slurm_job_ids"].split("+")
        for job_id in stage_ids:
            job = jobs[job_id]
            require(job["record_id"] == name and job["stage"] == "training" and job["allocated_gpus"] == "4",
                    f"Stage association: {job_id}")
            covered = [int(r["epoch"]) for r in history if r["job_id"] == job_id]
            first, last = int(job["resume_after_epoch"]), int(job["last_completed_epoch"])
            require(covered == list(range(first + 1, last + 1)), f"Stage epoch coverage: {job_id}")
            start = log_records(job_id, "START")
            require(len(start) == 1 and start[0]["arm"] == arm and start[0]["seed"] == record["seed"]
                    and int(start[0]["epoch"]) == first and int(start[0]["updates"]) == 880 * first
                    and int(start[0]["ema_updates"]) == 10560 + 880 * first,
                    f"Log start and counters: {job_id}")
            saves = log_records(job_id, "EPOCH_SAVED")
            require([int(r["epoch"]) for r in saves] == covered, f"Saved epochs in log: {job_id}")
            require(all(int(r["updates"]) == 880 * int(r["epoch"]) and
                        int(r["ema_updates"]) == 10560 + int(r["updates"]) for r in saves),
                    f"Saved counters in log: {job_id}")
        if len(stage_ids) == 2:
            require(jobs[stage_ids[1]]["recorded_dependency_job_id"] == stage_ids[0], f"Resume dependency: {name}")
        matrix = matrices[name]
        score = miou(matrix)
        close(score, record["miou_percent"], name)
        evaluation = log_records(stage_ids[-1], "FINAL_EMA_OK")
        require(len(evaluation) == 1 and int(evaluation[0]["frames"]) == int(record["validation_frames"])
                and isclose(score, float(evaluation[0]["miou"]), rel_tol=0, abs_tol=1e-7),
                f"Evaluation log: {name}")
        support = [sum(r) for r in matrix]
        if expected_support is None:
            expected_support = support
        require(support == expected_support, f"Different ground-truth support: {name}")
        values[arm][int(record["seed"])] = score

    print("\nmIoU (%) means and sample standard deviations")
    for arm, table in reported["configurations"].items():
        summarize([values[arm][i] for i in range(3)], table, arm)
    print("\nPaired differences (percentage points)")
    for comparison, table in reported["paired_contrasts"].items():
        paired = [values[table["left"]][i] - values[table["right"]][i] for i in range(3)]
        summarize(paired, table, comparison)


def distance_results():
    training_matrix = load("training_confusion_matrices.json")
    distance = load("distance_confusion_matrices.json")
    require(training_matrix["label_order"] == distance["label_order"], "Metric label orders differ")
    d = distance["matrices"]
    for model in d.values():
        for i in range(18):
            for j in range(18):
                require(model["overall"][i][j] == sum(model[k][i][j] for k in ("near", "middle", "far")),
                        "Distance bands do not partition the full confusion matrix")
    full_count = sum(map(sum, d["DualPathOcc"]["overall"]))
    print("\nDistance bands (DualPathOcc %, FlashOcc %, paired difference in percentage points)")
    for record in rows("distance_results.csv"):
        group = record["range_id"]
        a, b = d["DualPathOcc"][group], d["FlashOcc"][group]
        supports = [sum(r) for r in a]
        require(supports == [sum(r) for r in b], "Distance ground-truth supports differ")
        count = sum(supports)
        require(count == int(record["camera_visible_voxels"]), "Distance support does not match table")
        require(sum(supports[:17]) == int(record["occupied_ground_truth_voxels"]), "Occupied support mismatch")
        close(100 * count / full_count, record["visible_voxel_share_percent"], group)
        score_a, score_b = miou(a), miou(b)
        close(score_a, record["dualpathocc_miou_percent"], group)
        close(score_b, record["flashocc_miou_percent"], group)
        close(score_a - score_b, record["difference_pp"], group)
        print(f"{record['distance_band']:28} {score_a:.4f}  {score_b:.4f}  {score_a-score_b:+.4f}")


if __name__ == "__main__":
    verify_files()
    training_results()
    distance_results()
    print("\nAll supplementary record checks passed.")
