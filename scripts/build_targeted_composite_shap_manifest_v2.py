import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path.home() / "research/genxsec"
RUN = Path((ROOT / "latest_no_port_ablation_run").read_text().strip())
AUDIT = RUN / "baseline_vs_no_port_validation"

SOURCE_PATH = ROOT / "data/clean_cross_day/validation_unique.parquet"
PRED_PATH = RUN / "validation_unique_best_iteration.parquet"

OLD_MANIFEST_PATH = AUDIT / "targeted_composite_shap_manifest.parquet"
OLD_SUMMARY_PATH = AUDIT / "targeted_composite_shap_strata.csv"

OUTPUT_DIR = AUDIT / "targeted_composite_shap_v2"

ROOT_SEED = 20261111
SAMPLE_LIMIT = 64
THRESHOLD = 0.00028314735391177237

FEATURE_COLUMNS = [
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Packet Length Max",
    "Bwd Packet Length Max",
    "Destination Port",
    "ACK Flag Count",
    "SYN Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
]

SOURCE_COLUMNS = ["label", "binary_label"] + FEATURE_COLUMNS


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_metadata(path):
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def derive_stratum_seed(root_seed, label, outcome, pattern):
    # Canonical serialization makes seed derivation independent of
    # Python hash randomization and stratum iteration order.
    payload = json.dumps(
        [root_seed, str(label), str(outcome), str(pattern)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    # Restrict to 63 bits so the seed is safely represented as int64.
    return int.from_bytes(
        hashlib.sha256(payload).digest()[:8], "big"
    ) & ((1 << 63) - 1)


def normalized_summary(frame):
    result = frame[
        ["label", "outcome", "pattern", "population_n", "sample_n"]
    ].copy()

    for col in ("label", "outcome", "pattern"):
        result[col] = result[col].astype(str)

    for col in ("population_n", "sample_n"):
        result[col] = result[col].astype("int64")

    return (
        result.sort_values(
            ["label", "outcome", "pattern"]
        ).reset_index(drop=True)
    )


def main():
    print("========== TARGETED COMPOSITE SHAP SAMPLE V2 ==========")
    print("Run:", RUN)
    print("Output:", OUTPUT_DIR)

    required_paths = [
        SOURCE_PATH,
        PRED_PATH,
        OLD_MANIFEST_PATH,
        OLD_SUMMARY_PATH,
    ]

    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists; refusing to overwrite: {OUTPUT_DIR}"
        )

    # Preserve checksums of all previous targeted-sample artifacts.
    old_artifacts = [
        OLD_MANIFEST_PATH,
        OLD_SUMMARY_PATH,
        AUDIT / "targeted_composite_shap.parquet",
        AUDIT / "targeted_composite_shap_report.json",
    ]

    for path in old_artifacts:
        if not path.is_file():
            raise FileNotFoundError(path)

    old_hashes_before = {
        str(path): sha256_file(path) for path in old_artifacts
    }

    print("\n========== INPUT METADATA ==========")
    print(json.dumps({
        "source": file_metadata(SOURCE_PATH),
        "predictions": file_metadata(PRED_PATH),
        "previous_manifest": file_metadata(OLD_MANIFEST_PATH),
        "previous_summary": file_metadata(OLD_SUMMARY_PATH),
    }, indent=2))

    print("\n========== LOAD VALIDATION DATA ==========")
    source = pd.read_parquet(
        SOURCE_PATH,
        columns=SOURCE_COLUMNS,
    )
    pred = pd.read_parquet(
        PRED_PATH,
        columns=["binary_label", "attack_score"],
    )

    if len(source) != 602449:
        raise RuntimeError(
            f"Unexpected validation row count: {len(source)}"
        )

    if len(pred) != len(source):
        raise RuntimeError("Prediction/source row count mismatch")

    labels = source["label"].astype(str).to_numpy()
    binary = source["binary_label"].to_numpy(dtype=np.int8)
    pred_binary = pred["binary_label"].to_numpy(dtype=np.int8)
    scores = pred["attack_score"].to_numpy(dtype=np.float64)

    if not np.array_equal(binary, pred_binary):
        raise RuntimeError("Prediction ground-truth alignment failed")

    if not np.array_equal(
        (labels != "BENIGN").astype(np.int8), binary
    ):
        raise RuntimeError("Multiclass/binary label consistency failed")

    if not np.isfinite(scores).all():
        raise RuntimeError("Non-finite prediction scores found")

    predicted_attack = scores >= THRESHOLD

    outcomes = np.where(
        (binary == 1) & predicted_attack, "TP",
        np.where(
            (binary == 1) & ~predicted_attack, "FN",
            np.where(
                (binary == 0) & predicted_attack, "FP", "TN"
            ),
        ),
    )

    print("Validation rows:", len(source))
    print("Prediction rows:", len(pred))
    print("Prediction alignment: PASS")
    print("Threshold:", repr(THRESHOLD))

    print("\n========== RECONSTRUCT COMPOSITE DEFINITION ==========")

    zero_bytes = (
        source["Total Length of Fwd Packets"].eq(0)
        & source["Total Length of Bwd Packets"].eq(0)
    )

    forward_only = (
        source["Total Fwd Packets"].gt(0)
        & source["Total Backward Packets"].eq(0)
    )

    packet_without_bytes = (
        zero_bytes
        & forward_only
        & source["Flow Bytes/s"].eq(0)
        & source["Flow Packets/s"].gt(0)
    )

    zero_max = (
        source["Fwd Packet Length Max"].eq(0)
        & source["Bwd Packet Length Max"].eq(0)
    )

    ack_only = (
        source["ACK Flag Count"].eq(1)
        & source["SYN Flag Count"].eq(0)
        & source["FIN Flag Count"].eq(0)
        & source["RST Flag Count"].eq(0)
        & source["PSH Flag Count"].eq(0)
    )

    composite = (
        packet_without_bytes
        & zero_max
        & source["Destination Port"].eq(80)
        & ack_only
    ).to_numpy(dtype=bool)

    print("Composite rows:", int(composite.sum()))
    print("Non-composite rows:", int((~composite).sum()))

    population = pd.DataFrame({
        "label": labels,
        "outcome": outcomes,
        "composite": composite,
    })

    strata = (
        population
        .groupby(
            ["label", "outcome", "composite"],
            sort=True,
        )
        .size()
        .rename("population_n")
        .reset_index()
    )

    strata["pattern"] = np.where(
        strata["composite"], "COMPOSITE", "NON_COMPOSITE"
    )

    # Validate the expected label/outcome structure.
    invalid = strata[
        (
            (strata["label"] == "BENIGN")
            & ~strata["outcome"].isin(["FP", "TN"])
        )
        |
        (
            (strata["label"] != "BENIGN")
            & ~strata["outcome"].isin(["TP", "FN"])
        )
    ]

    if len(invalid):
        raise RuntimeError(
            "Unexpected label/outcome combinations:\n"
            + invalid.to_string(index=False)
        )

    print("Non-empty strata:", len(strata))

    print("\n========== VERIFY PREVIOUS POPULATION COUNTS ==========")
    old_summary = pd.read_csv(OLD_SUMMARY_PATH)

    current_population_summary = strata[
        ["label", "outcome", "pattern", "population_n"]
    ].copy()
    current_population_summary["sample_n"] = 0

    previous_population_summary = old_summary[
        ["label", "outcome", "pattern", "population_n"]
    ].copy()
    previous_population_summary["sample_n"] = 0

    if not normalized_summary(
        current_population_summary
    ).equals(
        normalized_summary(previous_population_summary)
    ):
        raise RuntimeError(
            "Current population strata do not match previous audited summary"
        )

    print("Previous 19-stratum population counts: MATCH")

    print("\n========== VERIFY OLD MANIFEST ROW INTEGRITY ==========")
    old_manifest = pd.read_parquet(OLD_MANIFEST_PATH)
    old_indices = old_manifest["row_index"].to_numpy(dtype=np.int64)

    if old_manifest["row_index"].duplicated().any():
        raise RuntimeError("Previous manifest contains duplicate row indices")

    if (
        (old_indices < 0).any()
        or (old_indices >= len(source)).any()
    ):
        raise RuntimeError("Previous manifest row index out of range")

    old_label_mismatches = int(
        (
            old_manifest["label"].astype(str).to_numpy()
            != labels[old_indices]
        ).sum()
    )

    old_outcome_mismatches = int(
        (
            old_manifest["outcome"].astype(str).to_numpy()
            != outcomes[old_indices]
        ).sum()
    )

    old_composite_mismatches = int(
        (
            old_manifest["composite"].to_numpy(dtype=bool)
            != composite[old_indices]
        ).sum()
    )

    print("Old manifest rows:", len(old_manifest))
    print("Label mismatches:", old_label_mismatches)
    print("Outcome mismatches:", old_outcome_mismatches)
    print("Composite mismatches:", old_composite_mismatches)

    if any([
        old_label_mismatches,
        old_outcome_mismatches,
        old_composite_mismatches,
    ]):
        raise RuntimeError("Previous manifest row-level integrity failed")

    print("\n========== DETERMINISTIC STRATIFIED SAMPLING ==========")
    manifest_records = []
    summary_records = []

    for row in strata.itertuples(index=False):
        label = str(row.label)
        outcome = str(row.outcome)
        composite_value = bool(row.composite)
        pattern = (
            "COMPOSITE" if composite_value else "NON_COMPOSITE"
        )
        population_n = int(row.population_n)

        candidate_mask = (
            (labels == label)
            & (outcomes == outcome)
            & (composite == composite_value)
        )
        indices = np.flatnonzero(candidate_mask).astype(
            np.int64, copy=False
        )

        if len(indices) != population_n:
            raise RuntimeError(
                f"Candidate count mismatch for {label}/{outcome}/{pattern}"
            )

        sample_n = min(SAMPLE_LIMIT, population_n)
        seed = derive_stratum_seed(
            ROOT_SEED, label, outcome, pattern
        )

        rng = np.random.Generator(np.random.PCG64(seed))

        chosen = np.sort(
            rng.choice(
                indices,
                size=sample_n,
                replace=False,
            )
        ).astype(np.int64, copy=False)

        for idx in chosen:
            manifest_records.append({
                "row_index": int(idx),
                "label": label,
                "outcome": outcome,
                "composite": composite_value,
                "pattern": pattern,
                "population_n": population_n,
                "stratum_sample_n": sample_n,
                "sampling_seed": seed,
                "root_seed": ROOT_SEED,
                "rng_algorithm": "PCG64",
            })

        summary_records.append({
            "label": label,
            "outcome": outcome,
            "pattern": pattern,
            "population_n": population_n,
            "sample_n": sample_n,
            "sampling_seed": seed,
            "root_seed": ROOT_SEED,
            "rng_algorithm": "PCG64",
        })

        print(
            f"{label:20s} {outcome:2s} {pattern:14s} "
            f"population={population_n:7,d} "
            f"sample={sample_n:2d} seed={seed}"
        )

    manifest = (
        pd.DataFrame(manifest_records)
        .sort_values("row_index")
        .reset_index(drop=True)
    )

    summary = (
        pd.DataFrame(summary_records)
        .sort_values(["label", "outcome", "pattern"])
        .reset_index(drop=True)
    )

    if len(strata) != 19:
        raise RuntimeError(
            f"Expected 19 non-empty strata, found {len(strata)}"
        )

    if len(manifest) != 1054:
        raise RuntimeError(
            f"Expected 1054 sampled rows, found {len(manifest)}"
        )

    if manifest["row_index"].duplicated().any():
        raise RuntimeError("V2 manifest has duplicate row indices")

    if manifest["sampling_seed"].nunique() != len(strata):
        raise RuntimeError("Stratum seeds are not unique")

    actual_sample_summary = (
        manifest.groupby(
            ["label", "outcome", "pattern"],
            sort=True,
        )
        .size()
        .rename("sample_n")
        .reset_index()
    )

    expected_sample_summary = summary[
        ["label", "outcome", "pattern", "sample_n"]
    ]

    observed = actual_sample_summary.sort_values(
        ["label", "outcome", "pattern"]
    ).reset_index(drop=True)

    expected = expected_sample_summary.sort_values(
        ["label", "outcome", "pattern"]
    ).reset_index(drop=True)

    if not observed.equals(expected):
        raise RuntimeError("V2 manifest sample counts failed")

    print("\nSample rows:", len(manifest))
    print("Strata:", len(summary))
    print("Unique row indices:", manifest["row_index"].nunique())
    print("Unique per-stratum seeds:", manifest["sampling_seed"].nunique())

    print("\n========== WRITE NEW V2 ARTIFACTS ==========")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    manifest_path = OUTPUT_DIR / "manifest.parquet"
    summary_path = OUTPUT_DIR / "strata_summary.csv"
    metadata_path = OUTPUT_DIR / "sampling_metadata.json"

    manifest.to_parquet(manifest_path, index=False)
    summary.to_csv(summary_path, index=False)

    # Read-back verification.
    saved_manifest = pd.read_parquet(manifest_path)

    if len(saved_manifest) != len(manifest):
        raise RuntimeError("Saved manifest row count mismatch")

    if not np.array_equal(
        saved_manifest["row_index"].to_numpy(dtype=np.int64),
        manifest["row_index"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("Saved manifest row-index mismatch")

    if not np.array_equal(
        saved_manifest["sampling_seed"].to_numpy(dtype=np.int64),
        manifest["sampling_seed"].to_numpy(dtype=np.int64),
    ):
        raise RuntimeError("Saved manifest seed mismatch")

    # Confirm none of the previous artifacts changed.
    old_hashes_after = {
        str(path): sha256_file(path) for path in old_artifacts
    }

    if old_hashes_before != old_hashes_after:
        raise RuntimeError("A previous artifact changed unexpectedly")

    script_path = Path(__file__).resolve()

    metadata = {
        "schema_version": "2.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Reproducible outcome- and composite-stratified SHAP sample",
        "source_partition": "validation_unique",
        "source_rows": len(source),
        "prediction_rows": len(pred),
        "test_partition_accessed": False,
        "model_retrained": False,
        "shap_extracted": False,
        "threshold": THRESHOLD,
        "threshold_note": (
            "No-Port Unique validation threshold previously selected "
            "at target 1% validation FPR; not an independent test threshold."
        ),
        "sample_limit_per_stratum": SAMPLE_LIMIT,
        "root_seed": ROOT_SEED,
        "seed_derivation": (
            "SHA-256 of compact UTF-8 JSON "
            "[root_seed,label,outcome,pattern]; "
            "first 8 digest bytes interpreted big-endian and masked to 63 bits."
        ),
        "rng": "numpy.random.Generator(numpy.random.PCG64(stratum_seed))",
        "selection": (
            "Candidate row indices are np.flatnonzero(mask); "
            "choice(size=min(64,population_n), replace=False); "
            "selected indices sorted ascending."
        ),
        "stratum_order": (
            "Pandas groupby sorted by label, outcome, composite boolean; "
            "each stratum seed is independently derived, so iteration "
            "order does not affect its selection."
        ),
        "strata": len(summary),
        "sampled_rows": len(manifest),
        "composite_definition": [
            "Total Length of Fwd Packets == 0",
            "Total Length of Bwd Packets == 0",
            "Total Fwd Packets > 0",
            "Total Backward Packets == 0",
            "Flow Bytes/s == 0",
            "Flow Packets/s > 0",
            "Fwd Packet Length Max == 0",
            "Bwd Packet Length Max == 0",
            "Destination Port == 80",
            "ACK Flag Count == 1",
            "SYN Flag Count == 0",
            "FIN Flag Count == 0",
            "RST Flag Count == 0",
            "PSH Flag Count == 0",
        ],
        "interpretation_note": (
            "Destination Port is used only to define the descriptive "
            "composite subgroup. It is excluded from this No-Port model."
        ),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "python_version": sys.version,
        "script_path": str(script_path),
        "script_sha256": sha256_file(script_path),
        "input_files": {
            "validation_unique": file_metadata(SOURCE_PATH),
            "validation_unique_predictions": file_metadata(PRED_PATH),
        },
        "previous_artifacts_sha256_before_and_after": old_hashes_after,
        "new_artifacts_sha256": {
            str(manifest_path): sha256_file(manifest_path),
            str(summary_path): sha256_file(summary_path),
        },
        "outputs": {
            "manifest": str(manifest_path),
            "summary": str(summary_path),
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("Manifest:", manifest_path)
    print("Summary:", summary_path)
    print("Metadata:", metadata_path)
    print("Previous artifacts unchanged: PASS")
    print("Read-back verification: PASS")
    print("TEST PARTITION ACCESSED: NO")
    print("MODEL RETRAINED: NO")
    print("SHAP EXTRACTED: NO")
    print("FILES OUTSIDE V2 OUTPUT MODIFIED: script only")


if __name__ == "__main__":
    main()
