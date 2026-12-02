"""Leave-one-video-out evaluation for the local MediaPipe-DTW references.

Run from this repository's root with its Python environment activated:
    python evaluate_dtw.py

Each evaluated clip is removed from the reference table before prediction.
Classes with only one clip are reported as unevaluable and excluded.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from utils.dataset_utils import load_dataset, load_reference_signs
from utils.dtw import dtw_distances, rank_sign_classes


VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="evaluation_results/dtw")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    video_root = Path("data/videos")
    videos = sorted(
        path.relative_to(video_root).with_suffix("").as_posix()
        for path in video_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and "user_uploads" not in path.relative_to(video_root).parts
    )
    if not videos:
        raise SystemExit("No reference videos found in data/videos.")

    print(f"Loading/extracting MediaPipe features for {len(videos)} clips...")
    # This populates missing landmark caches once; subsequent evaluations reuse them.
    all_videos = load_dataset()
    videos = [video for video in videos if video in all_videos]
    references = load_reference_signs(videos)
    counts = references.groupby("name").size()
    eligible_labels = sorted(counts[counts >= 2].index.astype(str))
    excluded_labels = sorted(counts[counts < 2].index.astype(str))
    eligible = references[references["name"].astype(str).isin(eligible_labels)]
    if eligible.empty:
        raise SystemExit("No sign has two or more clips, so leakage-safe evaluation is not possible.")

    outcomes = []
    for row_index, sample in tqdm(eligible.iterrows(), total=len(eligible), desc="LOO evaluation"):
        # Exclude this exact clip from its own reference set.
        fold_references = eligible.drop(index=row_index).copy(deep=True)
        ranked = rank_sign_classes(dtw_distances(sample["sign_model"], fold_references))
        truth = str(sample["name"])
        prediction = ranked[0][0] if ranked else "Signe inconnu"
        top_names = [label for label, _score in ranked[:args.top_k]]
        outcomes.append({
            "video": videos[int(row_index)],
            "true_label": truth,
            "prediction": prediction,
            "correct": prediction == truth,
            "top_k_correct": truth in top_names,
            "top_matches": " | ".join(top_names),
        })

    result_table = pd.DataFrame(outcomes)
    labels = sorted(set(result_table["true_label"]) | set(result_table["prediction"]))
    confusion = pd.crosstab(result_table["true_label"], result_table["prediction"])
    confusion = confusion.reindex(index=labels, columns=labels, fill_value=0)
    per_class = []
    for label in eligible_labels:
        class_rows = result_table[result_table["true_label"] == label]
        per_class.append({
            "sign": label,
            "clips": int(counts[label]),
            "correct": int(class_rows["correct"].sum()),
            "accuracy": float(class_rows["correct"].mean()),
        })

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_table.to_csv(output / "predictions.csv", index=False)
    confusion.to_csv(output / "confusion_matrix.csv", index_label="true\\predicted")
    metrics = {
        "evaluation": "leave-one-video-out",
        "evaluated_clips": int(len(result_table)),
        "evaluated_signs": eligible_labels,
        "excluded_single_clip_signs": excluded_labels,
        "top1_accuracy": float(result_table["correct"].mean()),
        f"top{args.top_k}_accuracy": float(result_table["top_k_correct"].mean()),
        "per_sign": per_class,
        "note": "Small-sample cross-validation; clips may share signer/source conditions. Do not interpret as independent-signer generalization.",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Evaluated {len(result_table)} clips across {len(eligible_labels)} signs.")
    print(f"Top-1 accuracy: {metrics['top1_accuracy']:.1%}")
    print(f"Top-{args.top_k} accuracy: {metrics[f'top{args.top_k}_accuracy']:.1%}")
    if excluded_labels:
        print("Excluded single-clip signs: " + ", ".join(excluded_labels))
    print(f"Saved predictions, confusion matrix, and metrics to {output}")


if __name__ == "__main__":
    main()
