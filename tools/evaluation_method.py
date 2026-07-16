#!/usr/bin/env python
import argparse
import os
import re
import sys
from ast import arg
from time import time

import numpy as np
import pandas as pd

from lvos.evaluation import LVOSEvaluation as LVOSEvaluation_SP
from lvos.evaluation_mp import LVOSEvaluation as LVOSEvaluation_MP
from lvos.evaluation_mt import LVOSEvaluation as LVOSEvaluation_MT

default_lvos_path = None

time_start = time()
parser = argparse.ArgumentParser()
parser.add_argument(
    "--lvos_path",
    type=str,
    help="Path to the LVOS folder containing the JPEGImages, Annotations, "
    "ImageSets, Annotations_unsupervised folders",
    required=False,
    default=default_lvos_path,
)
parser.add_argument(
    "--set", type=str, help="Subset to evaluate the results", default="valid"
)
parser.add_argument(
    "--mp_nums",
    type=int,
    default=64,
    help="Multiple process numbers",
)
parser.add_argument(
    "--m_class",
    type=str,
    default="mp",
    help="Multiple processing or multiple threads.",
    choices=["mp", "mt"],
)
parser.add_argument(
    "--use_cache",
    action="store_true",
    help="Whether to use cached file to speed up evalution. Recommend to set it to true to save time.",
    default=False,
)
parser.add_argument(
    "--task",
    type=str,
    help="Task to evaluate the results",
    default="semi-supervised",
    choices=["semi-supervised", "unsupervised_multiple", "unsupervised_single"],
)
parser.add_argument(
    "--results_path",
    type=str,
    help="Path to the folder containing the sequences folders",
    required=True,
)
args, _ = parser.parse_known_args()


def _safe_mean(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan")
    return float(np.mean(values))


def _format_float(value):
    if np.isnan(value):
        return "nan"
    return f"{value:.6f}"


def _sequence_to_video_name(sequence_name):
    """Per-object rows are saved as '<video>_<object_index>'."""
    match = re.match(r"^(.*)_\d+$", str(sequence_name))
    if match:
        return match.group(1)
    return str(sequence_name)


def _read_video_list(path):
    if not path or not os.path.exists(path):
        return set(), None
    with open(path, "r") as f:
        videos = {line.strip() for line in f if line.strip()}
    return videos, path


def _read_unseen_videos(lvos_path):
    # Match the evaluator's default behavior first: non-codalab mode reads
    # ./unseen_videos.txt from the current working directory.
    videos, source = _read_video_list("./unseen_videos.txt")
    if source is not None:
        return videos, source
    if lvos_path:
        return _read_video_list(os.path.join(lvos_path, "unseen_videos.txt"))
    return set(), None


def _print_eval_breakdown(table_g, table_seq, lvos_path):
    required_seq_cols = {"Sequence", "J-Mean", "F-Mean"}
    required_global_cols = {
        "J&F-Mean",
        "J-seen-Mean",
        "J-unseen-Mean",
        "F-seen-Mean",
        "F-unseen-Mean",
    }

    print("\n---------------- LVOS evaluator breakdown ----------------")

    if required_seq_cols.issubset(set(table_seq.columns)):
        all_j = _safe_mean(table_seq["J-Mean"].to_numpy())
        all_f = _safe_mean(table_seq["F-Mean"].to_numpy())
        all_jf = (all_j + all_f) / 2.0
        video_names = [_sequence_to_video_name(x) for x in table_seq["Sequence"]]
        evaluated_videos = set(video_names)

        unseen_videos, unseen_source = _read_unseen_videos(lvos_path)
        unseen_hit_videos = evaluated_videos & unseen_videos
        unseen_obj_count = sum(1 for x in video_names if x in unseen_videos)
        seen_hit_videos = evaluated_videos - unseen_videos
        seen_obj_count = sum(1 for x in video_names if x not in unseen_videos)

        print("All-object mean:")
        print(f"  J:   {_format_float(all_j)}")
        print(f"  F:   {_format_float(all_f)}")
        print(f"  J&F: {_format_float(all_jf)}")
        print("Seen/unseen evaluated hits:")
        print(
            f"  unseen videos: {len(unseen_hit_videos)}; "
            f"unseen objects: {unseen_obj_count}"
        )
        print(
            f"  seen videos:   {len(seen_hit_videos)}; "
            f"seen objects:   {seen_obj_count}"
        )
        if unseen_source is None:
            print("  unseen split source: NOT FOUND")
        else:
            print(f"  unseen split source: {unseen_source}")
    else:
        missing = sorted(required_seq_cols - set(table_seq.columns))
        print(f"All-object mean: unavailable; missing columns: {missing}")

    if required_global_cols.issubset(set(table_g.columns)):
        row = table_g.iloc[0]
        print("Balanced seen/unseen:")
        print(f"  Js:  {_format_float(float(row['J-seen-Mean']))}")
        print(f"  Fs:  {_format_float(float(row['F-seen-Mean']))}")
        print(f"  Ju:  {_format_float(float(row['J-unseen-Mean']))}")
        print(f"  Fu:  {_format_float(float(row['F-unseen-Mean']))}")
        print(f"  J&F: {_format_float(float(row['J&F-Mean']))}")
    else:
        missing = sorted(required_global_cols - set(table_g.columns))
        print(f"Balanced seen/unseen: unavailable; missing columns: {missing}")

if args.mp_nums <= 1:
    args.mp_nums = 1
    LVOSEvaluation = LVOSEvaluation_SP
    print(f"Evaluating with single processing.")
else:
    if args.m_class == "mp":
        LVOSEvaluation = LVOSEvaluation_MP
        print(f"Evaluating with multiple processing with {args.mp_nums} processes.")
    else:
        LVOSEvaluation = LVOSEvaluation_MT
        print(f"Evaluating with multiple threads with {args.mp_nums} threads.")


csv_name_global = f"global_results-{args.set}.csv"
csv_name_per_sequence = f"per-sequence_results-{args.set}.csv"

# Check if the method has been evaluated before, if so read the results, otherwise compute the results
csv_name_global_path = os.path.join(args.results_path, csv_name_global)
csv_name_per_sequence_path = os.path.join(args.results_path, csv_name_per_sequence)
if os.path.exists(csv_name_global_path) and os.path.exists(csv_name_per_sequence_path):
    print("Using precomputed results...")
    table_g = pd.read_csv(csv_name_global_path)
    table_seq = pd.read_csv(csv_name_per_sequence_path)
else:
    print(f"Evaluating sequences for the {args.task} task...")
    # Create dataset and evaluate
    if args.mp_nums <= 1:
        dataset_eval = LVOSEvaluation(
            lvos_root=args.lvos_path,
            task=args.task,
            gt_set=args.set,
            use_cache=args.use_cache,
        )
    else:
        dataset_eval = LVOSEvaluation(
            lvos_root=args.lvos_path,
            task=args.task,
            gt_set=args.set,
            mp_procs=args.mp_nums,
            use_cache=args.use_cache,
        )

    metrics_res, metrics_res_seen, metrics_res_unseen = dataset_eval.evaluate(
        args.results_path
    )
    J, F, V = metrics_res["J"], metrics_res["F"], metrics_res["V"]
    J_seen, F_seen, V_seen = (
        metrics_res_seen["J"],
        metrics_res_seen["F"],
        metrics_res_seen["V"],
    )
    J_unseen, F_unseen, V_unseen = (
        metrics_res_unseen["J"],
        metrics_res_unseen["F"],
        metrics_res_unseen["V"],
    )

    # Generate dataframe for the general results
    if (
        args.task == "semi-supervised"
        or args.task == "unsupervised_multiple"
        or args.task == "unsupervised_single"
    ):
        g_measures = [
            "J&F-Mean",
            "J-Mean",
            "J-seen-Mean",
            "J-unseen-Mean",
            "F-Mean",
            "F-seen-Mean",
            "F-unseen-Mean",
            "V-Mean",
            "V-seen-Mean",
            "V-unseen-Mean",
        ]
        final_mean = (
            (np.mean(J_seen["M"]) + np.mean(F_seen["M"]))
            + (np.mean(J_unseen["M"]) + np.mean(F_unseen["M"]))
        ) / 4.0
        g_res = np.array(
            [
                final_mean,
                (np.mean(J_seen["M"]) + np.mean(J_unseen["M"])) / 2,
                np.mean(J_seen["M"]),
                np.mean(J_unseen["M"]),
                (np.mean(F_seen["M"]) + np.mean(F_unseen["M"])) / 2,
                np.mean(F_seen["M"]),
                np.mean(F_unseen["M"]),
                (np.mean(V_seen["M"]) + np.mean(V_unseen["M"])) / 2,
                np.mean(V_seen["M"]),
                np.mean(V_unseen["M"]),
            ]
        )
    else:
        raise NotImplementedError("Unknown task.")

    g_res = np.reshape(g_res, [1, len(g_res)])
    table_g = pd.DataFrame(data=g_res, columns=g_measures)
    with open(csv_name_global_path, "w") as f:
        table_g.to_csv(f, index=False, float_format="%.3f")
    print(f"Global results saved in {csv_name_global_path}")

    # Generate a dataframe for the per sequence results
    seq_names = list(J["M_per_object"].keys())
    seq_measures = ["Sequence", "J-Mean", "F-Mean", "V-Mean"]
    J_per_object = [J["M_per_object"][x] for x in seq_names]
    F_per_object = [F["M_per_object"][x] for x in seq_names]
    V_per_object = [V["M_per_object"][x] for x in seq_names]

    table_seq = pd.DataFrame(
        data=list(zip(seq_names, J_per_object, F_per_object, V_per_object)),
        columns=seq_measures,
    )
    with open(csv_name_per_sequence_path, "w") as f:
        table_seq.to_csv(f, index=False, float_format="%.3f")
    print(f"Per-sequence results saved in {csv_name_per_sequence_path}")

# Print the results
sys.stdout.write(
    f"--------------------------- Global results for {args.set} ---------------------------\n"
)
print(table_g.to_string(index=False))
sys.stdout.write(f"\n---------- Per sequence results for {args.set} ----------\n")
print(table_seq.to_string(index=False))
_print_eval_breakdown(table_g, table_seq, args.lvos_path)
total_time = time() - time_start
sys.stdout.write("\nTotal time:" + str(total_time))
sys.stdout.write("\n")
