"""PCAP -> CSV generator (window=10) using Feature_extraction_v2.

Folder convention (same as your current pipeline):
  ./pcaps/<ATTACK_TYPE>/*.pcap

Output:
  For each input pcap: <pcap_path>.csv
  Adds two label columns:
    - Label: string (attack type)
    - is_attack: 0 for Benign/Normal, 1 otherwise

This keeps the original 'split with tcpdump then parallel extract' workflow,
but you can disable splitting for maximum context-feature quality.
"""

from __future__ import annotations

import glob
import os
import shlex
import time
import warnings
from multiprocessing import Process

import pandas as pd
from tqdm import tqdm

from Feature_extraction import Feature_extraction


warnings.filterwarnings("ignore")


BENIGN_NAMES = {"Benign", "Normal", "benign", "normal"}


def infer_label(pcap_path: str):
    """Return (Label, is_attack)."""
    attack_type = os.path.basename(os.path.dirname(pcap_path))
    label = attack_type
    is_attack = 0 if attack_type in BENIGN_NAMES else 1
    return label, is_attack


def clean_dir(dir_path: str):
    """Delete all files in a directory (keep directory)."""
    if not os.path.isdir(dir_path):
        return
    for f in os.listdir(dir_path):
        fp = os.path.join(dir_path, f)
        try:
            if os.path.isfile(fp) or os.path.islink(fp):
                os.remove(fp)
        except Exception:
            pass


def extract_one_pcap(
    pcap_file: str,
    *,
    use_split: bool = True,
    subfiles_size_mb: int = 10,
    n_threads: int = 8,
    split_directory: str = "split_temp",
    destination_directory: str = "output",
):
    label, is_attack = infer_label(pcap_file)

    print("\n====================================================")
    print(f"PCAP: {pcap_file}")
    print(f"Label={label}  is_attack={is_attack}")

    os.makedirs(split_directory, exist_ok=True)
    os.makedirs(destination_directory, exist_ok=True)

    clean_dir(split_directory)
    clean_dir(destination_directory)

    # Output
    out_csv = pcap_file + ".csv"

    if not use_split:
        fe = Feature_extraction()
        ok = fe.pcap_evaluation(pcap_file, os.path.join(destination_directory, "one"))
        if not ok:
            print("[!] extraction failed")
            return None
        d = pd.read_csv(os.path.join(destination_directory, "one.csv"))
        d["Label"] = label
        d["is_attack"] = int(is_attack)
        d.to_csv(out_csv, index=False)
        print(f"[OK] Output CSV: {out_csv}")
        clean_dir(destination_directory)
        return out_csv

    print(">>>> 1. splitting the .pcap file (tcpdump -C)")
    cmd = (
        f"tcpdump -r {shlex.quote(pcap_file)} "
        f"-w {shlex.quote(os.path.join(split_directory, 'split_temp'))} "
        f"-C {int(subfiles_size_mb)}"
    )
    os.system(cmd)

    subfiles = sorted(os.listdir(split_directory))
    if not subfiles:
        print("[!] No split files generated. Check tcpdump / permissions.")
        return None

    print(">>>> 2. Converting split pcaps -> csv parts")
    errors = 0

    subfiles_threadlist = [subfiles[i : i + n_threads] for i in range(0, len(subfiles), n_threads)]
    for f_list in tqdm(subfiles_threadlist):
        processes = []
        for f in f_list:
            fe = Feature_extraction()
            subpcap_file = os.path.join(split_directory, f)
            out_csv_part = os.path.join(destination_directory, f.split(".")[0])
            p = Process(target=fe.pcap_evaluation, args=(subpcap_file, out_csv_part))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

    print(">>>> 3. Removing split pcaps")
    for sf in subfiles:
        try:
            os.remove(os.path.join(split_directory, sf))
        except Exception:
            pass

    print(">>>> 4. Merging csv parts")
    csv_subfiles = sorted(os.listdir(destination_directory))
    mode = "w"
    for f in tqdm(csv_subfiles):
        try:
            part_path = os.path.join(destination_directory, f)
            d = pd.read_csv(part_path)
            d["Label"] = label
            d["is_attack"] = int(is_attack)
            d.to_csv(out_csv, header=(mode == "w"), index=False, mode=mode)
            mode = "a"
        except Exception:
            errors += 1

    print(">>>> 5. Removing csv parts")
    for cf in tqdm(csv_subfiles):
        try:
            os.remove(os.path.join(destination_directory, cf))
        except Exception:
            pass

    print(f"done! ({pcap_file}), total_errors={errors}")
    print(f"[OK] Output CSV: {out_csv}")
    return out_csv


if __name__ == "__main__":
    start = time.time()
    print("========== CIC IoT feature extraction (v2, window=10) ==========")

    pcap_root = "./pcaps"
    pcapfiles = sorted(glob.glob(os.path.join(pcap_root, "**", "*.pcap"), recursive=True))
    if not pcapfiles:
        print(f"[!] No pcap found under {pcap_root}/**/*.pcap")
        raise SystemExit(1)

    # Tune these if needed
    USE_SPLIT = True  # set False if you want best context-feature quality (slower)
    SUBFILES_SIZE_MB = 10
    N_THREADS = 8

    for pcap_file in pcapfiles:
        lstart = time.time()
        extract_one_pcap(
            pcap_file,
            use_split=USE_SPLIT,
            subfiles_size_mb=SUBFILES_SIZE_MB,
            n_threads=N_THREADS,
            split_directory="split_temp",
            destination_directory="output",
        )
        print(f"[TIME] {pcap_file}: {round(time.time() - lstart, 2)}s")

    print(f"\nElapsed Time = {round(time.time() - start, 2)}s")
