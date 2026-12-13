"""Network weights: the list of required files and the check of their checksums."""

import csv
from pathlib import Path

from image_info import file_checksum
from settings import DL_TRACK_APONEUROSIS, DL_TRACK_FASCICLE, NETWORKS, WEIGHTS


def required_files():
    """{file name: (bytes, checksum)}"""
    with open(Path(__file__).with_name("weights.csv"), newline="") as f:
        return {row["file"]: (int(row["bytes"]), row["sha256"]) for row in csv.DictReader(f)}


def check_weights():
    """(missing files, files with a wrong size or checksum)"""
    missing, wrong = [], []
    for name, (size, checksum) in required_files().items():
        path = WEIGHTS / name
        if not path.exists():
            missing.append(name)
        elif path.stat().st_size != size or file_checksum(path) != checksum:
            wrong.append(name)
    return missing, wrong


def weight_key(*names):
    """Short identifier of one or more weight files for the cache."""
    files = required_files()
    return "-".join(files[name][1][:8] for name in names)


def network_file(network):
    assert network in NETWORKS
    return f"{network}.pth"


def resnet34_files(name):
    return f"resnet34_{name}_aponeurosis.pt", f"resnet34_{name}_fascicle.pt"


def dl_track_files():
    return tuple(f"{file}.onnx" for file in (DL_TRACK_APONEUROSIS, *DL_TRACK_FASCICLE.values()))
