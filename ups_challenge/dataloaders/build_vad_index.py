import json
from collections import Counter
from dataclasses import dataclass

from tqdm import tqdm

from ups_challenge.dataloaders.vad_context_manager import VADContextManager, AccessType

LID_TOTAL = 2174315
VAD_TOTAL = 2457401


@dataclass
class TimestampInfo:
    start: int
    end: int


@dataclass
class VADElement:
    timestamps = list[TimestampInfo]
    duration: float
    tar_number: str


def vad_metrics(segments: list[TimestampInfo], total_duration: float, sr: int = 16000):
    """Build metrics for VAD results"""
    if not segments:
        return {"voice_activity": False}

    durations = [(s["end"] - s["start"]) / sr for s in segments]
    gaps = [
        (segments[i + 1]["start"] - segments[i]["end"]) / sr
        for i in range(len(segments) - 1)
    ]
    spoken = sum(durations)
    return {
        "voice_activity": True,
        "n_segments": len(segments),
        "total_spoken_s": spoken,
        "speech_ratio": spoken / (total_duration) if total_duration else 0,
        "avg_segment_s": spoken / len(durations) if durations else 0,
        "max_segment_s": max(durations) if durations else 0,
        "min_segment_s": min(durations) if durations else 0,
        "avg_gap_s": sum(gaps) / len(gaps) if gaps else 0,
        "max_gap_s": max(gaps) if gaps else 0,
    }


def simple_lid_index(lid_path):
    """Alternative method to create LID index
    Leaves file IDs with same format they appear with on VAD data
    doesn't store pkl but returns the index directly

    """
    lid_index = {}
    with open(lid_path, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=LID_TOTAL, desc="Creating LID index"):
            if not line.strip():
                continue
            obj = json.loads(line)
            tar_number = obj["tar_number"]
            filename = obj["filepath"][len("/data/") :].rsplit(".", 1)[0]
            lang = obj["prediction"]
            lid_index[(tar_number, filename)] = lang

    return lid_index


def build_vad_index(lid_path, vad_path: str = "./data"):
    lid_index = simple_lid_index(lid_path)
    # tracker of LID entries that matched VAD entry
    lid_match_counts = Counter()
    # tracker of VAD entries that
    # didn't have corresponding LID entry
    vad_no_match = []

    vad_index = {}
    with VADContextManager(access_type=AccessType.DISK, location=vad_path) as f:
        for line in tqdm(f, total=VAD_TOTAL, desc="Creating VAD index"):
            line: dict[str, VADElement] = json.loads(line)
            # get k, v
            obj_name = next(iter(line))
            obj = line[obj_name]
            # access values inside VADElement
            timestamps = obj["timestamps"]
            duration = obj["duration"]
            tar_number = obj["tar_number"]
            # generate metrics and id
            metrics = vad_metrics(timestamps, duration)
            obj_full_id = (tar_number, obj_name)
            lang = lid_index.get(obj_full_id, False)
            if not lang:
                vad_no_match.append(obj_full_id)
            else:
                lid_match_counts[obj_full_id] += 1
            final_obj = {
                "total_duration": duration,
                "vad_metrics": metrics,
                "lang": lang,
            }
            vad_index[(tar_number, obj_name)] = final_obj

    # analyze matches
    lid_no_match = set(lid_index.keys()) - set(lid_match_counts.keys())
    lid_multi_match = {k: v for k, v in lid_match_counts.items() if v > 1}

    return vad_index, lid_match_counts, vad_no_match, lid_no_match, lid_multi_match
