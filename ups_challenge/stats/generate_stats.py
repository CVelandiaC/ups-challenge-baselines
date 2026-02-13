import json
from collections import defaultdict
from tqdm import tqdm


LID_TOTAL = 2174315
VAD_TOTAL = 2457401

if __name__ == "__main__":
    # get stats for LID dataset
    lid_ids = defaultdict(int)
    audios_per_lang = defaultdict(int)
    lid_total = 0
    with open("data/lang_id_results.jsonl", "r") as f:
        for line in tqdm(f, total=LID_TOTAL, desc="Processing LID results"):
            if not line.strip():
                continue
            line = json.loads(line)
            filepath = line["filepath"]
            lang = line["prediction"]
            # count total files
            lid_total += 1
            # count files per lang
            audios_per_lang[lang] += 1
            # count unique IDs
            lid_ids[filepath] += 1

    assert lid_total == len(lid_ids)  # no duplicates for LID dataset

    # get stats for VAD dataset
    vad_ids = defaultdict(int)
    vad_total = 0
    with open("data/vad_results.jsonl", "r") as f:
        for line in tqdm(f, total=VAD_TOTAL, desc="Processing VAD results"):
            if not line.strip():
                continue
            line = json.loads(line)
            file_id = next(iter(line))
            # count total files
            vad_total += 1
            # counte unique IDs
            vad_ids[file_id] += 1

    assert not vad_total == len(vad_ids)  # duplicates exist

    duplicated = {
        file_id: n_results for file_id, n_results in vad_ids.items() if n_results == 1
    }

    general_stats = {
        "lid_total": lid_total,
        "vad_total": vad_total,
        "vad_unique_ids": len(vad_ids),
        "elements_per_dup_vad_id": duplicated,
    }

    # output files
    with open("./stats/audios_per_lang.json", "w+") as f:
        json.dump(audios_per_lang, f)

    with open("./stats/general_stats.json", "w+") as f:
        json.dump(general_stats, f)
