"""Case study of llm-video on one real video (YouTube swgDMpRgvkI).

Measures, from the caption track the service itself fetched and the
analysis.json it wrote:

1. proper-noun repair: precision and recall against a hand-labelled list of
   every misheard name in the transcript (GOLD below);
2. segmentation: whether the peaks of the semantic speed (Fisher-Rao arc
   length per second) fall on the chapter boundaries YouTube publishes.

The transcript is not redistributed: pass the json3 file you fetched with
`yt-dlp --sub-langs "(en)(-[A-Za-z]+)?-orig" --sub-format json3`.

    python video_case_study.py sub.en-orig.json3 analysis.json > video_case.json
"""
import json
import re
import sys

# Hand-labelled: every token of the ASR track that is a misheard proper noun,
# with the name it stands for and whether that name is spelled in the video's
# own metadata (title, tags, chapter titles) - the only lexicon the service
# is allowed to use.
GOLD = {
    "Drack": ("Dirac", True), "Durac": ("Dirac", True), "Draq": ("Dirac", True),
    "Derak": ("Dirac", True), "Derek": ("Dirac", True), "Dra": ("Dirac", True),
    "Dak": ("Dirac", True), "Fineman": ("Feynman", True), "Steven": ("Stephen", True),
    "Boore": ("Bohr", True), "Neils": ("Niels", True), "Pley": ("Pauli", True),
    "Pi": ("Pauli", True), "Wulfgang": ("Wolfgang", True), "Bourne": ("Born", True),
    "Piles": ("Peierls", True), "Aarinfest": ("Ehrenfest", False),
    "Gotfried": ("Gottfried", False), "Elsasa": ("Elsasser", False),
    "Elsassa": ("Elsasser", False), "Gottingham": ("Gottingen", False),
}


def tokens(text):
    for raw in text.split():
        core = re.sub(r"^[^A-Za-z]+|[^A-Za-z']+$", "", raw)
        core = re.sub(r"'s$", "", core)
        if core:
            yield core


def main(json3_path, analysis_path):
    ev = json.load(open(json3_path))["events"]
    text = " ".join("".join(s.get("utf8", "") for s in e.get("segs", [])) for e in ev)
    counts = {}
    for t in tokens(text):
        if t in GOLD:
            counts[t] = counts.get(t, 0) + 1
    total = sum(counts.values())
    in_lex = sum(c for t, c in counts.items() if GOLD[t][1])

    a = json.load(open(analysis_path))
    repairs = a.get("name_repairs", [])
    fixed = sum(r["count"] for r in repairs)
    correct = sum(r["count"] for r in repairs if GOLD.get(r["heard"], (None,))[0] == r["name"])

    # segmentation: windows whose semantic speed is a local maximum above the
    # median + 2 MAD of the series, against the published chapter boundaries
    speed = a["semantic_speed"]
    win = a["windows"]
    med = sorted(speed)[len(speed) // 2]
    mad = sorted(abs(s - med) for s in speed)[len(speed) // 2]
    thr = med + 2 * 1.4826 * mad
    peaks = [i for i in range(len(speed))
             if speed[i] > thr
             and (i == 0 or speed[i] >= speed[i - 1])
             and (i == len(speed) - 1 or speed[i] >= speed[i + 1])]
    bounds = [c["start"] for c in a["chapters"][1:]]
    hit_peaks = [i for i in peaks if any(win[i]["start"] <= b <= win[i]["end"] for b in bounds)]
    found = [b for b in bounds if any(win[i]["start"] <= b <= win[i]["end"] for i in peaks)]

    out = {
        "video_id": a["video_id"], "duration_s": round(a["duration"], 1),
        "windows": len(win), "topics": [t["share"] for t in a["topics"]],
        "background_share": round(a["background_share"], 4), "embedder": a["embedder"],
        "llm_used": a["llm_used"],
        "names": {
            "misheard_tokens": total, "misheard_in_lexicon": in_lex,
            "repaired": fixed, "repaired_correctly": correct,
            "precision": correct / fixed if fixed else None,
            "recall_all": correct / total if total else None,
            "recall_in_lexicon": correct / in_lex if in_lex else None,
            "rules": len(repairs), "per_variant": counts,
        },
        "segmentation": {
            "speed_threshold": thr, "peaks": [[round(win[i]["start"], 1), round(win[i]["end"], 1), round(speed[i], 4)] for i in peaks],
            "chapter_boundaries": bounds,
            "peak_precision": len(hit_peaks) / len(peaks) if peaks else None,
            "boundary_recall": len(found) / len(bounds) if bounds else None,
        },
    }
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
