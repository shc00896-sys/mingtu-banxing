from pathlib import Path
from itertools import combinations
import hashlib, json, wave

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text("utf8"))
sources = json.loads((root / "sources.json").read_text("utf8"))
digests = {}
for s in sources:
    with wave.open(str(root / "clips" / (s["id"] + ".wav"))) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        digests[s["id"]] = hashlib.sha256(f.readframes(f.getnframes())).hexdigest()
sets = {
    k: {digests[r["clip"]] for r in manifest if r["split"] == k and r["clip"]}
    for k in ("train", "validation", "test")
}
for a, b in combinations(sets, 2):
    assert not sets[a] & sets[b], (a, b)
voices = {
    k: sorted({r["voice"] for r in manifest if r["split"] == k and r["clip"]})
    for k in sets
}
assert not set(voices["test"]) & set(voices["train"] + voices["validation"])
(root / "音源核验.json").write_text(
    json.dumps(
        dict(
            voices=voices,
            unique_pcm_counts={k: len(s) for k, s in sets.items()},
            source_pcm_sha256=digests,
        ),
        indent=1,
    ),
    "utf8",
)
print(voices, {k: len(s) for k, s in sets.items()})
