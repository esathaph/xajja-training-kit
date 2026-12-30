"""Small rules shared by all scripts here (standard library only, so curves.py can use them in another venv)."""
import json, os


class Drop(ValueError):
    """A reason to leave ONE clip out. Any other exception has to stop the run (GPU out of memory must never look like a bad clip)."""


def refuse(msg):
    """Stop for a reason that a second try cannot cure. Exit code 2: run_train.sh does not repeat it."""
    print("REFUSED: " + msg, flush=True); raise SystemExit(2)


def outside_repo(path):
    """Audio, texts and arrays made from them must never be written into a git work tree."""
    p = os.path.abspath(os.path.expanduser(path))
    for q in (p, os.path.realpath(p)):                 # also through a link
        while q != "/":
            if os.path.exists(q + "/.git"): refuse(f"no data into a git work tree: {p}")
            q = os.path.dirname(q)
    return p


def replace(path, write):
    """write(temporary path), flush to the disk, then rename: after a power cut the file is the old one or the new one, never half of it"""
    write(path + ".tmp")
    with open(path + ".tmp", "rb+") as f: os.fsync(f.fileno())
    os.replace(path + ".tmp", path); d = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY); os.fsync(d); os.close(d)


def write_json(path, x):
    def w(p):
        with open(p, "w", encoding="utf8") as f: json.dump(x, f, ensure_ascii=False, indent=1)
    replace(path, w)


def append_log(path):
    """Open a jsonl file for adding rows. A line that a kill cut in the middle is closed first, so it cannot spoil the next row."""
    cut = os.path.exists(path) and os.path.getsize(path) and open(path, "rb").read()[-1:] != b"\n"; f = open(path, "a", encoding="utf8")
    if cut: f.write("\n")
    return f


def read_log(path):
    """Rows of a jsonl log, one per step, in order of step. When a run goes on from an older state, its steps come again: the LAST row of a step counts, and rows
    of the lost part beyond the point it has reached now are left out. Lines cut by a kill are skipped."""
    out = []
    for l in open(path, encoding="utf8"):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        while out and out[-1]["step"] >= r["step"]: out.pop()
        out.append(r)
    return out
