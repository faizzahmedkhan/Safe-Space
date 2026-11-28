"""Print the tail of a kernel's log:  python3 klog.py <slug> [chars]"""
import json, os, subprocess, sys
s = subprocess.run([os.path.expanduser("~/.local/kaggle-env/bin/kaggle"), "kernels", "logs", "faizzahmedkhan/safespace-" + sys.argv[1]], capture_output=True, text=True).stdout
try:
    s = "".join(x["data"] for x in json.loads(s[: s.rfind("]") + 1]))
except Exception:
    pass
lines = [l for l in s.splitlines() if not any(k in l for k in ("SyntaxWarning", "re.sub(", "nbconvert", "NbConvert", "[mpeg4", "mistune"))]
print("\n".join(lines)[-int(sys.argv[2] if len(sys.argv) > 2 else 3000):])
