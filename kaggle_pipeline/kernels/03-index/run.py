import glob, os, sys
code = os.path.dirname(glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)[0])
sys.path.insert(0, code)
import subprocess
subprocess.run("pip install -q ultralytics", shell=True, check=True)
import index
index.main(limit=None)
