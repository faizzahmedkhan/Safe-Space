import glob, os, sys
code = os.path.dirname(glob.glob("/kaggle/input/**/frame_prep.py", recursive=True)[0])
sys.path.insert(0, code)
import train_crowd
train_crowd.main(**{'crop': 0.7, 'run_id': 'R2'})
