"""Rebuild B from A's supplied handoff, in order."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
for command in (['read_for_B.py'],['member_b.py','val'],['member_b.py','test'],['audit.py'],['build_site.py']):
    subprocess.run([sys.executable,*command],cwd=root,check=True)
print('Open',root/'index.html')
