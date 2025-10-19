# quick import checker for app_opencv.py
import re, importlib, sys
from pathlib import Path
p = Path('app_opencv.py').read_text(encoding='utf-8')
mods = []
for m in re.finditer(r'^\s*(?:from\s+([^\s]+)\s+import|import\s+([^\s,]+))', p, re.M):
    if m.group(1):
        mods.append(m.group(1).split('.')[0])
    elif m.group(2):
        parts = [x.strip() for x in m.group(2).split(',')]
        mods.extend([x.split('.')[0] for x in parts])

# preserve order
seen = set()
unique = []
for m in mods:
    if m and m not in seen:
        seen.add(m)
        unique.append(m)

print('Detected imports:', unique)
ok = []
fail = []
for mod in unique:
    try:
        importlib.import_module(mod)
        print(f'IMPORT_OK: {mod}')
        ok.append(mod)
    except Exception as e:
        print(f'IMPORT_FAIL: {mod}: {type(e).__name__}: {e}')
        fail.append((mod, str(e)))

print('\nSummary:')
print('OK:', ok)
print('FAIL:', [f[0] for f in fail])
sys.exit(0 if not fail else 2)
