"""Run the installed local Vale rules on detex prose, preserving actual outputs."""
import json,subprocess
from pathlib import Path
PAPER=Path(__file__).resolve().parents[1]
VALE='D:/miniconda/Scripts/vale.exe'
for name in ['main','supplement']:
 result=subprocess.run(['detex','-l',name+'.tex'],cwd=PAPER,capture_output=True,text=True,encoding='utf-8',errors='replace',check=True)
 (PAPER/'review'/(name+'_english.txt')).write_text(result.stdout,encoding='utf-8')
command=[VALE,'--output=JSON','review/main_english.txt','review/supplement_english.txt']
result=subprocess.run(command,cwd=PAPER,capture_output=True,text=True,encoding='utf-8',errors='replace')
(PAPER/'review/VALE_RESULT.json').write_text(result.stdout,encoding='utf-8')
(PAPER/'review/VALE_STDERR.txt').write_text(result.stderr,encoding='utf-8')
if result.stderr:print(result.stderr)
if result.returncode not in (0,1):raise SystemExit(result.returncode)
print('Vale exit:',result.returncode);print(result.stdout[:2500])
