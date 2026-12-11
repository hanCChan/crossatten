"""Compile the standalone IEEE project. Optional --redraw uses only copied CSVs."""
import argparse,json,os,subprocess,sys
from pathlib import Path
PAPER=Path(__file__).resolve().parent
def run(args):
 result=subprocess.run(args,cwd=PAPER,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
 if result.returncode:print(result.stdout[-6000:]);raise SystemExit(result.returncode)
 return result.stdout
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--redraw',action='store_true');args=parser.parse_args()
 (PAPER/'output').mkdir(exist_ok=True)
 if args.redraw:
  for name in ['draw_schematics.py','draw_results.py']:print(run([sys.executable,str(PAPER/'figure_sources'/name)]).strip())
 for doc in ['main','supplement']:
  logs=[]
  logs.append(run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory=output',doc+'.tex']))
  logs.append(run(['bibtex','output/'+doc]))
  for _ in range(2):logs.append(run(['pdflatex','-interaction=nonstopmode','-halt-on-error','-output-directory=output',doc+'.tex']))
  (PAPER/'review'/f'{doc}_build.txt').write_text('\n'.join(logs),encoding='utf-8')
  print(next(line for line in reversed(logs[-1].splitlines()) if 'Output written on' in line))
if __name__=='__main__':main()
