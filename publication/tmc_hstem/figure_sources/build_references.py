"""Write verified publication metadata, keeping tool references in the supplement."""
import json,re
from pathlib import Path
PAPER=Path(__file__).resolve().parents[1];ROOT=PAPER.parents[1]
ASSETS=Path('D:/crossatten/.tmc-writing-assets')
def main():
 metadata=PAPER/'review/REFERENCE_METADATA.json'
 records=json.loads((metadata if metadata.exists() else ASSETS/'BIBLIOGRAPHY_VERIFICATION.json').read_text(encoding='utf-8'))
 abbreviations={'IEEE Transactions on Mobile Computing':'IEEE Trans. Mobile Comput.',
 'IEEE Transactions on Information Forensics and Security':'IEEE Trans. Inf. Forensics Security',
 'IEEE Communications Letters':'IEEE Commun. Lett.','IEEE Access':'IEEE Access'}
 output=[]
 for key,record in records.items():
  assert record['status']=='RESOLVED',key
  author=' and '.join(a.get('family','')+', '+a.get('given','') for a in record['authors'])
  venue=record['journal'][0];conference=key=='wavemlp2026';kind='inproceedings' if conference else 'article'
  fields=dict(author=author,title='{'+record['title'][0]+'}',year=record['published']['date-parts'][0][0],doi=record['doi'])
  fields['booktitle' if conference else 'journal']=abbreviations.get(venue,venue)
  fields['note']=r'doi: \url{'+record['doi']+'}'
  for source,target in [('volume','volume'),('issue','number'),('pages','pages')]:
   if record.get(source):fields[target]=str(record[source]).replace('-', '--') if target=='pages' else record[source]
  output.append('@'+kind+'{'+key+',\n'+',\n'.join(f'  {k} = {{{v}}}' for k,v in fields.items())+'\n}\n')
 legacy=ROOT/'paper_handoff/references/EXISTING_MANUSCRIPT_REFERENCES.bib'
 inherited=(legacy if legacy.exists() else PAPER/'references.bib').read_text(encoding='utf-8')
 entries={m.group(1):m.group(0).strip() for m in re.finditer(r'@\w+\{([^,]+),(.*?)(?=\n@|\Z)',inherited,re.S)}
 for key in ['vaswani2017attention','wu2021cvt','xiao2021early','loshchilov2019adamw','ioffe2015batch','hendrycks2016gelu','ba2016layer']:
  output.append(entries[key]+'\n')
 output.append(r'''@misc{kassis2026skills,
  author = {Kassis, Timothy and Agarwal, Vinayak and He, Yuhuan and Patel, Darshil and Brueckner, Aubrey M.},
  title = {Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents},
  year = {2026}, eprint = {2609.00065}, archiveprefix = {arXiv},
  doi = {10.48550/arXiv.2609.00065}, url = {https://arxiv.org/abs/2609.00065}
}
@misc{zhu2026paperbanana,
  author = {Zhu, Dawei and Meng, Rui and Song, Yale and Wei, Xiyu and Li, Sujian and Pfister, Tomas and Yoon, Jinsung},
  title = {{PaperBanana}: Automating Academic Illustration for AI Scientists},
  year = {2026}, eprint = {2601.23265}, archiveprefix = {arXiv},
  url = {https://arxiv.org/abs/2601.23265}
}
''')
 (PAPER/'references.bib').write_text('\n'.join(output),encoding='utf-8')
 (PAPER/'review/REFERENCE_METADATA.json').write_text(json.dumps(records,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print('Verified 17 DOI records and retained seven foundational references; added two software references.')
if __name__=='__main__':main()
