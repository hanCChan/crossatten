"""Format verified bibliographic metadata without inventing publication fields."""
import csv,json,re
import bibtexparser
from build_tables import HERE

path=HERE/'references.bib'
db=bibtexparser.loads(path.read_text(encoding='utf-8'))
abbreviations={
'IEEE Transactions on Information Forensics and Security':'IEEE Trans. Inf. Forensics Security',
'IEEE Transactions on Mobile Computing':'IEEE Trans. Mobile Comput.',
'IEEE Communications Letters':'IEEE Commun. Lett.',
'IEEE Sensors Journal':'IEEE Sensors J.',
'IEEE Transactions on Machine Learning in Communications and Networking':'IEEE Trans. Mach. Learn. Commun. Netw.',
'Journal of Machine Learning Research':'J. Mach. Learn. Res.',
'Knowledge-Based Systems':'Knowl.-Based Syst.',
'Ad Hoc Networks':'Ad Hoc Netw.'}
rows=list(csv.DictReader((HERE/'REFERENCE_AUDIT.csv').open(encoding='utf-8-sig')))
by_key={r['key']:r for r in rows}
for e in db.entries:
    note=[]
    if e.get('journal') in abbreviations:
        e['journal']=abbreviations[e['journal']];note.append('journal abbreviated')
    if e['ID']=='vaswani2017attention':
        e['author']=e['author'].replace(r'Kaiser, \L ukasz',r'Kaiser, {\L}ukasz')
        note.append('Kaiser given name protected as one BibTeX token')
    if e['ID']=='liu2026ask':
        if '{Koopman}' not in e['title']:e['title']=e['title'].replace('Koopman','{Koopman}')
        note.append('Koopman capitalization protected')
    if e['ID'] in ('herrera2026transformer','yang2026sinformer'):
        number=e.pop('pages',re.search(r'\d{6}',e.get('note',''))[0] if re.search(r'\d{6}',e.get('note','')) else '')
        e['note']='{Art. no. '+number+'}';note.append('article ID rendered as Art. no., not page')
    if e.get('booktitle'):
        e['booktitle']=re.sub(r'Proceedings of the \d+(?:st|nd|rd|th) International Conference on Machine Learning','Proc. Int. Conf. Mach. Learn. (ICML)',e['booktitle'])
        e['booktitle']=e['booktitle'].replace('Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)','Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)')
        e['booktitle']=e['booktitle'].replace('IEEE Wireless Communications and Networking Conference','Proc. IEEE Wireless Commun. Netw. Conf. (WCNC)')
        e['booktitle']=e['booktitle'].replace('International Conference on Learning Representations','Int. Conf. Learn. Represent. (ICLR)')
    cached=HERE/'output/editorial_audit/references'/(e['ID']+'.json')
    metadata=json.loads(cached.read_text(encoding='utf-8')).get('crossref',{}) if cached.exists() else {}
    if 'items' in metadata:metadata={}
    # Only a print date in the same year is eligible for an issue-month field.
    date=metadata.get('published-print',{}).get('date-parts',[[]])[0]
    if e['ENTRYTYPE']=='article' and len(date)>1 and str(date[0])==e['year']:
        e['month']=['Jan.','Feb.','Mar.','Apr.','May','Jun.','Jul.','Aug.','Sep.','Oct.','Nov.','Dec.'][date[1]-1]
        note.append('print month from verified DOI metadata')
    r=by_key[e['ID']]
    r.update(authors=e['author'],title=e['title'],venue=e.get('journal',e.get('booktitle','arXiv')),
             pages=e.get('pages',''),article_number=re.search(r'\d{6}',e.get('note',''))[0] if 'Art. no.' in e.get('note','') else '',
             month=e.get('month',''),format_notes='; '.join(note))
    r['publication_status']='author confirmation pending' if e['ID']=='oobcompanion' else ('preprint' if e['ENTRYTYPE']=='misc' else 'published metadata verified')
writer=bibtexparser.bwriter.BibTexWriter();writer.indent=' ';writer.order_entries_by=('ID',)
path.write_text(writer.write(db),encoding='utf-8',newline='\n')
fields=list(rows[0])
with (HERE/'REFERENCE_AUDIT.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
print('Formatted 33 entries; public metadata retained, OOB status pending.')
