import json,sys
d=sys.argv[1]
r=json.load(open(d+'/duplicates/jscpd-report.json'))
ch=json.load(open(d+'/checks.json'))['jscpd']['source_verification']['verified_existing_pairs']
ver={(p[0]['path'],p[0]['current'][0],p[1]['path'],p[1]['current'][0]) for p in ch}
for c in r['duplicates']:
    if not c.get('isNew'): continue
    a,b=c['firstFile'],c['secondFile']
    if (a['name'],a['startLoc']['line'],b['name'],b['startLoc']['line']) in ver: continue
    print('FLAGGED', c['lines'], a['name'].replace('crates/',''),a['startLoc']['line'],a['endLoc']['line'],'<->',b['name'].replace('crates/',''),b['startLoc']['line'],b['endLoc']['line'])
