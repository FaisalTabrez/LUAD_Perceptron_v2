import requests, sys

def fetch(symbol):
    try:
        res = requests.get('https://rest.ensembl.org/lookup/symbol/homo_sapiens/{}?expand=1'.format(symbol), headers={'Content-Type':'application/json'})
        if not res.ok: return
        transcripts = res.json().get('Transcript',[])
        if not transcripts: return
        best = max(transcripts, key=lambda t: t['length'])
        print("{}: {} Length: {}".format(symbol, best['id'], best['length']))
    except:
        pass

fetch('TOX3')
fetch('IGLC2')
