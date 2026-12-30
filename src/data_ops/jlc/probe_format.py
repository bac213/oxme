import json, subprocess, time
def gh(args):
    for attempt in range(4):
        p = subprocess.run(['gh'] + args, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if p.returncode == 0 and p.stdout:
            return p.stdout
        time.sleep(5)
    return ''
for repo in ['easyeda/easyeda-eprj3-format', 'easyeda/easyeda-eprj3-skill']:
    t = gh(['api', 'repos/' + repo + '/git/trees/HEAD?recursive=1'])
    try:
        paths = [x['path'] for x in json.loads(t).get('tree', [])]
    except Exception as e:
        print(repo, 'TREE ERR', str(e)[:100]); continue
    print('==', repo, 'files', len(paths))
    for p in paths[:60]:
        print('   ', p)
    for cand in ['README.md', 'readme.md', 'FORMAT.md', 'docs/README.md']:
        if cand in paths:
            raw = gh(['api', 'repos/' + repo + '/contents/' + cand, '-H', 'Accept: application/vnd.github.raw'])
            print('--- ', repo, cand, 'len', len(raw))
            print(raw[:7000])
            break
