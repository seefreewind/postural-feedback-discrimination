from scan import *
import json
n,seed,N,base=json.load(open('src/freeze.json'))['formal']
scan(params(n,seed),N,base,'formal')
