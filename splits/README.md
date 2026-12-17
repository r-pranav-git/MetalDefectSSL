# Frozen data split

Every manuscript experiment on NEU uses a single frozen partition (random seed 42):

| Partition | Images | Source |
|---|---:|---|
| Training | 1,151 | Official NEU-DET training directory |
| Internal test | 288 (48 per class) | Official NEU-DET training directory |
| Validation | 360 (60 per class) | Official NEU-DET validation directory |

`patches_105.jpg` is a byte-identical copy of `patches_101.jpg` and is excluded, which leaves 1,799 images.

SHA-256 of the ordered split manifest (from `json.dumps({partition: [filenames]}, sort_keys=True)`):

```
31aa935d6ccb2609aba2ae053d07432a2902287a35e46e3cc4eeb9276a8dca2e
```

**Status: `splits.json` is awaiting upload.** It should be copied unchanged from
`METALYX 2.0/QNN_outputs/METALYX_QNN_corrected_20261120_094405/audit/splits.json`, then saved here as `neu_seed42_splits.json`. Its hash can be checked with:

```python
import json, hashlib
seed = json.load(open('splits/neu_seed42_splits.json'))['42']
name = lambda r: (r if isinstance(r, str) else next(r[k] for k in ['filename','file','path','image','name'] if isinstance(r.get(k), str))).split('/')[-1]
names = {p: [name(r) for r in seed[p]] for p in ['train', 'test', 'official_val']}
print(hashlib.sha256(json.dumps(names, sort_keys=True).encode()).hexdigest())
```
