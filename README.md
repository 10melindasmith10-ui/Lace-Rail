# Lace Rail V2

Practice score 53.2 (5/5 cities)

The algorithm joins population peaks with a minimum spanning tree and adds loops to reduce detours and limit single points of failure. It reroutes expensive links, bends track towards residents and compares six layouts including short branches that can serve multiple neighbourhoods.

Adapting coverage targets to population concentration helped cut the most track in Warsaw, from 429.7 to 314.9 km compared with V1.

Cities with better existing coverage or redundancy than the estimates may fail a service test.

## Run

Use Python 3.12 with NumPy, SciPy and NetworkX from the [competition kit](https://github.com/LordSecretive/beat-the-slime-mould). Run `python entry.py city.json network.json` or place `entry.py` alongside the kit’s `score.py` and run `python score.py`.
