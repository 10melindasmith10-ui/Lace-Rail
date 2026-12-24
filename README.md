# Lace Rail

Practice score 64.6 (5/5 cities)

The algorithm connects density peaks with a minimum spanning tree and adds loops to shorten journeys and protect vulnerable branches. It trims or swaps expensive links and extends feeders where they serve the most new residents per kilometre.

The biggest saving came from stopping loop construction once detour and vulnerable track targets were both met.

Likely failure case: dispersed suburbs with an unusually extensive existing railway may fall below the required coverage.

## Run

Use Python 3.12 with NumPy, SciPy and NetworkX from the [competition kit](https://github.com/LordSecretive/beat-the-slime-mould). Run `python entry.py city.json network.json` or place `entry.py` alongside the kit’s `score.py` and run `python score.py`.
