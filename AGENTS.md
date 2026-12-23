# Règles du dépôt

Lire README.md puis docs/journal.md. Documentation en français, sauf README.md (vitrine publique, en anglais). Code, tests, outils et noyaux en C# uniquement.
Une décision de l'utilisateur prime sur la documentation.

- Toute commande GPU passe par `run.sh` ou `flock /tmp/flash-gpu.lock`, avec un délai maximal. Ne jamais modifier fréquences,
  limite de puissance, ventilation ou pilote.
- Avant de garder une optimisation : `./run.sh check` (accord ≥ 97 %, KL < 0,01 contre llama.cpp) et une mesure **en alternance, carte
  chaude** (`glimmer tune`). La carte est limitée en puissance et en température : deux mesures prises à des moments différents ne se
  comparent pas (écart observé : 25 %).
- Encodeur d'image : `./run.sh vision` après toute modification (références dans `.cache/images`, arbitre FP32).
- Ne pas mettre dans le dépôt poids, caches, conversations ni textes d'invites (`.cache/` est ignoré).
- Mettre à jour docs/journal.md : faits mesurés, commandes, échecs, prochaine action.
