# Glimmer

Moteur d'inférence C# pour **Muse-Glimmer-1.5-30B** (INT4 officiel de Meta, GGUF Q4_K) sur **une RTX 3090**, conçu pour servir
de nombreux agents en parallèle. Texte et images. Aucune dépendance de calcul : noyaux PTX
générés en C#, compilés par le pilote NVIDIA ; SkiaSharp (MIT) ne sert qu'à ouvrir les fichiers image.

```bash
./build.sh                 # compilation
./run.sh serve             # serveur compatible OpenAI sur http://127.0.0.1:8130
./run.sh serve --no-vision # sans images : 2,3 Gio de cache en plus
./run.sh serve --no-draft  # sans brouillon : 1,9 Gio de cache en plus, pour plus de 16 agents en permanence
```

`run.sh` choisit GPU0 (`GLIMMER_GPU=1` pour l'autre), prend le verrou commun `/tmp/flash-gpu.lock` et arrête le moteur après
`GLIMMER_TIMEOUT` secondes (600 par défaut : à augmenter pour un service, par exemple `GLIMMER_TIMEOUT=infinity`).

| Option de `serve` | Défaut | Rôle |
|---|---|---|
| `--url` | `http://127.0.0.1:8130` | adresse d'écoute (pas d'authentification : ne pas exposer) |
| `--slots`, `--max-context` | 128, 262144 | conversations simultanées, jetons par conversation |
| `--mixed` | 192 | jetons par passe quand des réponses sont en cours : plus grand = invites plus rapides, réponses moins régulières |
| `--draft-slots`, `--no-draft` | 16 | conversations pouvant utiliser le brouillon |
| `--image-tokens`, `--no-vision` | 4096 | jetons au plus par image (maximum officiel) ; 1024 : grandes images plus rapides, moins de détail |
| `--margin`, `--cache-mb` | 400, tout | mémoire laissée libre, limite du cache (Mio) |

Routes : `/v1/chat/completions` (flux, outils parallèles, raisonnement dans `reasoning_content`, `reasoning_effort`, `logprobs`),
`/v1/completions`, `/v1/models`, `/tokenize`, `/health`, `/ready`, `/metrics`.

Images : parties `image_url` (ou `input_image`) des messages utilisateur et des résultats d'outils, en `data:image/...;base64,...` ; JPEG,
PNG, WebP, GIF (première image), BMP. Les adresses http sont refusées : le serveur ne va rien chercher sur le réseau.

## Équipe d'agents

Champ `"swarm"` dans `/v1/chat/completions` (`true`, un nombre d'agents, ou `{"agents", "rounds", "max_tokens", "quorum"}`), ou modèle
`muse-glimmer-swarm`. Une demande, une réponse ; l'avancement arrive dans `reasoning_content`, le bilan dans le champ `swarm`.

- Demande simple : réponse directe. Travail en parties : partage, relectures, rédaction. Question ouverte : réponses, critiques, synthèse.
- Résultat à trouver : 3 éclaireurs séparés ; en cas de désaccord ou de blocage, équipe complète (8 agents par défaut, 8 à 64), recherche à
  l'aveugle puis discussion. Le moteur glisse les messages dans le contexte des agents en désaccord, et ignore un changement d'avis sans erreur nommée.
- Défauts : 32 768 jetons par agent, 3 interventions, arrêt à 75 % d'accord. La conversation est limitée à environ 154 000 jetons.
- Coût : 4 à 5 fois les jetons d'un agent seul sur des problèmes difficiles. Mesure : `team`, voir le journal.

Limites : pas de vidéo, `response_format` et `tool_choice: required` avec plusieurs outils sont demandés au modèle
mais pas imposés par une grammaire, `n` > 1 refusé.

Mesures, conception et suite : [docs/journal.md](docs/journal.md).
