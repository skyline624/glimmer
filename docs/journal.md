# Journal

## État au 22 décembre 2026

Mesures sur GPU0 (RTX 3090, limite de 250 W inchangée), carte chaude (environ 78 °C, ralentissement thermique actif).

| Requêtes | Sans brouillon (total) | Avec brouillon (total) |
|---|---|---|
| 1 | 51 jetons/s | **169** |
| 2 | 101 | **255** |
| 4 | 199 | **380** |
| 8 | 396 | **601** |
| 16 | 708 | **766** |
| 32 | **1 151** | — |
| 64 | **1 568** | — |
| 128 | **1 712** (1 895 carte moins chaude) | — |

Préremplissage : 2 260 jetons/s. Décodage à 130 000 jetons de contexte : 46,7 jetons/s sans brouillon. CPU : 0,1 à 0,2 cœur.
Commandes : `./run.sh bench --no-draft --steps 100`, `./run.sh speculate`, `./run.sh depth`.

Charge réelle par HTTP (`glimmer load --shared 2000 --history 1000 --added 200 --output 400 --turns 2`), même carte, même modèle :

| Agents | llama.cpp (50283ac0e) | Glimmer |
|---|---|---|
| 1, avec brouillon | 60 jetons/s | 78 |
| 8 | 131 (109 avec brouillon) | 413 |
| 32 | 188 | 717 |

Le texte de cette charge est aléatoire, donc défavorable au brouillon ; llama.cpp a été lancé avec ses réglages par défaut pour le reste.

Exactitude (`./run.sh check`, 12 invites jusqu'à 20 000 jetons, 1 536 positions rejouées contre llama.cpp) : 98 à 99 % d'accord sur
le premier choix, désaccords presque tous sur des quasi-égalités, KL 0,0026. Sans le cache INT4 des couches globales, KL 0,0011 : cette
part vient d'une quantification prévue par l'entraînement, que llama.cpp n'applique pas. Découpage de texte : 0 écart sur 1,13 million
de jetons.

## Conception

- **Un seul chemin de calcul.** `Engine.Forward` prend un lot de jetons de conversations quelconques, invites et réponses mêlées.
- **Poids.** Dans les 108,8 millions de blocs du GGUF, les huit sous-échelles sont identiques (groupes de 256 d'origine) : une seule est
  gardée, soit 8 % de lecture en moins. Codes signés, rangés dans l'ordre exact des Tensor Cores (`Layout.cs`).
- **Produits INT8.** `mma.m16n8k32` pour les lots, `dp4a` pour un seul vecteur. Plafond mesuré des Tensor Cores : 142 Tmac/s à froid,
  107 à 122 en charge ; atteint dans les noyaux : 60 à 95 selon la température.
- **Cache d'attention.** INT4 par groupes de 32 sur les 13 couches globales (recette d'entraînement de Meta), INT8 sur les 39 locales.
  Pages de 64 ou 128 positions dans un seul réservoir. 130 000 jetons = 568 Mio.
- **Brouillon DFlash-2.** Bloc de 12 jetons pour une conversation, 8 jusqu'à quatre, 4 jusqu'à seize, coupé au-delà. La sortie reste celle du
  modèle : un jeton proposé n'est gardé que s'il est celui que le modèle tire lui-même.
- **Ordonnanceur.** Regroupement continu, préfixes partagés sans copie (seules les pages incomplètes sont copiées), attente d'un préfixe déjà en
  cours de calcul, éviction puis préemption quand la mémoire manque (215 préemptions testées sans échec).

## Ce que les mesures ont appris

- **La carte est limitée en puissance puis en température.** 1 000 MHz environ à 32 requêtes, 890 MHz à 128. Le même noyau passe de 1 900 à
  2 600 µs entre carte froide et carte chaude. Il faut donc réduire l'énergie par jeton, et comparer en alternance.
- Mémoire partagée : une disposition qui fait lire 256 octets contigus par warp supprime les conflits de banques (environ +15 %).
- Blocs de 256 lignes et découpage en largeur des matrices de 6 656 lignes : sinon 26 blocs pour 82 unités de calcul.
- Une échelle d'activation unique par jeton multiplie la KL par 7 ; un ratio par groupe de 256 la ramène au niveau d'origine sans coût mesurable.
- Lancements : 3,2 µs l'un, 0,7 µs dans un graphe CUDA. Un graphe occupe de la mémoire sur la carte : 24 au plus.
- Cache local en INT4 : KL 0,008 (non prévu par l'entraînement), écarté. INT8 : aucune perte.
- Double tampon en mémoire partagée : pas de gain dans la durée, écarté par défaut.

## Suite possible

1. Images : l'encodeur `mmproj` est téléchargé, rien n'est écrit.
2. Grammaire JSON pour `response_format` et les outils.
3. Passe du brouillon (4 ms, dont environ 1,5 de lecture de poids) : fusionner ses petits noyaux.
4. Préremplissage au-delà de 60 000 jetons (1 500 puis 980 jetons/s) : partager les lectures du cache entre jetons voisins.
5. Branchement dans serveur-ia par le relais OpenAI.
