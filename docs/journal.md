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

## Images (22 décembre 2026)

Encodeur officiel (ViT de 50 couches, 1,8 milliard de paramètres, GGUF Q4_1/Q8_0) entièrement sur la carte : `Vision.cs`, `VisionKernels.cs`.
Seuls l'ouverture du fichier, le redimensionnement (Lanczos identique à Pillow) et la mise en ordre des pixels passent par le processeur.

- Produits FP16 (`mma.m16n8k16`), poids décompressés dans le noyau. Attention avec softmax au fil de l'eau, fenêtres de 32×32 patchs.
- Les jetons d'image sont des nombres négatifs tirés du contenu : le partage de préfixe marche sans code particulier, et une image déjà
  dans le cache n'est pas encodée de nouveau. Un point de reprise suit chaque image.
- L'encodage avance de quelques couches par passe quand des conversations génèrent. Plusieurs images se calculent dans le même lot.

| Image | Jetons | Encodage (carte chaude) |
|---|---|---|
| 448×448 | 256 | 110 à 125 ms |
| 896×896 | 1 024 | 375 ms |
| 1920×1080 | 2 691 | 1,05 s |
| 4000×3000 | 4 015 | 1,75 s |

Même charge que llama.cpp (invite avec image, 60 jetons produits, 1 024 jetons au plus par image) : 0,76 s contre 2,3 s pour une image de
554 jetons d'invite ; 28 demandes ensemble : 15,4 s contre 33,4 s (llama.cpp avec 8 emplacements, sans brouillon ; Glimmer avec brouillon).

**Exactitude** (`./run.sh vision`) : un calcul FP32 indépendant sur le processeur (`Exact.cs`) sert d'arbitre. Erreur relative de Glimmer 0,018 et
0,059 sur deux images, celle de llama.cpp 0,49 et 0,39. Cause probable, non démontrée : llama.cpp arrondit les activations en INT8 pour les
poids quantifiés. Les écarts se concentrent sur quelques jetons, la médiane des cosinus est ≥ 0,999 dans tous les cas. Il ne faut donc pas
prendre llama.cpp comme vérité pour l'encodeur. `--thorough` recalcule aussi les images de plus de 500 patchs (plusieurs minutes).

Charge : 32 images différentes portant chacune un code, avec 4 générations en cours : 32/32 codes lus, deux tirages ; 31/32 avec un cache de
330 Mio et 19 préemptions, le dernier étant un refus du modèle (« CAPTCHA »). Pendant ce temps l'écart entre jetons des générations passe
de 34 à 150 ms (95 %). 12 clients coupés pendant l'encodage : serveur revenu à 0 demande.

Réglages : demander à la mémoire la tranche suivante avant de calculer la courante (−10 %), limiter à 128 registres pour loger deux blocs par
processeur (−10 %) ; à 96, les débordements multiplient le temps par 2,7. La carte est alors à sa limite de 250 W, puis de température.

## Équipe d'agents et contexte 256k (2026-12-22)

**Contexte 262 144** (`glimmer depth`, GPU0) : à 261 120 jetons, préremplissage 596 jetons/s, décodage 45,0 jetons/s (48,6 à 8 192), 1 088 Mio. Dix codes
répartis dans deux textes de 257 000 jetons : 10/10 deux fois, 307 s de bout en bout.

**Équipe** (`glimmer team`), problèmes 18 à 25 de apex-shortlist, un tirage par méthode :

| Méthode | Justes | Jetons par problème | Durée |
|---|---|---|---|
| Agent seul, 131 072 jetons au plus (`--solo`) | 6/8 | 22 000 | 266 s, 8 problèmes à la fois |
| Première équipe : 16 agents × 8 192, vérificateurs neufs | 6/8 | 150 000 | 298 s |
| Équipe actuelle : 3 éclaireurs, puis 8 × 32 768 et discussion | 8/8 | 99 000 | 346 s |

- Un agent coupé à 8 192 jetons ne réussit que 31 à 35 % du temps : cette coupure faisait paraître la première équipe bien meilleure qu'un agent seul.
- Équipe actuelle : 2 erreurs du vote corrigées, aucune bonne réponse abîmée, un problème résolu sans qu'aucun agent l'ait trouvé seul.
- **Non démontré** : 8 problèmes de maths, protocole revu après les échecs sur ces mêmes problèmes. Reste à comparer, sur les problèmes 26 à 31,
  avec 4 agents seuls suivis d'un vote (coût voisin).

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

1. Vidéo : même encodeur, deux images par patch temporel et regroupement 2×2, non écrit.
2. Grammaire JSON pour `response_format` et les outils.
3. Passe du brouillon (4 ms, dont environ 1,5 de lecture de poids) : fusionner ses petits noyaux.
4. Préremplissage au-delà de 60 000 jetons (1 500 puis 980 jetons/s) : partager les lectures du cache entre jetons voisins.
5. Équipe : problèmes 26 à 31, puis exécution de code isolée pour les vérifications.
