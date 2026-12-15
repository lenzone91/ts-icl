# Lire ABT

Commence par [l’exemple de huit pas de temps](examples/abt.py), puis ouvre
[Perceiver.forward](src/tsicl/perceiver.py#L121). Tu peux suivre le modèle sur
CPU avec des poids aléatoires, sans données externes. Dans un clone du dépôt :

```bash
uv run python examples/abt.py
```

La branche `study/abt` contient uniquement ABT. Les autres architectures, les
options de performance et le code utilisé pour les campagnes restent sur
`exp/dag-v15-ddp`. Garde cette dernière branche pour les jobs Incite.

## Suivre une promotion jusqu’à la prévision

On veut prédire deux jours de ventes à partir de six jours d’historique.
La température est mesurée jusqu’à aujourd’hui. Le calendrier des promotions
est connu deux jours à l’avance. Le tableau montre les valeurs brutes.

| Canal | J−5 | J−4 | J−3 | J−2 | J−1 | J | J+1 | J+2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ventes | 12 | 14 | 11 | 16 | 15 | ? | ? | ? |
| Température | 8 | 7 | 9 | 8 | 10 | 9 | ? | ? |
| Promotion | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 |

Les deux ventes futures, 17 et 18, sont des étiquettes. Dans
[TSICL.forward_train](src/tsicl/pipeline.py), la préparation retire une
tendance si elle explique assez de variance, puis standardise la cible.
Les étiquettes utilisent les statistiques de l’historique. Seuls l’historique,
les covariables, les masques et les dates entrent dans le modèle.

Pose un point d’arrêt sur la première ligne de `Perceiver.forward`. Avance
d’abord sans entrer dans les appels. À chaque ligne, observe le tenseur de
sortie. Au deuxième passage, entre dans la fonction qui t’intéresse.

| Étape | Tenseur de l’exemple | Question à se poser |
|---|---|---|
| [`_align`](src/tsicl/perceiver.py#L151) | `observed` · (1, 3, 8) | Quels canaux connaît-on à J et à J+1 ? |
| [`_embed`](src/tsicl/perceiver.py#L170) | `values` · (1, 3, 8, 32) | Comment distinguer une valeur, sa variation et sa date ? |
| [`_encode`](src/tsicl/perceiver.py#L188) | `latents` · (1, 3, 12, 32) | Comment représenter chaque canal avec un nombre fixe de vecteurs ? |
| [`_mix`](src/tsicl/perceiver.py#L233) | `latents` · (1, 3, 12, 32) | Quand la promotion peut-elle influencer les ventes ? |
| [`_decode`](src/tsicl/perceiver.py#L248) | `decoded` · (1, 3, 2, 32) | Comment repasser des latents aux deux dates demandées ? |
| [`_read`](src/tsicl/perceiver.py#L266) | `forecast` · (1, 2, 32) | Comment ne conserver qu’une prévision de la cible ? |
| [`ordered_quantiles`](src/tsicl/layers.py) | `pred` · (1, 2, 99) | Comment garantir que le quantile 90 % dépasse le quantile 10 % ? |

La petite configuration utilise 12 latents, une couche et une largeur de 32.
Le modèle de campagne utilise 96 latents, quatre couches et une largeur de 512.
Les trois groupes ont toujours la même taille.

## Trois passages qui méritent une deuxième lecture

**1. Une absence et un zéro sont différents.** À J, la vente manque et la
température reste connue. À J+1, seule la promotion est connue. Après
`_align`, inspecte `observed[0].int()`. Les colonnes suivent le tableau.

```text
1 1 1 1 1 0 0 0
1 1 1 1 1 1 0 0
1 1 1 1 1 1 1 1
```

Le masque `valid` résume chaque ligne par un booléen. Les trois canaux sont
valides. La dernière vente observée est celle de J−1. Sa valeur transformée
sert de référence aux 99 quantiles. Les dates, elles, restent relatives à J.

**2. Les trois banques jouent des rôles différents.** LOW lit les observations
par attention autour de positions temporelles appelées ancres. MID et HIGH
mesurent des composantes périodiques avec des [banques de Gabor](src/tsicl/temporal.py).
MID couvre les périodes de 36 à 2 048 pas et HIGH celles de 2 à moins de 36.
Chaque [ChannelBlock](src/tsicl/covariates.py) mélange d’abord les canaux à
position latente fixée, puis les positions au sein de chaque canal. Le décodeur
additionne les trois représentations à chaque date demandée.

**3. Une promotion connue emprunte plusieurs chemins.** Elle entre dans
l’encodage du canal, puis dans le mélange des latents. `HorizonRead` reçoit
aussi directement son embedding à J+1. Enfin, les [deux lectures de
l’historique](src/tsicl/retrieval.py) récupèrent des valeurs de la cible.
La première utilise la ressemblance entre covariables, la seconde la phase
de cycles périodiques. Dans les deux cas, une vente manquante est exclue.

L’exemple modifie les étiquettes puis annule la promotion à J+1. Observe ce
qui change entre les trois appels. Avec des poids aléatoires, on vérifie la
circulation de l’information. Pour mesurer la qualité, il faut des poids appris.

## Passer aux vraies prévisions

`forward_train` renvoie par défaut des quantiles dans l’espace transformé par
`asinh`. [TSICL.forecast](src/tsicl/pipeline.py) revient aux unités des ventes
avec `sinh`, la dénormalisation et la restauration de la tendance. Les formats
d’entrée publics sont traités dans [inputs.py](src/tsicl/inputs.py).

```python
import torch
from tsicl import TSICL

pipe = TSICL("latest.ckpt", device="cpu")
history = torch.sin(torch.arange(192, dtype=torch.float32) / 4)
point, quantiles = pipe.forecast(history, prediction_length=24)
```

Utilise un export EMA ABT. Le chargeur accepte `perceiver_abt` ainsi que
`perceiver_factorial` et `perceiver_v6a` avec `experiment="ABT"` et des
dimensions compatibles. Une nouvelle sauvegarde utilise `perceiver_abt`.
À seed identique, la construction du modèle autonome et celle du modèle
expérimental peuvent initialiser les poids différemment.

Pour vérifier les contrats du modèle, lance `uv run --extra dev pytest -q`.
