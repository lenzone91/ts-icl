# N24Linear

The primary research model is `Perceiver(PerceiverConfig(experiment="N24Linear"))`.
Use the Incite recipe `n24_linear_3070_dag17`. The unnamed constructor still
selects N18Ridge for historical recipes that omit the experiment.

At each timestamp, one shared affine layer maps relative time divided by the
context limit, transformed target and transformed covariate to 32 features.
Average over observed covariates, add a learned offset for missing targets
and retain the observed target embedding as a residual. One Gabor stream
processes the result. The AC moment reader still sees separate channels.
With no covariates the model follows the N22AC univariate path.

The affine mean alone cannot distinguish covariate sets with the same
transformed mean. Local moments retain additional information. Independent
channel detrending is unsupported. TSICL loads the original linear prototype
checkpoints as N24Linear. SiLU weights require the original experiment code.

## Experimental shared memory

Opt in with `PerceiverConfig(experiment="N25Memory")`. This adds 3204
parameters to N24Linear. Both paths consume the same 32 pre-Gabor features.
The memory projects history to a scalar trace, centers local triples, and
learns two search keys. Each key compares 32 high-amplitude and 32 uniformly
spaced points in the recent half against each candidate lag from H through
floor(T/2). The top 16 lags per key and a null entry share a softmax.
This costs O(64T + 16H) at fixed head count and stores the original target.

At each query the reader gathers the transformed observed targets. Weighted
first moments, second moments and valid mass for each key enter the common
decoder through a zero-initialized projection before the final feed-forward
block. The existing head emits all 99 quantiles. The reader contributes zero
for histories shorter than 64, H greater than half the history, irregular
history grids or noninteger query offsets. Lag scores are shared across
the horizon. Missing targets do not supply values, and missing neighbors
suppress the search key. Relative coordinates use median history steps.

N25 loads its own checkpoints strictly. The paired Incite experiment in
experiments/gabor24/n25.py initializes from N24, checking that only the
new memory weights are absent. This is a research option. Keep N24 as the
reference until transfer and interval coverage improve.

## Frozen recall probes

N24Linear has 15,575,640 parameters after removing two unused channel
attentions, HorizonRead and the unused covariate role. Initialization keeps
the original seed order. TSICL migrates previous linear inference weights.
Resume old optimizer states with the original code.

Incite experiments/gabor24/recall.py and boundary.py probe the frozen
6000-step checkpoint. With 8192 points the anchor at -918 retains a
linearly readable value at its endpoint (R² 0.900), falling to 0.072 six
steps earlier. Two neighboring Gabor coefficient grids still give 0.897
there. At lag 365 even these grids give only 0.094. These estimates depend
on the reader and training sample size. Test phase-conditioned reading
before pooling and sensitivity to the distance from the nearest anchor.

## Lire ABT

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

**2. L’encodeur unifie temps et fréquences dans une seule banque de Gabor causale.**
[GatedCausalGaborBank](src/tsicl/temporal.py) analyse chaque canal sur une grille
temps-fréquence causale (blocs globaux, blocs récents et ancres futures dédiées) avec
projections ridge 2×2, puis lit cette grille le long des deux axes pour produire des
latents temporels et spectraux. Chaque [ChannelBlock](src/tsicl/covariates.py) mélange
les positions au sein de chaque canal puis les canaux entre eux. Au décodage,
[TemporalLatentDecoder](src/tsicl/layers.py) (biais gaussien multi-échelle temps/log-temps)
et le décodeur harmonique amorti à détuning borné sont additionnés à chaque date demandée.

**3. Une promotion connue emprunte plusieurs chemins.** Elle entre dans
l’encodage du canal (ancres futures), puis dans le mélange des latents. `HorizonRead`
reçoit directement son embedding à J+1. Les [lectures de l’historique](src/tsicl/retrieval.py)
combinent une récupération par canal filtrée sur les covariables connues dans le futur
(`CovariateRetrieval`), une récupération périodique conditionnée par la série
(`PeriodicRetrieval`), et un ridge fermé multi-échelle non linéaire et décalé sur les
innovations harmoniques (`FourierInnovationRidge`). Dans tous les cas, une vente manquante
est exclue. Un résumé haute résolution du cutoff (`last_target`, micro-EMA) et du contexte
global complète la prévision avant une porte apprise sur l’ancrage `last_target`.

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

### N18Ridge — detrending indépendant par canal

Avec `PerceiverConfig(channelwise_detrend=True)`, chaque canal ajuste sa droite
sur son propre historique observé (au moins 12 points et R² > 0,75).
Après Gabor et avant le mélange des canaux, une projection partagée ajoute
aux latents de chaque canal `asinh(pente retirée)`, `asinh(moyenne historique)`
et `log(diviseur de normalisation)`. Le diviseur vaut 1 pour un résidu plat.
Sans historique, ces trois entrées valent zéro. Le traitement des scénarios
futurs seuls reste inchangé.

La projection démarre à zéro et ajoute `3 * d_model` poids à entraîner.
Le mode par défaut conserve le prétraitement des anciens checkpoints.
Pour mesurer l'effet sur la prévision, comparer les deux modes à données,
seeds et budget d'entraînement identiques.
