# TS-ICL · Gabor ICL

Cette branche expérimentale remplace le Perceiver ABT par une mémoire Gabor scalaire et une ligne de latents temporels. Chaque latent peut relire sa colonne après avoir échangé avec les autres instants historiques. On conserve ainsi les coefficients disponibles à chaque couche, sans faire d’attention entre toutes les cellules.

**État au 18 décembre 2026** — architecture implémentée et vérifiée sur données synthétiques. Aucun poids entraîné ni score de prévision pour cette architecture. Le point de départ est `afa3a2e` sur `exp/tf-c-v4-out-slope`.

## Prise en main

Avec Python 3.12 et uv, depuis la racine du dépôt, exécuter les commandes suivantes.

```bash
uv sync --extra dev
uv run python examples/gabor_icl.py
uv run python examples/check_gabor.py
OMP_NUM_THREADS=2 uv run pytest -q
uv run ruff check src tests examples
```

[Le petit exemple CPU](examples/gabor_icl.py) suit une cible, une température passée et une promotion connue dans le futur. Il change les étiquettes puis le scénario de promotion. [Le contrôle pleine taille](examples/check_gabor.py) exécute une passe avant et arrière sur CUDA si disponible, sinon sur CPU. Les deux utilisent des poids aléatoires.

Les points d’entrée publics restent `PerceiverConfig`, `Perceiver`, `TSICL.from_model`, `forward_train` et `forecast`. Pour enregistrer puis recharger le modèle de cette branche avec PyTorch, utiliser le format suivant.

```python
import torch
from tsicl import TSICL, Perceiver, PerceiverConfig

model = Perceiver(PerceiverConfig())
pipe = TSICL.from_model(model, device="cpu")
torch.save(pipe.checkpoint_payload(model.state_dict()), "gabor.ckpt")
restored = TSICL("gabor.ckpt", device="cpu")
```

**Compatibilité** — le chargeur attend `extra.arch = gabor_icl_v1`. Les anciens poids ABT et V4 nécessitent leur branche d’origine. Le champ `v4`, le découpage des latents en trois groupes, la branche de tendance OLS, la lecture séparée des covariables et le décodeur harmonique ont été retirés. Il faut entraîner de nouveaux poids. Les configurations et contrôles de lancement ABT du dépôt Incite doivent être adaptés séparément avant une campagne.

## Suivre une prévision

```text
              a1      a2      a3      ...   aA    │  q1     q2
Latents       Z1      Z2      Z3      ...   ZA    │  Q1     Q2
              ↑       ↑       ↑             ↑     │  ↑      ↑
Cible   y     ●       ●       ●             ●     │  ×      ×
        f1    ●       ●       ●             ●     │  ×      ×
        ...                                       │
        fF    ●       ●       ●             ●     │  ×      ×
Temp.   y     ●       ●       ●             ●     │  ×      ×
        f1…F  ●       ●       ●             ●     │  ×      ×
Promo   y     ●       ●       ●             ●     │  ●      ●
        f1…F  ●       ●       ●             ●     │  ×      ×
```

Une cellule ● représente un token de mémoire. Une croix × indique une entrée absente. La lecture verticale met à jour uniquement la ligne des latents. Horizontalement, tous les latents peuvent lire l’historique. Aucun ne peut lire les queries futures comme clés.

### 1. Normaliser et aligner

[La pipeline](src/tsicl/pipeline.py) accepte une cible de forme `[B,T,1]`, des covariables `[B,K-1,T,1]` ou `[B,K-1,T+H,1]` et des coordonnées facultatives. La grille par défaut utilise des pas entiers pour préserver la phase. Sur grille personnalisée, le dernier timestamp historique vaut zéro et le pas médian vaut un. Pour des timestamps Unix en secondes, fournir des coordonnées int64 ou float64. Le recentrage et la division se font en FP64 avant conversion en FP32. Les écarts déjà perdus en entrée FP32 sont irrécupérables.

[La normalisation](src/tsicl/normalization.py) estime moyenne et écart-type sur l’historique de chaque série. Un canal constant utilise une échelle unitaire. Pour une covariable sans historique, on applique asinh point par point afin qu’une modification à un horizon ne change pas les autres. Chaque variable dispose de son propre masque. Les étiquettes futures de la cible servent uniquement à calculer la perte.

### 2. Décomposer les valeurs scalaires

[ScalarGabor](src/tsicl/temporal.py) divise les T observations en A blocs contigus de tailles voisines. L’ancre est la dernière observation de chaque bloc. A vaut au plus T. Pour T = 8 192 et A = 128, les ancres sont espacées de 64 observations. L’espacement réel peut varier sur grille irrégulière.

Les périodes fixes réservent les cycles calendaires usuels puis subdivisent les intervalles logarithmiques les plus larges. La moitié des filtres couvre [2,36[ et l’autre [36,2048] en pas médians. Toutes les séries utilisent les mêmes filtres et la même origine de phase.

Pour chaque période P, la pulsation vaut ω = 2π/P et la mémoire τ = Q × P. Pour une observation valide i située au plus tard à l’ancre a, on intègre l’enveloppe exponentielle sur l’intervalle précédent Δᵢ. Le premier intervalle vaut un pas médian.

```text
wᵢ = exp((tᵢ − a)/τ) × τ × (1 − exp(−Δᵢ/τ))
W  = Σ wᵢ
μ  = Σ wᵢ xᵢ / W
C  = 2 Σ wᵢ (xᵢ − μ) cos(ωtᵢ) / W
S  = 2 Σ wᵢ (xᵢ − μ) sin(ωtᵢ) / W
```

Les valeurs absentes ont un poids nul. On masque les cellules de masse ≤ 10⁻¹². Les sommes sont calculées en FP32 par bloc puis fusionnées par doublements successifs avec décroissance exponentielle. Cela évite de matérialiser un tenseur de taille T × A × F. Les projections sont causales pour des entrées normalisées données. La normalisation, la signature et l’attention historique exploitent tout le contexte disponible au moment de la prévision.

### 3. Construire la mémoire multivariée

Dans [Perceiver._memory](src/tsicl/perceiver.py), deux MLP partagés encodent séparément les triplets (C,S,μ) et la valeur normalisée à l’ancre. Chaque triplet reçoit une projection de log(P)/8. La ligne des valeurs directes reçoit un vecteur appris. Une observation manquante masque son token direct, tandis que les coefficients calculés sur les observations antérieures peuvent rester disponibles.

Pour chaque série k, un MLP transforme la moyenne masquée de ses cellules historiques en signature eₖ. La modulation FiLM distingue la cible des covariables.

```text
mémoireₖ = γ[rôleₖ] ⊙ celluleₖ + β[rôleₖ] + eₖ
```

Une même permutation des covariables dans le passé et le futur conserve la prévision. La signature aide à rattacher les cellules à une série. Deux historiques identiques donnent la même signature. Les canaux exclusivement futurs partagent donc aussi une signature.

La mémoire historique a pour forme logique `[B,A,K(F+1),d]`, cible comprise. Le futur utilise une mémoire compacte de forme `[B,H,K-1,d]` pour les seules valeurs connues à chaque requête. Aucun Gabor futur dans cette première version. Si la colonne est vide, la mise à jour verticale est nulle.

### 4. Relire la mémoire et prévoir

Le même vecteur appris initialise chaque latent, auquel on ajoute une projection de t/8192, de sign(t) log(1+|t|)/9 et des sinus et cosinus aux fréquences de la banque. Le temps explicite est porté par les latents. La mémoire reste fixe pendant le forward.

[Chaque bloc ICL](src/tsicl/layers.py) applique avec pré-normalisation et résidus les opérations suivantes.

1. Chaque latent interroge sa colonne. Les projections K/V de largeur d sont calculées une fois pour l’historique et, si nécessaire, une fois pour le futur. Chaque couche apprend sa propre query. Le cache reste différentiable et expire à la fin du forward.
2. Les A + H latents interrogent uniquement les A clés historiques valides. Les requêtes futures peuvent être permutées ou intercalées dans le contexte. Ce masque suit le principe ICL de V2.
3. Un FFN SwiGLU transforme chaque latent.

La tête directe produit des quantiles ordonnés par cumul d’écarts positifs autour du niveau le plus proche de la médiane. L’entraînement renvoie par défaut les prédictions et cibles normalisées en espace asinh. En inférence, les sorties passent par sinh après bornage à ±10 puis par la dénormalisation. La tête interne fournit 99 niveaux. La méthode publique forecast en sélectionne neuf par défaut.

## Configuration de référence

| Paramètre | Valeur | Interprétation |
|---|---:|---|
| max_context_length | 8192 | Longueur historique maximale |
| max_target_length | 720 | Horizon par bloc de prévision |
| num_latents | 128 | Plafond d’ancres historiques |
| num_frequencies | 64 | Périodes communes |
| memory_cycles | 4 | Q fixe |
| cell_dim | 64 | Largeur des cellules et du cache vertical |
| d_model | 512 | Largeur des latents |
| nhead | 8 | Têtes sur chaque axe |
| d_ff | 1280 | Largeur interne du SwiGLU |
| num_latent_layers | 4 | Blocs successifs |
| latent_checkpoint_threshold | 4096 | Recalcul des blocs en entraînement dès B × (A + H) ≥ seuil |

À largeurs fixes, les sommes locales coûtent O(KTF), leur fusion parallèle O(KAF log A). Par couche, la lecture verticale coûte O(AK(F+1) + HK) et l’attention temporelle O((A+H)A). Le cache historique K/V représente 2BAK(F+1)d scalaires. La mémoire GPU et le coût des MLP restent à mesurer pour de grands K. La linéarité en T suppose un plafond A fixe.

## Journal des vérifications

| Date | Contrôle | Résultat |
|---|---|---|
| 18/12/2026 | Suite pytest CPU et CUDA | 58 tests réussis |
| 18/12/2026 | Timestamps Unix int64 et float64, pas de 1 et 60 secondes | Coordonnées normalisées et prévisions identiques à la grille relative |
| 18/12/2026 | [Projection scalaire](tests/test_transforms.py) contre sommes directes en double précision | Accord sur séries irrégulières, blocs inégaux, masques et historique de longueur 1 |
| 18/12/2026 | [Cache et attention](tests/test_layers.py) | Deux projections pour trois blocs avec futur, gradients identiques avec et sans recalcul, permutation des queries |
| 18/12/2026 | [Pipeline](tests/test_perceiver.py) et [chargement](tests/test_gabor_icl.py) | Masques indépendants, permutation des covariables, isolation des labels et du futur, rechargement strict, prévision par blocs |
| 18/12/2026 | Exemple CPU, seed 42 | Changer les labels conserve les prédictions. Modifier la promotion au premier pas change uniquement sa médiane |
| 18/12/2026 | RTX 3070, PyTorch 2.9.1+cu128, seed 42, B=2, T=8192, K=5, H=720 | 13 074 979 paramètres, sortie [2,720,99], gradients finis, 498 Mio au pic alloué PyTorch |

Le contrôle GPU mesure une passe avant et arrière sans optimiseur. Il ne mesure ni le débit d’entraînement ni la qualité des prévisions. Aucun entraînement de comparaison n’a été lancé.

## Expériences à mener

| Priorité | Question | Variantes à comparer |
|---|---|---|
| 1 | Les filtres courts oublient-ils trop entre deux ancres ? | A ∈ {64,128,256}, ancres uniformes ou plus denses près du présent, Q ∈ {2,4,8}, mémoires apprises |
| 1 | Quelle information apporte le Gabor ? | Valeurs seules, Gabor seul, combinaison, ajout explicite de l’amplitude, phase locale ou globale |
| 1 | Le réseau conserve-t-il l’identité des variables ? | Sans signature, moyenne masquée, pooling appris, rôles additifs ou FiLM, permutation de scénarios |
| 2 | Quel budget fréquentiel retenir ? | 32, 64 ou 128 périodes, calendrier ou grille logarithmique, fréquences apprises |
| 2 | Quel coût pour la relecture ? | K/V partagés ou par couche, une lecture ou plusieurs, attention axiale complète, latents spectraux supplémentaires |
| 2 | Comment exploiter les covariables futures ? | Valeurs directes ou prolongement causal des filtres sur grille triée |
| 2 | La tête directe extrapole-t-elle les cycles longs ? | Encodage temporel actuel, RoPE, synthèse harmonique explicite |
| 3 | Quel compromis capacité et débit ? | d ∈ {32,64,128}, D ∈ {256,384,512}, 4 à 8 couches |

Premier risque à mesurer avec la configuration actuelle, une période de 2 a une mémoire de 8 pas pour un espacement de 64 observations. Une impulsion juste après une ancre peut ainsi être presque oubliée à la suivante. Tester sa position dans le bloc et les changements de régime avant de sélectionner la grille.

Pour chaque ablation, conserver les mêmes données, fenêtres, horizons et budget d’entraînement. Réinitialiser NumPy, PyTorch et CUDA pour chaque seed, par exemple 42, 43 et 44. Reporter le commit, les paramètres, la perte de validation, la couverture, les scores mini-FEV par tâche face à Seasonal Naive, le débit et la mémoire GPU. Distinguer les contrôles fonctionnels des résultats après entraînement.
