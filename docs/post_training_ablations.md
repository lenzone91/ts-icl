# Pistes d'Évolution, Post-Training & Ablations TS-ICL

Notes techniques issues de la revue complète de la codebase (`sandbox/model-refactor`) : `pipeline.py`, `data_adapter.py`, `PerceiverEncoder`, `ICLearningCrossAttn` et `layers.py`.

> **Contraintes directrices**
> - **Architecture continue (*time-indexed*, point par point)** : conserver impérativement le support natif de l'**imputation** et des **séries irrégulières** (pas de *patching* ni de RoPE discret par indice).
> - **Rappel `tsicl-v1.ckpt`** : 27,4 M paramètres uniques (`tf_icl` : 22,2 M / 81 %, `PerceiverEncoder` : 4,8 M / 17 % dont `shared_latent_block` = 1,05 M et `shared_channel_block` = 1,05 M).

---

## 1. Applicables **tout de suite** (zéro entraînement, 100 % compatible `tsicl-v1.ckpt`)

- **Monotonie garantie des quantiles (`torch.sort`)** : `self.decoder` prédit 99 scalaires indépendants qui peuvent occasionnellement se croiser (`q_0.1 > q_0.2`) en queue de distribution. Un tri optionnel sur `dim=-1` garantit $q_{0.01} \le \dots \le q_{0.99}$ et peut améliorer gratuitement le CRPS/WQL.
- **Médiane plutôt que moyenne dans le rollout long (`_rollout_f`)** : aujourd'hui `pipeline.py` réinjecte `yhat_ii.mean(dim=-1)` entre deux chunks. Après `sinh`, les quantiles extrêmes peuvent tirer la moyenne et faire dériver le rollout ; réinjecter la **médiane (`q_0.5`)** stabilise les séries asymétriques.
- **Rollout d'imputation par fenêtres glissantes (`_rollout_i`)** : lever la limite `T <= max_context_length` par fenêtres avec chevauchement (ex. 25 % d'overlap en gardant le centre de chaque fenêtre), pour `impute()` et `impute_and_forecast()`.
- **Ensembling *test-time* (TTA) optionnel** : moyenner les quantiles sur plusieurs `context_length` (ex. `512 / 2048 / 4096`) ou par symétrie de signe (`-y` → `-quantiles[::-1]`) quand le budget latence le permet.
- **Micro-nettoyages** :
  - `save_scaler=(ii == 0 and not denormalize)` dans `_rollout_f` (évite de retenir le scaler en VRAM quand `denormalize=True`).
  - Corriger la docstring obsolète `"supporting rotary positional encoding"` dans `src/tsicl/model/icl_learning/layers.py`.

---

## 2. Nécessitent un **fine-tuning / post-training** à partir de `tsicl-v1.ckpt`

### 2.1 Prior & Données
- **Covariables `past_only`, `mixed` et éparses** : entraîner sur un mélange d'univarié, `known_future`, `past_only` (`T_cov == T_ctx`), `mixed` (canaux futurs absents en `NaN`) et `NaN` aléatoires (y compris canaux entièrement `NaN`), sans jamais forecaster les covariables.
- **Trous `NaN` dans le lookback cible (`context_mask`)** : exposer le forecaster à des historiques troués afin qu'il exploite nativement `context_mask` de bout en bout sans pré-imputation.
- **Extension de contexte / grilles irrégulières** : exposer le modèle à des fenêtres plus longues ou à des timestamps réellement irréguliers dans `[0, 1]` sans modifier l'architecture.
- **Scaler robuste aux outliers** : `CustomStandardScaler` (`mean/std`) se fait écraser par un seul pic extrême ; ablater un scaler robuste (médiane + IQR/MAD ou mix `mean/std`) sur données bruitées.
- **Loss enrichie** : Pinball loss dans l'espace `asinh` (`undo_asinh_transform=False`) + pénalité de non-croisement des quantiles et/ou calibration des queues / médiane.
- **Perf boucle d'entraînement** : passer explicitement `covariates_complete=True` ou `covariate_observed=mask` à `TSICLNetwork.forward(...)` pour supprimer la synchro CPU↔GPU `bool(...)` (~13 % gagnés sur petits/moyens batches en boucle serrée + évite les *graph breaks* sous `torch.compile`).

### 2.2 Ablations d'architecture (compatibles post-training depuis `tsicl-v1.ckpt`)
- **Identifiant de canal dans `ICLearningCrossAttn`** : aujourd'hui `self.cov_encoder = nn.Linear(1, d_model)` est partagé à l'identique entre toutes les covariables sans identifiant de canal — à l'instant $t$, `tf_icl` voit un sac non ordonné `{cov_0(t), cov_1(t), ...}`.
  → *Fix sans choc au pas 0* : ajouter un petit embedding par canal (ou vecteur aléatoire orthogonal par canal façon TabICL) pondéré par un scalaire initialisé à `0.0`.
- **Dé-partager les poids du processeur latent (*Weight Untying / Upcycling*)** : remplacer le *weight tying* (`shared_latent_block` réappliqué 6 fois et `shared_channel_block` 3 fois) par des couches indépendantes initialisées par `copy.deepcopy` du bloc partagé de `tsicl-v1.ckpt`.
  → **Zéro choc au pas 0** (sortie bit-à-bit identique), `+7,4 M` params pour `depth = 3` à FLOPs identiques (ou ablater `depth = 2` non partagé).
- **Cross-attention complète à l'étape 4 (`cross_attend_channels`)** : passer de slot-à-slot `(B * M, 1, D) × (B * M, C, D)` à complète `(B, M, D) × (B, C * M, D)` pour capturer les décalages *lead/lag* et les covariables futures.
  → **Mêmes poids exacts (`strict=True`)**, seul le `reshape` change (légère perturbation softmax au pas 0).
- **Lever le bottleneck linéaire `mean_fc` / `lift_z` (`256 → 64 → 256`)** *(vestige du mode VAE d'AROMA)* :
  1. **Residual bypass sans choc (recommandé)** : `x = self.lift_z(self.mean_fc(x)) + alpha * x` avec `alpha = 0.0` apprenable → identique à `tsicl-v1.ckpt` au pas 0, puis ouverture progressive des 256 dims.
  2. **Suppression franche (`strict=False`)** : retirer `mean_fc` et `lift_z` (+ court warmup avec `tf_icl` gelé pour éviter que le choc initial n'abîme les 22 M params de `tf_icl`).
- **Attention entre les tokens futurs dans `tf_icl`** : aujourd'hui les `T_q` tokens futurs ne font attention qu'au contexte `[:T_ctx]`, jamais entre eux.
  → **Mêmes poids exacts (`strict=True`)** : ablater l'activation d'une self-attention (causale ou bidirectionnelle) entre queries futures sur les dernières couches de `tf_icl` pour améliorer la cohérence de trajectoire et propager les chocs de covariables futures.

### 2.3 Protocole d'ablation post-training recommandé

| Run | Modification | Compatibilité `tsicl-v1.ckpt` au pas 0 |
|---|---|---|
| **B0** | Baseline `tsicl-v1.ckpt` + prior `past_only` / `mixed` / `NaN` lookback | Exacte (`strict=True`) |
| **A1** | B0 + *Weight untying* (`deepcopy` des blocs partagés) | Exacte (0 choc) |
| **A2** | A1 + Cross-attention complète étape 4 `(B, M, D) × (B, C*M, D)` | `strict=True` (perturbation softmax légère) |
| **A3** | A2 + Identifiant de canal dans `ICLearningCrossAttn` (init `0`) | Exacte (0 choc) |
| **A4a** | A3 + Bottleneck *residual bypass* (`+ alpha * x`, `alpha=0`) | Exacte (0 choc) |
| **A4b** | A3 + Suppression franche `mean_fc`/`lift_z` (+ warmup `tf_icl` gelé) | `strict=False` (choc initial) |
| **A5** | Meilleur run + self-attention entre tokens futurs (dernières couches `tf_icl`) | `strict=True` |

---

## 3. Nécessitent un **train complet** (*from scratch*, v2)

- **Modèle unifié `impute + forecast` en 1 seul forward** : entraîner conjointement le modèle à prédire le passé masqué et l'horizon futur sur `target_coords = [coords_c, coords_future]` → 1 seul jeu de poids, 2× plus rapide pour `TSICL.impute_and_forecast` sans changer l'API publique.
- **Modernisation des blocs Transformer (`SwiGLU` + `RMSNorm` + `QK-Norm` + `GQA`)** : `QK-Norm` stabilise l'attention sur les longues séquences (`T = 4096+`), `SwiGLU` améliore le ratio capacité/paramètres, `GQA` réduit la mémoire KV dans `tf_icl`.
- **Tête quantile monotone par construction** : prédire la médiane `q_0.5` + des incréments positifs via `softplus` vers le haut et le bas → aucun croisement possible dès l'entraînement et gradients plus propres.
- **Vraie prévision multivariée / *cross-learning*** : remplacer l'indépendance stricte des séries cibles (`(B * V, T, 1)`) par une attention inter-séries pour exploiter les corrélations entre plusieurs cibles prédites simultanément.
- **Simplifications architecturales v2 (rupture `state_dict`)** :
  - Aligner `inner_dim == hidden_dim` (ex. `hidden_dim=256, heads=4, dim_head=64` ou `hidden_dim=512, heads=8, dim_head=64`) et dimension Fourier multiple de 8 pour les Tensor Cores.
  - Remplacer `PreNorm` / `PreNormCross` / `FeedForward` par des blocs plats (`CrossAttentionBlock` / `SelfAttentionBlock`) appelant directement `F.scaled_dot_product_attention`, en normalisant systématiquement `k` et `v` dans `cross_attend_channels` également (aujourd'hui `norm_kv=False` par compatibilité `tsicl-v1.ckpt`).
  - Homogénéiser l'initialisation `nn.init.trunc_normal_(..., std=0.02)` (déjà en place sur `PerceiverEncoder.latents`, à étendre à `ICLearningCrossAttn.target_token` / `sep_token`).

---

## 4. Pistes écartées volontairement

- **Patching temporel** : incompatible avec l'imputation fine point-par-point et les grilles irrégulières.
- **RoPE discret (par indice de token)** : suppose un pas de temps régulier ; inadapté aux séries irrégulières (l'encodage temporel doit rester continu sur les timestamps $t$).
