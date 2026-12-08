# Project Context - LightShift-PatchCore-V2

Derniere mise a jour : 2026-12-08 (evaluation finale des huit methodes terminee)
Branche : `aya-finalisation`
Environnement : `.venv`, CPU, Python 3.11 selon le README/requirements.

Ce fichier est la memoire de reference. Le lire au debut de chaque nouvelle mission et le mettre a jour apres chaque modification, correction ou experience. Distinguer ce qui est implemente, execute, verifie et planifie.

## 1. Contexte scientifique et cahier des charges

Le projet etudie la detection d'anomalies industrielles sous changements photometriques, sans reentrainer le CNN. La derive d'eclairage peut deplacer les features des images normales et augmenter les fausses alertes. L'objectif est d'etudier separement discrimination (classement des scores) et calibration (seuil de decision).

Briques : B1, augmentation photometrique de la banque memoire (planifiee); B2, alignement de statistiques (A AdaBN-like, B Instance Normalization, C CORAL; implemente et experimente); B3, calibration conforme (implemente, calibree sur target_b3 et evaluee une fois sur le test final avec autorisation); B4 optionnelle (non implementee).

Questions QR1-QR6 du cahier des charges : QR1 lien derive statistique/performance (Spearman par couche); QR2 ranking versus calibration (AUROC/F1/FPR et oracle uniquement diagnostic); QR3 contribution par brique et combinaisons; QR4 nombre de cibles n dans {0,1,5,20,50}; QR5 latence p95 et cout de calibration/memoire; QR6 limites aux changements non photometriques. Ablations demandees : couches Layer2/Layer3, coreset 1/10/25%, B1 par famille a budget egal, n cible, variantes B2, taille/profondeur B4 si retenue. Le sujet prevoit intervalles bootstrap, au moins trois graines pour composants stochastiques, tests apparies et resultats par categorie. MVTec AD 2 est validation externe via serveur; VisA facultatif. Livrables vises : revue, documentation, code, journal, rapport ~8 pages, depot reproductible et demonstration; API, UI, Docker, CI/MLflow sont des objectifs de cahier des charges et non des composants actuels.

## 2. Architecture et fichiers

- `src/config.py`: chemins, categories, tailles, seed et lecture des splits.
- `src/preprocessing.py`: chargement RGB et normalisation ImageNet.
- `src/patchcore.py`: ResNet18, extraction Layer2/Layer3, patches, coreset, KNN, score, carte, seuil Vanilla.
- `src/lighting_shift.py`: 25 conditions photometriques, transformations appliquees a la volee.
- `src/b2_alignment.py`: statistiques et transformations B2-A/B/C.
- `src/metrics.py`: metriques image/pixel, AUPRO, oracle diagnostique, couts.
- `src/b3_calibration.py`: rang split-conformal, seuil d'ordre, prediction stricte et representation JSON du seuil infini.
- `src/b3_pipeline.py`: controles de splits et calibration B3 par condition sur target_b3, avec exports resumables. Le sidecar accepte uniquement une tolerance de 1e-12 pour l aller-retour CSV/JSON des seuils et refuse une divergence protocolaire.
- `src/b3_evaluation.py`: evaluation appariee Vanilla vs B3, checkpoints test par condition, cartes, metriques, figures, agregation globale et microbenchmark de decision.
- `notebooks/`: 22 notebooks historiques, 3 notebooks categorie B3, 3 notebooks categorie B2+B3 et `notebooks/05_B3_Global_Evaluation.ipynb` pour l agregation globale. Les six notebooks de categorie B3/B2+B3 sont completes et executes.
- `artifacts/`: CSV splits, seuils Vanilla, banques memoire et stats B2/B2-C.
- `results/`: sorties historiques baseline/eclairage/B2/comparaison; B3 sous `results/b3/{bottle,grid,toothbrush}/`; calibration B2+B3 sous `results/b2_b3/{category}/{b2_a,b2_b,b2_c}/`.
- `data/mvtec_ad/`: donnees locales et masques.
- `docs/sujet_LightShift_PatchCore.docx`: cahier des charges detaille.
- `tests/test_b3_calibration.py`: tests unitaires et simulations Monte Carlo.
- `tests/test_b2_b3_pipeline.py`: controles B2+B3, faibles variances, CORAL, partitions et invariance score/carte.
- `requirements.txt`: dependances; `.venv` ignore par Git.

Le document de sujet mentionne WideResNet dans une architecture cible. L'implementation et les banques actuelles utilisent ResNet18. Le sujet autorise ResNet18 lorsque le GPU n'est pas disponible; la decision utilisateur est de conserver ce backbone sur CPU. Changer de backbone rendrait les banques incompatibles et n'est pas prevu dans cette phase.

## 3. Donnees et partitions

Categories : Bottle, Grid, Toothbrush. Sources d'autorite : `artifacts/bottle_splits.csv`, `artifacts/grid_splits.csv`, `artifacts/toothbrush_splits.csv`.

| Categorie | train/good | reference | validation | calibration_source | target_b2 | target_b3 | test normal/anormal |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bottle | 209 | 99 | 20 | 20 | 20 | 50 | 20 / 63 |
| Grid | 264 | 154 | 20 | 20 | 20 | 50 | 21 / 57 |
| Toothbrush | 60 | 26 | 5 | 5 | 5 | 19 | 12 / 30 |

L'audit a verifie existence des chemins, disjonction des splits normaux et couverture de train/good. Masques anormaux presents pour les 63/63, 57/57 et 30/30 images. Les variantes photometriques sont generees a la volee. Le pipeline B3 ne lit pas les images de test : il controle seulement que leurs chemins ne recoupent pas les splits d'entrainement/calibration. Les transformations multiples d'une meme source ne sont pas des individus independants; le fit du seuil utilise une condition a la fois et les images source sont distinctes au sein de target_b3.

## 4. PatchCore Vanilla (implemente et verifie)

Reference : `src/patchcore.py`, `src/preprocessing.py`, `src/config.py`. ResNet18 Torchvision `ResNet18_Weights.DEFAULT` = `IMAGENET1K_V1`, gele/eval. Pretraitement : RGB, resize direct 224x224, tensor, normalisation ImageNet. Layer2 (128x28x28) et Layer3 (256x14x14), pooling 3x3, interpolation Layer3 vers Layer2, concat 384 canaux. Reference normale -> patches, coreset glouton 10%, projection 32, seed 42. KNN euclidien brut, 1 voisin. Score image = distance maximale parmi 784 patches; carte patch interpolee bilineairement a 224x224. Vanilla utilise `np.quantile(scores_calibration_source, 0.95)` et decision `score > threshold`; cette interpolation n'est pas la garantie split-conformal exacte. Ses seuils/artifacts n'ont pas ete modifies.

Fonctions existantes : `load_feature_extractor`, `extract_features`, `features_to_patches`, `build_memory_bank`, `select_coreset`, `fit_knn`, `score_patches`, `compute_anomaly_score`, `create_anomaly_map`, `calibrate_threshold`, `predict_image`.

## 5. B2 (implemente, artefacts charges)

`src/b2_alignment.py`: B2-A `compute_feature_stats`/`align_features` adapte moyenne et ecart-type par canal entre lots; ce n'est pas une mise a jour des couches BatchNorm du backbone. B2-B `align_features_b2b` fait une normalisation par image/canal puis reutilise les statistiques source. B2-C `covariance_stats`, `matrix_power`, `make_alignment`, `align_coral` font blanchiment/recoloration de covariance avec regularisation. Les banques n'ont pas ete reconstruites.

## 6. Experiences historiques verifiees

Sources : `results/global_comparison/all_results.csv`, `results/global_comparison/global_summary.csv`. 300 lignes dans all_results (3 categories x 4 methodes x 25 conditions). Moyennes Image AUROC sur les 20 perturbations : Vanilla 0.92675, B2-A 0.94243, B2-B 0.88987, B2-C 0.88721. FPR moyen : 0.47353, 0.33476, 0.70056, 0.66611 respectivement. Bottle, Directional Shading 0.8 : baseline image AUROC 0.880952, Pixel AUROC 0.894722, AUPRO 0.647858; B2-A 0.981700, 0.959273, 0.852893, depuis `results/b2_comparison/bottle/classification.csv` et `localisation.csv`. Ces resultats historiques sont preexistants et n'ont pas ete reecrits. Les resultats oracle qui utilisent les labels test sont uniquement diagnostics historiques, jamais une calibration selectionnable.

## 7. ResNet18, correctifs et problemes connus

`load_feature_extractor` resout l'URL Torchvision, cherche `torch.hub/checkpoints`, charge localement avec `weights_only=True`, instancie le meme ResNet18 sans telechargement implicite. Poids officiels places dans le cache utilisateur `C:\Users\aya\.cache\torch\hub\checkpoints\resnet18-f37072fd.pth` (46,830,571 octets), SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`; chargement CPU verifie.

Correctifs notebook deja faits : `notebooks/bottle/02_PatchCore_Baseline.ipynb` importe le calcul AUPRO partage explicitement au lieu de dependre de l'ordre d'execution (la cellule corrigee n'a pas ete rejouee dans Jupyter). `notebooks/bottle/04_B2_Feature_Alignment.ipynb` exportera les predictions stables sous les deux noms attendus lors d'une execution ulterieure autorisee. L'interruption historique sur une evaluation 25 conditions x 83 images demeure; aucune experience longue relancee. Les exports Bottle B2 `b2_predictions.csv` et `b2_stable_predictions.csv` demeurent absents; seul `b2_unstable_predictions.csv` existe. Des fonctions notebook locales peuvent diverger de `src/`; tout correctif futur doit etre limite a une divergence technique prouvee.

## 8. B3 : methode, implementation et etat

Decision scientifique consigne : alpha=0.05; rang `k=ceil((n+1)*(1-alpha))`; seuil = k-ieme valeur en ordre croissant; si k>n, seuil +inf; prediction stricte `score > threshold`. Cette convention est le quantile split-conformal superieur standard. Elle remplace la formulation ambigue "k-ieme plus grand" du sujet, incompatible avec cette borne FPR. Garantie marginale sous echangeabilite calibration/futurs normaux pour une condition fixee; aucun controle conditionnel individuel ou sous derive continue n'est revendique.

`src/b3_calibration.py` implemente rang robuste, validation des entrees, seuil exact sans interpolation, prediction stricte et valeur JSON-safe. `src/b3_pipeline.py` verifie les splits, applique les conditions `src/lighting_shift.py`, score exclusivement `target_b3` a l'aide des banques Vanilla existantes et produit checkpoints/config/timing sans ecraser des sorties differentes. Les notebooks B3 formulent H1 (couverture marginale si echangeabilite), H2 (score/carte inchanges, seul seuil/decision change), H3 (la derive apres calibration peut casser la garantie); ils preparent aussi une comparaison a sorties fixes. La cellule comparative n'a pas ete appliquee au test.

Execution CPU via le module (pas notebook entier) : 25 conditions par categorie. Bottle 1,250 scores (50 x 25), Grid 1,250, Toothbrush 475 (19 x 25), total 2,975 scores et 75 seuils. Tous les scores finis, chaque fichier source appartient a target_b3, rangs 49/49/19 respectifs, seuils concordent avec la statistique d'ordre a 1e-12. Plages seuils : Bottle 1.4559706449508667-3.0990867614746094; Grid 1.644799828529358-2.475456953048706; Toothbrush 1.693207621574402-2.3181042671203613. Nombre de scores de calibration strictement au-dessus du seuil par condition : au plus 1/50 Bottle, 1/50 Grid, 0/19 Toothbrush. Ce sont comptages sur l'echantillon de calibration, pas des FPR de test ni une preuve de performance.

Temps cumules de scoring par categorie : Bottle 312.68 s (12.507 s/condition), Grid 250.77 s (10.031), Toothbrush 67.34 s (2.694). Sorties primaires dans `results/b3/{bottle,grid,toothbrush}/`: `calibration_scores.csv`, `conformal_thresholds.csv`, `calibration_config.json`, `calibration_time.csv`, `checkpoints/` (un CSV/JSON par condition), `figures/calibration_score_distributions.png`.

Tests `python -m unittest discover -s tests -v`: 11 tests passes, 0.16 s. Couverture rangs limites, ties, entree immuable, decisions strictes, validations, inf JSON-safe, determinisme. Simulation seed 20261208, 5,000 repetitions exchangeables, n=50, alpha=.05: FPR empirique 0.0408. Simulation de derive seed 20261209: calibration N(0,1), un lot de 50, tests N(1.5,1), FPR 0.33275 (20,000 valeurs). Simulations illustratives, non observations dataset. Smoke premier `target_b3` a brightness 0.5 : Bottle 067.png score 1.648819685, Grid 248.png 1.333440661, Toothbrush 046.png 1.701312304; avec un seul score k=2, seuil infini comme attendu; durees 0.211/0.242/0.140 s.

Avant la mission d evaluation autorisee ci-dessous, aucun test final n avait ete ouvert. Le test final a maintenant ete evalue une fois pour B3 Vanilla. Aucun seuil Vanilla n a ete modifie et aucune banque reconstruite.

## 9. Decisions et garde-fous

1. Test final exclu de tout choix/calibrage; evaluation B3 a ete executee une seule fois apres autorisation explicite.
2. B3 ajuste un seuil par condition photometrique sur `target_b3`; B2+B3 utilisera `target_b2` pour alignement puis `target_b3` pour seuil, seuil distinct par methode.
3. Garder alpha=0.05 et convention croissante explicite; seuil infini lorsque l'effectif ne permet pas de garantie non triviale.
4. Comparer discrimination, calibration, localisation et incertitude; ne pas confondre FPR de calibration et garantie ou FPR test.
5. B2-A est prioritaire selon README mais ne pas presumer qu'elle est meilleure apres B3; B2-B/C restent comparateurs.
6. Smoke tests techniques ne sont pas des resultats de performance.

## 10. Statut et roadmap

Termine/execute/verifie : audit initial; integrite splits/masques/artifacts; Vanilla/B2 CPU smoke; poids ResNet verifies; correctifs notebook limites ci-dessus; B3 implementee, testee, calibree et evaluee une fois sur test final avec autorisation; B2-A/B/C+B3 implementees, calibrees sur target_b3, checkpoints valides, notebooks executes et smoke validation passe.

Planifie/en attente : evaluation appairee B2+B3 sur test final (attendre validation explicite); ablations, sensibilite n et QR1/QR4/QR5/QR6 restants; analyse QR2/QR3 des combinaisons; bootstrap/tests apparies/graines; B1 et decision B4; validation externe MVTec AD 2 selon acces; livrables article/demo et logiciels selon priorite. Ne pas lancer de longs notebooks historiques sans validation.

Prochaine etape : demander/attendre la validation utilisateur explicite avant toute evaluation des huit methodes sur le test final. Les calibrations B2+B3 sur target_b2/target_b3 sont terminees; aucune performance finale B2+B3 n'est connue.

## 11. Journal chronologique

| Date | Type | Action / resultat | Fichiers |
|---|---|---|---|
| 2026-12-08 | Audit | Cartographie, splits/masques/artifacts/notebooks/resultats; sans modification pendant audit initial. | - |
| 2026-12-08 | Preparation | Poids ResNet18 officiels exacts dans cache, SHA-256 et chargement CPU verifies; Vanilla/B2 smoke sans test final. | cache utilisateur |
| 2026-12-08 | Correction | AUPRO explicite dans notebook Bottle baseline; export futur des predictions stables ajoute au notebook B2-A. Long notebook non relance. | `notebooks/bottle/02_PatchCore_Baseline.ipynb`, `notebooks/bottle/04_B2_Feature_Alignment.ipynb` |
| 2026-12-08 | Implementation B3 | Rang conforme, calibration pipeline, tests et trois notebooks; hypothese/equations consignees avant calibration. | `src/b3_calibration.py`, `src/b3_pipeline.py`, `tests/test_b3_calibration.py`, `notebooks/*/05_B3_Conformal_Calibration.ipynb` |
| 2026-12-08 | Experience B3 | Calibration target_b3: 2,975 scores/75 seuils. Evaluation finale autorisee: 5,075 lignes image-condition; aucun recalibrage test et aucune banque reconstruite. | `results/b3/` |
| 2026-12-08 | Documentation | Contexte consolide; caracteres d'encodage notebook nettoyes. | `PROJECT_CONTEXT.md`, notebooks B3 |


## 13. Evaluation finale autorisee de Vanilla+B3 (2026-12-08)

### Protocole preregistre et provenance

L utilisateur a explicitement autorise une seule evaluation complete du test final apres la calibration de B3. Avant la premiere inference test, `results/b3/evaluation_preregistration.json` a consigne les hypotheses H1-H4 et le protocole. Hypotheses : H1 B3 reduit le FPR sous decalage; H2 les scores/cartes/ranking/localisation sont invariants et seules decisions/metriques dependantes du seuil changent; H3 un seuil plus haut peut reduire le rappel et augmenter les FN; H4 le FPR empirique sur un lot fini peut depasser alpha. Elles etaient des hypotheses, pas des resultats.

Les configurations B3 Bottle/Grid/Toothbrush ont ete verifiees : source `target_b3`, 25 conditions, listes de calibration exactement egales au split, alpha 0.05, `test_used_for_calibration_or_selection=false`. Les seuils Vanilla sont lus depuis `artifacts/{category}_threshold.json`; les seuils conformes depuis `results/b3/{category}/conformal_thresholds.csv`. Seuils Vanilla existants: Bottle 1.399990051984787, Grid 1.8203104496002198, Toothbrush 1.7158895492553712. Aucun seuil n a ete recalibre ni parametre selectionne sur le test.

Pour chaque image-condition, une seule inference a produit le score et la heatmap, partages par les deux decisions strictes. Tous les fichiers test ont ete evalues sous les 25 transformations/facteurs; les 5 conditions neutres sont separees des 20 perturbations. Les versions photo d une meme image sont appariees et ne sont pas traitees comme des images independantes. Les exports baseline historiques n avaient pas de facteur/heatmap; une nouvelle inference commune a ete sauvegardee sous `results/b3/`. En verification supplementaire, les scores neutres brightness=1 des 203 images correspondent exactement aux exports `results/baseline/{category}/test_predictions.csv` lorsqu on apparie image, type de defaut et label.

### Volumes et exports

| Categorie | Images originales test | Normales / defauts | Conditions | Lignes image-condition |
|---|---:|---:|---:|---:|
| Bottle | 83 | 20 / 63 | 25 | 2,075 |
| Grid | 78 | 21 / 57 | 25 | 1,950 |
| Toothbrush | 42 | 12 / 30 | 25 | 1,050 |
| Total | 203 | 53 / 150 | 75 categorie-condition | 5,075 |

Par categorie, les sorties sont `test_predictions.csv` (un identifiant original, score commun, seuils et decisions Vanilla/B3), `metrics_by_condition.csv`, `metrics_by_family.csv`, `summary_metrics.csv`, `latency_metrics.csv`, `decision_overhead_benchmark.csv`, `invariance_checks.json`, `evaluation_config.json`, `test_checkpoints/` (25 CSV resumables) et `test_maps/` (25 NPZ de cartes). Figures additionnelles dans `figures/`: `fpr_by_condition.png`, `f1_score_by_condition.png`, `recall_by_condition.png` (contient precision et recall), `image_auroc_by_condition.png`, `thresholds_by_condition.png`, `score_distributions_thresholds.png`, `severity_by_family_factor.png`, `severity_response.png`, `confusion_matrices.png`, les trois `heatmap_*_by_condition.png` et exemples `examples_fp_corrected.png` / `examples_fn_introduced.png` lorsqu applicables. Les sorties globales sont sous `results/b3/global_comparison/`: `metrics_by_condition.csv`, `metrics_by_family.csv`, `summary_metrics.csv`, `latency_metrics.csv`, `decision_overhead_benchmark.csv`, `invariance_checks.json`, `evaluation_config.json` et les figures `global_*.png`.

Le notebook global dedie est `notebooks/05_B3_Global_Evaluation.ipynb`. Les trois notebooks categorie `notebooks/{bottle,grid,toothbrush}/05_B3_Conformal_Calibration.ipynb` ont ete completes et executes. Quatre notebooks, nbformat valide, aucun output d erreur. Jupyter a emis des avertissements locaux Windows sur permissions du profil IPython et event loop ZMQ; ils n ont pas bloque l execution.

### Resultats reels sur le test perturbe

Macro par categorie puis condition (20 perturbations par categorie, poids egal aux conditions et categories):

| Mesure | Vanilla | Vanilla+B3 |
|---|---:|---:|
| FPR | 0.473532 | 0.085675 |
| F1 | 0.844214 | 0.835864 |
| Precision | 0.858518 | 0.961133 |
| Recall | 0.871257 | 0.781867 |
| FNR | 0.128743 | 0.218133 |
| Specificity | 0.526468 | 0.914325 |
| Image AUROC | 0.926753 | 0.926753 |
| Average Precision | 0.969111 | 0.969111 |
| Pixel AUROC | 0.960738 | 0.960738 |
| AUPRO (max FPR 0.30, 200 seuils) | 0.847220 | 0.847220 |

Ecart macro signe FPR-alpha: Vanilla +0.423532, B3 +0.035675; ecart absolu moyen par condition: 0.424325 et 0.065278. Les comptages micro sur 4,070 lignes perturbation (images repetees entre conditions) sont Vanilla TN/FP/FN/TP = 586/474/425/2575 et B3 = 987/73/699/2301; micro FPR 0.447170 -> 0.068868, micro FNR 0.141667 -> 0.233000. Ces micro-comptages ne sont pas des observations independantes.

| Categorie | FPR macro Vanilla -> B3 | F1 macro Vanilla -> B3 | Recall macro Vanilla -> B3 | Conditions de perturbation avec FPR B3 < Vanilla | Conditions avec F1 B3 > Vanilla |
|---|---:|---:|---:|---:|---:|
| Bottle | 0.657500 -> 0.022500 | 0.907716 -> 0.975290 | 1.000000 -> 0.964286 | 20/20 | 19/20 |
| Grid | 0.154762 -> 0.042857 | 0.745043 -> 0.619915 | 0.642105 -> 0.476316 | 10/20 | 7/20 |
| Toothbrush | 0.608333 -> 0.191667 | 0.879882 -> 0.912386 | 0.971667 -> 0.905000 | 14/20 | 13/20 |

Les faux positifs cumules sur les lignes image-condition toutes conditions sont Bottle 268->9, Grid 70->23, Toothbrush 156->56. Les faux negatifs sont Bottle 0->45, Grid 558->667, Toothbrush 27->67. B3 reduit fortement le FPR mais augmente les FN dans les trois categories; Grid perd du F1 macro sous decalage malgre le FPR plus faible. Globalement B3 augmente precision et specificite, mais la baisse de rappel annule legerement le gain de F1 sur les perturbations.

FPR B3 empirique > 0.05 sur 25/75 categorie-conditions: 20/60 perturbations et 5/15 neutres. Le comptage corrige l erreur de rapport : les 18 conditions Toothbrush perturbees doivent etre additionnees aux 1 Bottle et 1 Grid. Conditions perturbees concernees: Bottle Contrast=0.5 (0.10); Grid Brightness=0.5 (0.095238); Toothbrush Brightness={0.5,0.7,1.3,1.5}, Contrast={0.5,0.7,1.3,1.5}, Gamma={0.5,0.7,1.5}, Color Temperature={-0.15,0.15,0.3}, Directional Shading={0.2,0.4,0.6,0.8}. Les cinq conditions neutres Toothbrush ont egalement FPR 2/12=0.166667. Le faible effectif normal Toothbrush donne une resolution de 1/12 sur ce lot; ce FPR observe ne refute ni ne certifie a lui seul une garantie marginale, et l echangeabilite n est pas demontree.

### Invariance numerique et systeme

`invariance_checks.json` compare les sorties partagees; difference max score=0 et carte=0 par construction (une seule inference), et differences AUROC image, AP, Pixel AUROC, AUPRO=0. Les metriques dependantes du seuil changent. Les decisions CSV ont ete reconstruites numeriquement avec exactement `score > seuil` pour chaque methode.

Latence mesuree par image en memoire (pretraitement, features, kNN et heatmap; hors decodage fichier, transformation de corruption, chargement du modele/banque): Bottle mediane/P95 85.458/96.169 ms; Grid 112.832/141.806 ms; Toothbrush 82.470/112.716 ms. La calibration hors ligne (temps scoree `target_b3`, hors chargement modele/banque) est 312.684 s, 250.767 s, 67.339 s respectivement. Coreset tensoriel / taille fichier: Bottle 11.369 MiB / 11,922,550 octets; Grid 17.685 MiB / 18,545,705; Toothbrush 2.985 MiB / 3,131,945. Benchmark additionnel 60 repetitions par scope: cout median mesure de decision B3 autour de 0.079-0.084 microsecondes par ligne, vs Vanilla 0.062-0.066; ecart ~0.017-0.018 microsecondes. C est une micro-mesure Python (boucle et timer inclus), ne pas l interpreter comme latence end-to-end.

### Hypotheses, QR et limites

- H1: FPR macro baisse sous perturbations dans chaque categorie, mais ne tombe pas toujours a 5%; 20/60 conditions perturbees et 5/15 neutres depassent alpha empiriquement (Bottle 1, Grid 1, Toothbrush 18 perturbees + 5 neutres).
- H2: verifiee numeriquement: ranking, AP, cartes et metriques pixel identiques par seuil, car le score et heatmap sont communs.
- H3: supportee par les resultats: rappel baisse sous perturbation dans les trois categories; FN augmentent nets dans toutes.
- H4: observation compatible: le FPR empirique depasse alpha dans certains lots. La garantie est marginale et conditionnelle a l echangeabilite, pas un plafond pour chaque lot ni chaque image.
- QR1: non traitee par cette evaluation (pas d analyse derive de statistiques/features).
- QR2: repondue pour Vanilla vs B3 sur les 3 categories/25 conditions: classement invariant mais F1 peut se degrader (Grid) alors que FPR diminue.
- QR3: apport individuel B3 compare a Vanilla; aucune combinaison B2+B3 dans cette experience.
- QR4: calibration utilise n=50/50/19; aucune courbe de sensibilite n ni bootstrap.
- QR5: latence inference, benchmark decision, memoire et temps B3 sont mesures; pas de mesure GPU ni p95 global service.
- QR6: seulement changements photometriques; flou, perspective et anomalies logiques non testes.

### Problemes et statut

Lors de la reprise notebook, une difference de dernier bit apres aller-retour float CSV/JSON a bloque un sidecar. Correctif certain dans `src/b3_pipeline.py`: tolerance absolue 1e-12 lors de la comparaison du seul seuil, sans reecrire le sidecar; les champs de protocole doivent rester identiques. Les poids, banques, seuils et exports de calibration n ont pas change. Un libelle de scope de latence a ete corrige et les versions precedentes du seul libelle conservees sous `latency_metrics_pre_scope_correction.csv`.

Tests unitaires: 11/11 reussis apres l evaluation. Smoke metriques synthetiques: AUROC/AP/Pixel AUROC/AUPRO identiques entre seuils. Aucun test utilise pour la calibration ou selection, aucune reconstruction de banque, aucun commit/push. Les corrections des anciens notebooks Bottle Baseline et B2-A restent non validees; leur interruption/export manquant reste un point de reproductibilite.

Etat du cahier: B3 Vanilla finale executee et verifiee; B1, B2+B3, B4, courbes n, ablations, intervalles bootstrap/tests apparies multi-seed, QR1/QR6, validation externe et livrables finaux restent a faire selon priorite. Attendre la validation de l utilisateur avant B2-A+B3, B2-B+B3 ou B2-C+B3.

| Date | Type | Action / resultat | Fichiers |
|---|---|---|---|
| 2026-12-08 | Preregistration | Hypotheses et protocole B3 Vanilla test final inscrits avant la premiere inference test; provenance target_b3 et test disjoint verifies. | `results/b3/evaluation_preregistration.json` |
| 2026-12-08 | Evaluation finale | 203 images x 25 conditions = 5,075 lignes image-condition; toutes categories, metriques, masques, seuils Vanilla/B3, cartes et checkpoints sauvegardes. Aucun fit/calibrage sur test. | `src/b3_evaluation.py`, `results/b3/{bottle,grid,toothbrush}/` |
| 2026-12-08 | Comparaison | Scores neutres brightness=1 identiques bit a bit aux anciens exports baseline pour les 203 images. Invariance scores/cartes/ranking/localisation confirmee dans les sorties appairees. | `results/b3/*/invariance_checks.json`, exports baseline historiques |
| 2026-12-08 | Documentation/figures | Notebooks de categorie et notebook global executes; agregations et figures globales generees; mesures latency de scope clarifiees. | `notebooks/*/05_B3_Conformal_Calibration.ipynb`, `notebooks/05_B3_Global_Evaluation.ipynb`, `results/b3/` |


## 14. Calibration B2+B3 complete et correction du comptage B3 (2026-12-08; statut avant section 15)

### Reconciliation B3 Vanilla

Les CSV `results/b3/{category}/metrics_by_condition.csv` contiennent les deux methodes Vanilla et Vanilla+B3. Le recomptage filtre explicitement `method == Vanilla+B3` et compte strictement `fpr > 0.05` (une egalite a alpha ne compte pas comme depassement). Resultat corrige : **20/60 conditions perturbees**, **5/15 conditions neutres**, donc **25/75 categorie-conditions**. Detail : Bottle 1/20 perturbee et 0/5 neutre; Grid 1/20 et 0/5; Toothbrush 18/20 et 5/5. Le total depassant alpha par categorie est Bottle 1/25, Grid 1/25, Toothbrush 23/25. Les deux depassements perturbees hors Toothbrush sont Bottle Contrast=0.5 (FPR 0.10, 2/20) et Grid Brightness=0.5 (0.095238, 2/21). Le detail des 18 conditions perturbees Toothbrush demeure liste a la section 13. Aucun CSV de resultats ou seuil B3 n'a ete change.

### Hypotheses preregisterees et protocole

Avant le premier score B2+B3, `results/b2_b3/evaluation_preregistration.json` a fige quatre hypotheses H1-H4 : reduction potentielle des faux positifs apres calibration sur les scores alignes; invariance des scores/cartes quand seul B3 est ajoute a une variante B2 fixee; possibilite (non garantie) de limiter la perte de rappel B3, notamment sur Grid; et rappel que le FPR empirique d'un lot fini peut depasser alpha. Ce sont des hypotheses, pas des conclusions. Aucun choix ni ajustement n'a utilise le test final.

Le calcul conserve ResNet18 ImageNet1K_V1, Layer2+Layer3, 224x224, coreset Vanilla existant, 25 conditions et alpha=0.05. B2-A utilise la moyenne/ecart-type canal source `reference` et cibles estimees condition par condition sur `target_b2`; les canaux cible std <=1e-4 sont laisses inchanges. B2-B applique les stats spatiales par image et les stats de reference, sans fit de batch cible. B2-C estime moyennes/covariances source depuis `reference`, cibles depuis `target_b2`; covariances en float64, correction d'echantillon n-1, symetrisation, ridge=max(1e-8, 1e-3*mean(diag(source_cov))), valeurs propres negatives tronquees a zero. Pour chaque condition, les scores alignes proviennent d'images `target_b3` disjointes de `target_b2`; le seuil est calcule depuis ces scores par rang ascendant k=ceil((n+1)*(1-alpha)) et prediction stricte score > seuil. Les variantes B2 et B2+B3 utilisent les memes fonctions et scores; B3 ne fait que definir le seuil/la decision.

Les stats B2 existantes sous `artifacts/*_b2*_stats.pt` n'ont pas ete remplacees. Des statistiques dediees et conditionnelles ont ete recalculees depuis les partitions autorisees, car A/C necessitent le domaine photometrique exact de `target_b2`; elles sont tracees sous `results/b2_b3/{category}/{variant}/alignment_stats/`. Les banques `artifacts/{category}_memory_bank.pt` n'ont pas ete reconstruites. Les SHA-256 inscrits en configuration sont identiques aux fichiers finaux et le module rev?rifie le hash avant/apres chaque categorie.

### Scores, seuils, temps et fichiers

| Categorie | Scores par variante | Seuils par variante | Rang | Score partage extraction + scoring (s) | Duree bout-en-bout fichiers (s, approx.) |
|---|---:|---:|---:|---:|---:|
| Bottle | 1,250 | 25 | 49 | 384.0 | 481.6 |
| Grid | 1,250 | 25 | 49 | 543.1 | 662.8 |
| Toothbrush | 475 | 25 | 19 | 131.5 | 171.4 |
| Total (3 variantes incluses dans les scores) | 8,925 | 225 | - | 1,058.7 | 1,315.8 |

Les temps de scoring communs sont partages entre les trois variantes dans chaque condition et ne doivent pas etre additionnes trois fois; ils excluent le fit des stats B2, le chargement modele/banque et l'ecriture des fichiers. La duree bout-en-bout approx. est l'intervalle filesystem entre la creation de la configuration de categorie et l'ecriture de provenance finale; elle inclut fit B2, scoring et exports. Les deux mesures ont des perimetres differents.

Plages verifiees des seuils conformes : Bottle B2-A 1.468217-2.224137, B2-B 1.404989-2.229382, B2-C 1.499020-1.904991; Grid B2-A 1.780128-2.168488, B2-B 2.471828-2.710663, B2-C 2.655469-3.860532; Toothbrush B2-A 1.747215-2.061841, B2-B 1.782681-2.086875, B2-C 2.485749-4.109330. Tous les scores sont finis, les 25 conditions et rangs attendus sont presents pour chaque variante et le recalcul exact des seuils concorde avec les exports.

Chaque dossier `results/b2_b3/{category}/{variant}/` comprend `calibration_scores.csv`, `conformal_thresholds.csv`, `calibration_config.json`, `calibration_time.csv`, 25 checkpoints dans `checkpoints/`, `alignment_stats/` et `figures/calibration_distributions.png`. A/C ont 25 fichiers `target_b2_*.pt` par categorie; B2-B a ses stats sources et calcule les stats cibles dans chaque image. `alignment_stats/provenance.json` enregistre les identifiants/chemins reference, target_b2 et target_b3. `threshold_comparison_vanilla_b3.csv` joint les seuils par condition a titre descriptif seulement; les echelles de score ne sont pas comparables et aucun seuil Vanilla n'est applique a un score aligne. Le protocole appaire des huit methodes et le budget des normales cibles sont decrits dans `results/b2_b3/eight_method_evaluation_plan.json`.

### Smoke tests, notebooks et tests logiciels

`results/b2_b3/smoke_test_report.json` conserve un smoke CPU sur une seule image de validation par categorie, sous Brightness=0.7, pour chacune des variantes. Pour les neuf passes, layer2=(1,128,28,28), layer3=(1,256,14,14), 784 scores de patches, carte finie 224x224, score fini et decision B3 calculee. Aucun NaN/Inf detecte. Une image Grid de validation (054.png) depasse son seuil B2-B dans ce seul smoke; ce n'est pas une mesure de performance et n'a servi a aucun ajustement. Le test specifique verifie aussi que la decision conforme ne modifie pas le score ni la carte deja calcules.

Les notebooks `notebooks/{bottle,grid,toothbrush}/06_B2_B3_Combination.ipynb` ont ete executes sans erreur apres reprise des checkpoints; chacun affiche splits, controles numeriques, distributions par condition, seuils B2+B3, comparaison descriptive aux seuils B3 Vanilla, et temps partage. Figures inspectees visuellement; le titre a ete normalise en caracteres ASCII. Avertissements non bloquants Windows/ZMQ sur profil IPython et event loop. `python -m unittest discover -s tests -v`: 16 tests passent; `py_compile` et validation nbformat passent. Une erreur pandas transitoire pendant le controle final (`frame.rank` resolu comme methode) a ete corrigee en `frame["rank"]`; reprise complete des 9 ensembles de checkpoints ensuite validee. La reprise a ete optimisee pour ne pas refaire les decompositions CORAL ni recharger les statistiques lorsque les checkpoints existent; les sorties numeriques n ont pas change.

### Divergences B2 historiques confirmees

Dans `notebooks/bottle/04_B2_Feature_Alignment.ipynb`, la cellule 23 contient une definition B2-A sans garde-fou basse variance, mais la cellule 42 redefinit B2-A avec `torch.where(std_t > 1e-4, corrected, feature)`. Cette seconde definition stable est celle concordante avec `src/b2_alignment.py` et retenue par les comparaisons; l'experience presente utilise le module partage. Les fonctions B2-B et CORAL du notebook Bottle concordent avec le module partage sur les formules observees. Grid et Toothbrush importent directement les fonctions partagees pour B2-A/B/C. Aucun de ces notebooks historiques n'a ete modifie dans cette phase.

### Etat des exigences, limites et prochaine etape

- Implemente, execute et verifie : B2-A+B3, B2-B+B3, B2-C+B3 pour calibrer uniquement sur normales target_b3; 8,925 scores finis; 225 seuils; sorties resumables; notebooks; tests; protocole future evaluation.
- Au terme de la mission de calibration, l'evaluation B2+B3 sur le test, la comparaison appairee, le bootstrap et la validation externe n'etaient pas executes. L'autorisation explicite ulterieure et les resultats de l'evaluation sont consignes en section 15.
- Statut QR avant l'evaluation: QR1 non traite; QR2 traite seulement pour Vanilla/B3; QR3 calibration prete; QR4 sensibilite au nombre de cibles non faite; QR5 latences B2+B3 et memoire a mesurer; QR6 shifts non photometriques non traites. Statut mis a jour en section 15.
- Le probleme Notebook Bottle Baseline `compute_aupro` et le notebook Bottle B2-A interrompu/exports absents n'ont pas ete modifies dans cette mission, conformement a leur verification separee.
- Prochaine etape a cette date : attendre l'autorisation avant tout acces au test final. L'autorisation a ensuite ete donnee; voir l'evaluation terminee en section 15. Ne pas utiliser le test pour ajustement.

### Journal chronologique (ajout)

| Date | Type | Action / resultat | Fichiers |
|---|---|---|---|
| 2026-12-08 | Recompte B3 | Correction documentee 18/60 vers 20/60 perturbations; neutres 5/15; total 25/75. CSV et seuils intacts. | `PROJECT_CONTEXT.md`, `results/b3/*/metrics_by_condition.csv` (lecture seule) |
| 2026-12-08 | Preregistration B2+B3 | H1-H4 et partitions/hyperparametres inscrits avant les scores. | `results/b2_b3/evaluation_preregistration.json` |
| 2026-12-08 | Implementation/calibration | Pipeline partage, statistiques A/B/C conditionnelles, checkpoints, 8,925 scores, 225 seuils; banques existantes intactes. | `src/b2_b3_pipeline.py`, `results/b2_b3/` |
| 2026-12-08 | Verification | 16/16 tests passent, smoke neuf combinaisons sur validation, tous les checkpoints repris/validees et notebooks executes. | `tests/test_b2_b3_pipeline.py`, `results/b2_b3/smoke_test_report.json`, `notebooks/*/06_B2_B3_Combination.ipynb` |
| 2026-12-08 | Plan futur | Evaluation appairee sans lancement, mesures, bootstrap et budget cible documentes. | `results/b2_b3/eight_method_evaluation_plan.json` |

## 15. Evaluation finale appairee des huit methodes (2026-12-08)

Cette section met a jour les statuts precedents qui indiquaient que le test final n'etait pas encore evalue. L'utilisateur a explicitement autorise l'evaluation complete dans la mission du 2026-12-08. Les seuils, statistiques et banques etaient deja fixes; aucun parametre ni methode n'a ete selectionne ou ajuste sur le test.

### Protocole execute et volumes verifies

Le protocole conserve Bottle, Grid, Toothbrush, les 203 images test originales et 25 conditions par categorie (5 neutres et 20 perturbees). Chaque condition est transformee a la volee, puis passe dans ResNet18 ImageNet1K_V1, Layer2+Layer3, entree 224x224, coreset Vanilla 10% existant et 1-NN euclidien. B2-A stable, B2-B et B2-C lisent leurs statistiques enregistrees de calibration. B2 seule applique strictement le seuil Vanilla historique au score aligne; les combinaisons B2+B3 utilisent le seuil conforme fixe pour la variante et la condition. Aucune banque ni seuil n'a ete reconstruit ou modifie.

Les exports sont sous `results/b2_b3/{bottle,grid,toothbrush}/test_evaluation/` et globalement sous `results/b2_b3/global_comparison/`.

| Categorie | Images test | Image-conditions | Scores B2 (3 variantes) | Decisions (8 methodes) | Metriques condition-methode |
|---|---:|---:|---:|---:|---:|
| Bottle | 83 | 2,075 | 6,225 | 16,600 | 200 |
| Grid | 78 | 1,950 | 5,850 | 15,600 | 200 |
| Toothbrush | 42 | 1,050 | 3,150 | 8,400 | 200 |
| Total | 203 | 5,075 | 15,225 | 40,600 | 600 |

Zero doublon sur les cles (categorie, chemin original, transformation, facteur), avec un score par variante et decision par methode. Scores, decisions, cartes et metriques de performance sont finis (sans NaN/Inf); les champs de latence impossibles a separer, dont fit B2, restent explicitement manquants. Les seuils historiques Vanilla/B3 sont presents dans chaque ligne condition-methode. Les images originales sont conservees dans les CSV pour les analyses appariees et bootstrap ulterieurs. Les conditions neutres comptent 1,015 image-conditions; les 20 conditions perturbees comptent **4,060** (203 x 20). Ce compte corrige l'ancienne mention erronee de 4,070 pour l'evaluation Vanilla/B3.

### Resultats globaux sur les conditions perturbees

Agregation macro: moyenne des conditions dans chaque categorie, puis moyenne a poids egal entre categories. Pixel AUROC et AUPRO sont les moyennes par condition (AUPRO: FPR max 0.30, 200 seuils). Les colonnes micro regroupent les decisions sur image-conditions; une meme image originale reapparait sous plusieurs transformations et ces comptes ne sont donc pas des observations independantes.

| Methode | FPR macro | Recall macro | F1 macro | Image AUROC | AP | Pixel AUROC | AUPRO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 0.47353 | 0.87126 | 0.84421 | 0.92675 | 0.96911 | 0.96074 | 0.84722 |
| Vanilla+B2-A | 0.33476 | 0.87696 | 0.87036 | 0.94243 | 0.97412 | 0.96352 | 0.86124 |
| Vanilla+B2-B | 0.70056 | 0.98722 | 0.88143 | 0.88987 | 0.95910 | 0.96427 | 0.86774 |
| Vanilla+B2-C | 0.66611 | 0.97749 | 0.88056 | 0.88721 | 0.93523 | 0.93101 | 0.76813 |
| Vanilla+B3 | 0.08568 | 0.78187 | 0.83586 | 0.92675 | 0.96911 | 0.96074 | 0.84722 |
| Vanilla+B2-A+B3 | 0.08389 | 0.82096 | 0.86888 | 0.94243 | 0.97412 | 0.96352 | 0.86124 |
| Vanilla+B2-B+B3 | 0.07556 | 0.70680 | 0.75310 | 0.88987 | 0.95910 | 0.96427 | 0.86774 |
| Vanilla+B2-C+B3 | 0.02099 | 0.55295 | 0.61099 | 0.88721 | 0.93523 | 0.93101 | 0.76813 |

Micro image-condition FPR/recall, a titre descriptif: Vanilla 0.44717/0.85833; B2-A 0.29906/0.86333; B2-B 0.69245/0.99233; B2-C 0.61415/0.97433; Vanilla+B3 0.06887/0.76700; B2-A+B3 0.06887/0.80833; B2-B+B3 0.05283/0.68067; B2-C+B3 0.02358/0.55967. Le denominateur perturbe micro est 4,060 par methode.

### Resultats par categorie (perturbations)

| Categorie | Methode | FPR | Recall | F1 | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---:|---:|---:|---:|---:|---:|
| Bottle | Vanilla | 0.6575 | 1.0000 | 0.9077 | 0.9872 | 0.9724 | 0.9012 |
| Bottle | B2-A | 0.3650 | 1.0000 | 0.9469 | 0.9977 | 0.9791 | 0.9227 |
| Bottle | B2-B | 0.3100 | 1.0000 | 0.9550 | 0.9963 | 0.9768 | 0.9198 |
| Bottle | B2-C | 0.4900 | 1.0000 | 0.9287 | 0.9999 | 0.9810 | 0.9253 |
| Bottle | Vanilla+B3 | 0.0225 | 0.9643 | 0.9753 | 0.9872 | 0.9724 | 0.9012 |
| Bottle | B2-A+B3 | 0.0225 | 0.9960 | 0.9945 | 0.9977 | 0.9791 | 0.9227 |
| Bottle | B2-B+B3 | 0.0100 | 0.9905 | 0.9935 | 0.9963 | 0.9768 | 0.9198 |
| Bottle | B2-C+B3 | 0.0350 | 1.0000 | 0.9945 | 0.9999 | 0.9810 | 0.9253 |
| Grid | Vanilla | 0.1548 | 0.6421 | 0.7450 | 0.8703 | 0.9213 | 0.7699 |
| Grid | B2-A | 0.0976 | 0.6509 | 0.7698 | 0.8973 | 0.9228 | 0.7857 |
| Grid | B2-B | 1.0000 | 1.0000 | 0.8444 | 0.7695 | 0.9272 | 0.8062 |
| Grid | B2-C | 0.5167 | 0.9325 | 0.8785 | 0.6976 | 0.8243 | 0.5052 |
| Grid | Vanilla+B3 | 0.0429 | 0.4763 | 0.6199 | 0.8703 | 0.9213 | 0.7699 |
| Grid | B2-A+B3 | 0.0500 | 0.5368 | 0.6829 | 0.8973 | 0.9228 | 0.7857 |
| Grid | B2-B+B3 | 0.0000 | 0.2149 | 0.3516 | 0.7695 | 0.9272 | 0.8062 |
| Grid | B2-C+B3 | 0.0238 | 0.0439 | 0.0814 | 0.6976 | 0.8243 | 0.5052 |
| Toothbrush | Vanilla | 0.6083 | 0.9717 | 0.8799 | 0.9228 | 0.9885 | 0.8706 |
| Toothbrush | B2-A | 0.5417 | 0.9800 | 0.8945 | 0.9324 | 0.9886 | 0.8754 |
| Toothbrush | B2-B | 0.7917 | 0.9617 | 0.8448 | 0.9038 | 0.9889 | 0.8773 |
| Toothbrush | B2-C | 0.9917 | 1.0000 | 0.8345 | 0.9642 | 0.9877 | 0.8739 |
| Toothbrush | Vanilla+B3 | 0.1917 | 0.9050 | 0.9124 | 0.9228 | 0.9885 | 0.8706 |
| Toothbrush | B2-A+B3 | 0.1792 | 0.9300 | 0.9293 | 0.9324 | 0.9886 | 0.8754 |
| Toothbrush | B2-B+B3 | 0.2167 | 0.9150 | 0.9142 | 0.9038 | 0.9889 | 0.8773 |
| Toothbrush | B2-C+B3 | 0.0042 | 0.6150 | 0.7571 | 0.9642 | 0.9877 | 0.8739 |

Sur conditions neutres, les scores et performances de ranking retrouvent en general les controles historiques. Le tableau detaille des huit methodes, conditions neutres et perturbations, familles et severites est dans `summary_metrics.csv`, `metrics_by_condition.csv`, `metrics_by_family.csv`, `metrics_by_severity.csv` pour chaque categorie.

### Lecture scientifique, calibration conforme et hypotheses

- B2-A est la seule variante qui ameliore clairement et de maniere coherente le ranking macro perturbe par rapport a Vanilla (Image AUROC 0.92675 vers 0.94243) et reduit son FPR sous le seuil Vanilla. B2-B et B2-C peuvent ameliorer pixel-AUPRO ou recall, mais leurs effets image-ranking et decision varient fortement selon categorie.
- B3 ne change pas le classement des scores ni les cartes; il change seulement les decisions via le seuil. Dans la moyenne macro perturbee, B3 seul reduit FPR 0.47353 -> 0.08568, mais le recall diminue 0.87126 -> 0.78187 et F1 baisse legerement 0.84421 -> 0.83586.
- B2-A+B3 fait mieux que Vanilla+B3 sur FPR macro perturbe (0.08389 contre 0.08568), recall (0.82096 contre 0.78187), F1 (0.86888 contre 0.83586) et ranking; Bottle preserve les gains, Grid regagne 0.0605 de recall (0.4763 -> 0.5368), avec FPR 0.0500; Toothbrush gagne legerement recall et F1.
- B2-B+B3 ne domine pas globalement: recall et F1 chutent face a Vanilla+B3, surtout sur Grid. B2-C+B3 obtient le FPR macro le plus bas (0.02099) mais perd du recall (0.55295), avec degradation severe sur Grid (recall 0.0439) et Toothbrush (0.6150). Ce compromis negatif doit rester visible; aucun resultat test n'est utilise pour reajuster.
- Ranking/localisation B2 vs B2+B3 sont invariants numeriquement. Les controles de scores et cartes utilisent respectivement une colonne de score et un fichier de carte partages entre les deux decisions; differences AUROC image, AP, Pixel AUROC et AUPRO sont 0 pour chacune des quatre paires Vanilla/B3, B2-A/B2-A+B3, B2-B/B2-B+B3 et B2-C/B2-C+B3.
- FPR empirique strictement superieur a alpha=0.05 par condition, sur les 20 perturbees / 5 neutres de chaque categorie: Vanilla+B3 Bottle 1/20 et Grid 1/20, Toothbrush 18/20; en neutre 0/5, 0/5, 5/5. B2-A+B3: 2/20, 2/20, 19/20 perturbees; 0/5, 0/5, 5/5 neutres. B2-B+B3: 0/20, 0/20, 19/20 perturbees; 0/5, 0/5, 5/5 neutres. B2-C+B3: 2/20, 3/20, 1/20 perturbees; 0/5 neutres dans les trois categories. L'egalite FPR=0.05 n'est pas comptee comme depassement.
- Ces taux empiriques portent sur un lot test fini (12 normales Toothbrush, donc pas de resolution plus fine que 1/12 pour une seule condition). La garantie split-conformal est marginale et depend d'echangeabilite calibration/test au sein du regime considere; elle ne garantit pas FPR <= 5% pour chaque condition, categorie ou lot fini. Les depassements observes ne conduisent pas a changer les seuils.
- H1 est partiellement soutenue: B3 reduit le FPR dans les trois categories mais le cible 5% n'est pas atteint partout. H2 est confirmee numeriquement. H3 est partiellement soutenue par B2-A pour Grid et la macro, pas uniformement (B2-B/C degradent Grid). H4 est illustree par les depassements empiriques et la taille finie des lots.

### Cout, donnees cibles, incertitudes et limitations

Latence inferentielle mesuree sur les images deja chargees: preprocessing, ResNet, alignement B2, pooling, 1-NN et carte inclus; lecture fichier, corruption photometrique et chargement modele/banque exclus. p50/p95 sont dans `latency_metrics.csv`. p50 Vanilla p95 par categorie: Bottle 85.458/96.169 ms; Grid 112.832/141.806 ms; Toothbrush 82.470/112.716 ms. p50/p95 des variantes B2-A: Bottle 96.639/121.986 ms; Grid 120.408/157.541 ms; Toothbrush 81.212/104.444 ms. B2-B: 98.861/125.483, 122.259/162.636, 82.749/107.862 ms. B2-C: 96.292/123.863, 120.661/162.267, 80.523/104.157 ms. Les decisions strictes sont aussi mesurees dans `decision_overhead_benchmark.csv` (60 repetitions, comparaisons Python par score) et repercutees dans les latences; ce microbenchmark n'est pas une latence de service.

Memoire du coreset en MiB: Bottle 11.369, Grid 17.685, Toothbrush 2.985 pour toutes les methodes. Stockage des stats B2 source/cible conditionnelles: B2-A environ 0.142 MiB par categorie; B2-B 0.005 MiB; B2-C 16.391 MiB stockes; parametres CORAL actifs environ 0.315 MiB. Les temps de fit B2 n'avaient pas ete separement chronometres lors de la calibration d'origine; `b2_stat_fit_seconds_separate` demeure manquant. Le scoring de calibration B3 Vanilla existant prend 312.684/250.767/67.339 s; le scoring target_b3 B2+B3 partage enregistre 384.0/543.1/131.5 s par categorie et ne doit pas etre somme sur les trois variantes. L'estimation filesystem bout-en-bout calibration B2+B3 est environ 481.6/662.8/171.4 s; elle inclut fitting, scoring et exports mais n'isole pas le fit.

Budget de normales cible (reference exclue du total cible): Bottle/Grid Vanilla 0, B2-A/C 20, B2-B 0, B3 50, A/C+B3 70, B+B3 50; Toothbrush 0, 5, 0, 19, 24 et 19 respectivement. Ces methodes n'ont pas des budgets cibles identiques.

Les tests de regression `python -m unittest discover -s tests -v`: 16/16 passent apres les changements du pipeline; `py_compile src/eight_method_evaluation.py` passe. Trois notebooks de categorie ont recu une cellule de rapport finale executee; `notebooks/06_B2_B3_Global_Comparison.ipynb` est cree et execute. Avertissements locaux de permissions IPython et boucle evenement Windows/ZMQ non bloquants. Aucune experience longue n'a ete relancee apres l'evaluation; aucune banque ou calibration changee.

L'evaluation complete ne comprend pas les intervalles bootstrap/test d'hypotheses appariees, les courbes de sensibilite au nombre de cibles, les ablations exigees (couches/coreset/graines), QR1 (association derive feature-performance), QR6 (shifts non photometriques), ni validation externe MVTec AD 2. Les identifiants image sont preserves pour les tests appariees et bootstrap futurs. Les comparaisons restent descriptives et ne demontrent pas une generalisation au-dela des categories et transformations evaluees.

### Artefacts et checklist d'avancement

- Evaluation et sorties: `src/eight_method_evaluation.py`; `results/b2_b3/{category}/test_evaluation/{test_predictions.csv,method_predictions_long.csv,aligned_test_scores.csv,metrics_by_condition.csv,metrics_by_family.csv,metrics_by_severity.csv,summary_metrics.csv,latency_metrics.csv,decision_overhead_benchmark.csv,target_data_budget.csv,fpr_alpha_exceedances.csv,invariance_checks.json,evaluation_config.json}`.
- Global: `results/b2_b3/global_comparison/` contient les aggregations macro/micro, `metrics_by_family_global.csv`, `metrics_by_severity_global.csv`, preregistration, `evaluation_config.json`, figures et `examples/selected_failure_cases.csv`.
- Cartes resumables: `results/b2_b3/{category}/{b2_a,b2_b,b2_c}/test_evaluation/checkpoints/` et `test_maps/`; les checkpoints sont associes aux chemins images et conditions.
- Figures par categorie: FPR/F1/precision/recall, ranking et localisation par condition, heatmaps, distributions, seuils, severite, matrices de confusion, et cas `example_*.png` (FP corriges/introduits, FN apres seuil, anomalies detectees). Figures globales incluent les huit methodes, trade-off FPR/recall, severite, cout et budget cible.
- Invariants de protection: les hashes de banques, seuils, configs de calibration et stats B2 apres evaluation egalent ceux du preflight; les exports Vanilla/B3 sont numeriquement identiques aux 50 lignes originales par categorie (max diff numerique 0).
- Git: le code, tests, notebooks et contexte de cette phase sont publies sur `origin/aya-finalisation` dans le commit `41130f7` (`Add conformal B2 evaluation pipeline`). Les sorties `results/b2_b3/`, `results/b3/` et le document `docs/sujet_LightShift_PatchCore.docx` restent locaux et hors commit. Aucune modification de partition, banque ou seuil source n'a ete faite pour la publication.
- QR1: reste a traiter. QR2: mesure ranking vs decisions pour huit methodes. QR3: variantes individuelles et combinaisons evaluees, ablations statistiques restent. QR4: budgets observes et traces, sensibilite n reste. QR5: latence p50/p95, memoire et calibration documentees; fit B2 separe manque. QR6: reste a traiter.
- Implemente: pipeline d'evaluation resumable et notebooks de rapport. Execute: test complet et metriques sur 5,075 image-conditions. Verifie: hashes, partitions, seuils, volumes, doublons, finitude, invariances, concordance des exports Vanilla/B3 et tests logiciels. Planifie: bootstrap, ablations, QR1/QR4/QR6, B1 et B4 optionnelle.
- Prochaine etape: **attendre la validation utilisateur avant B1**. Les resultats test ne doivent pas guider un ajustement supplementaire des seuils ou hyperparametres.

### Journal chronologique (ajout evaluation finale)

| Date | Type | Action / resultat | Fichiers |
|---|---|---|---|
| 2026-12-08 | Autorisation/protocole | Autorisation explicite pour les huit methodes sur le test final; preregistration existante relue et aucune selection sur test. | `results/b2_b3/evaluation_preregistration.json`, `results/b2_b3/eight_method_evaluation_plan.json` |
| 2026-12-08 | Implementation | Module appaire resumable, preflight de splits/hashes/seuils, checkpoints par condition, sorties et mesures; correctifs techniques de chemins provenance, cardinalite des labels, reprise CSV et latence. | `src/eight_method_evaluation.py` |
| 2026-12-08 | Evaluation test | 5,075 image-conditions; 15,225 scores B2; 40,600 decisions; 600 lignes condition-methode; aucun doublon, NaN/Inf, fuite ou modification des hashes proteges. | `results/b2_b3/{category}/test_evaluation/`, `results/b2_b3/global_comparison/` |
| 2026-12-08 | Analyse/figures | Tables macro/micro, famille, severite, FPR-alpha, couts, budget, invariances, comparaisons visuelles d'erreurs, 12 exemples category-cas. | `results/b2_b3/global_comparison/figures/`, `results/b2_b3/global_comparison/examples/` |
| 2026-12-08 | Notebooks/tests | Cellules de rapport executees dans les 3 notebooks de combinaison; notebook global cree et execute; 16/16 tests passent, compilation module valide. | `notebooks/{bottle,grid,toothbrush}/06_B2_B3_Combination.ipynb`, `notebooks/06_B2_B3_Global_Comparison.ipynb`, `tests/` |
| 2026-12-08 | Publication | Modules, tests, notebooks et `PROJECT_CONTEXT.md` publies sur la branche distante `aya-finalisation`; sorties d'experience volumineuses exclues du commit. | Commit `41130f7`, `origin/aya-finalisation` |
