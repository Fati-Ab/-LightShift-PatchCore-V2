\# LightShift-PatchCore V2



\## 1. Présentation du projet



LightShift-PatchCore est un projet de détection d'anomalies industrielles visant à améliorer la robustesse de PatchCore face aux variations d'éclairage, sans réentraîner le réseau de neurones préentraîné.



Le projet repose sur l'analyse de l'impact des transformations photométriques sur les caractéristiques extraites, les scores d'anomalie, la localisation des défauts et le seuil de décision.



\## 2. Problématique



PatchCore présente de très bonnes performances dans des conditions d'éclairage contrôlées. Cependant, dans un environnement industriel réel, les variations d'éclairage peuvent modifier les caractéristiques des images, même lorsque les objets sont normaux.



Ces variations entraînent deux problèmes principaux :



\- Un décalage de la distribution des caractéristiques (Feature Drift).

\- Une mauvaise calibration du seuil de décision, entraînant notamment une augmentation des faux positifs.



L'objectif est de rendre PatchCore plus robuste face à ces perturbations, sans réentraînement du CNN.



\## 3. Approche proposée



Le projet repose sur trois méthodes complémentaires :



| Méthode | Description | État |

|---|---|---|

| Baseline | Implémentation de PatchCore avec ResNet18 | Terminée |

| B1 | Construction d'une Memory Bank robuste par augmentation photométrique | À réaliser |

| B2-A | Alignement des moyennes et écarts-types des caractéristiques | Terminée |

| B2-B | Instance Normalization | À réaliser |

| B2-C | Alignement des covariances avec CORAL | À réaliser |

| B3 | Recalibration conforme du seuil de décision | À réaliser |

| B2 + B3 | Combinaison de l'alignement et de la recalibration | À réaliser |



\## 4. Architecture générale



```text

Image d'entrée

&#x20;      |

&#x20;      v

Prétraitement et normalisation

&#x20;      |

&#x20;      v

ResNet18 préentraîné et gelé

&#x20;      |

&#x20;      v

Extraction des caractéristiques

&#x20;      |

&#x20;      v

Layer2 + Layer3

&#x20;      |

&#x20;      v

Alignement statistique (B2)

&#x20;      |

&#x20;      v

Extraction des vecteurs de patches

&#x20;      |

&#x20;      v

KNN <---- Memory Bank (B1)

&#x20;      |

&#x20;      v

Score et carte d'anomalie

&#x20;      |

&#x20;      v

Recalibration du seuil (B3)

&#x20;      |

&#x20;      v

Classification : normale / anormale

```



Cette architecture représente la solution cible. Le réseau ResNet18 reste gelé durant toutes les expérimentations.



\## 5. Jeu de données



Le projet utilise le dataset \*\*MVTec Anomaly Detection (MVTec AD)\*\*, principalement la catégorie Bottle.



\### Composition du dataset



| Données | Nombre d'images |

|---|---:|

| Images normales d'entraînement | 209 |

| Images normales de test | 20 |

| Broken Large | 20 |

| Broken Small | 22 |

| Contamination | 21 |

| Total des images de test | 83 |



Les images anormales disposent également de masques Ground Truth permettant d'évaluer la localisation des défauts.



\### Séparation des données



Les 209 images normales d'entraînement sont divisées en sous-ensembles indépendants.



| Sous-ensemble | Nombre d'images | Rôle |

|---|---:|---|

| Reference | 99 | Construction de la Memory Bank |

| Validation | 20 | Validation des méthodes |

| Calibration Source | 20 | Calcul du seuil initial |

| Target B2 | 20 | Calcul des statistiques cible |

| Target B3 | 50 | Recalibration du seuil |

| Total | 209 | |



Les 83 images de test sont réservées à l'évaluation.



\## 6. Technologies utilisées



\- Python 3.11

\- PyTorch

\- Torchvision

\- ResNet18

\- Scikit-learn

\- NumPy

\- Pandas

\- Matplotlib

\- SciPy

\- Jupyter Notebook

\- Visual Studio Code

\- Git et GitHub



Les expérimentations actuelles sont réalisées sur CPU.



\## 7. Étapes de réalisation



\### Étape 1 — Exploration des données



\- Analyse de la structure du dataset.

\- Visualisation des images normales et anormales.

\- Visualisation des masques Ground Truth.

\- Analyse de la luminosité et du contraste.

\- Séparation des données.



\### Étape 2 — PatchCore Baseline



\- Prétraitement des images.

\- Extraction des caractéristiques de Layer2 et Layer3.

\- Construction de la Memory Bank.

\- Réduction de la mémoire avec Coreset Sampling.

\- Recherche des plus proches voisins avec KNN.

\- Calcul des scores d'anomalie.

\- Calibration du seuil initial.

\- Génération des cartes d'anomalie.

\- Évaluation des performances.



\### Étape 3 — Analyse de l'impact de l'éclairage



Cinq transformations photométriques sont appliquées aux images :



\- Brightness : variation de la luminosité.

\- Contrast : variation du contraste.

\- Gamma : correction gamma.

\- Color Temperature : variation de la température de couleur.

\- Directional Shading : ombrage directionnel.



Chaque transformation est évaluée selon cinq niveaux, incluant la condition originale.



Cette étape permet d'étudier l'impact de l'éclairage sur la discrimination, la classification, la localisation et le Feature Drift.



\### Étape 4 — B2 : Alignement des caractéristiques



B2 consiste à rapprocher les statistiques des caractéristiques cible de celles des caractéristiques source.



L'alignement repose sur les moyennes et les écarts-types calculés pour chaque canal de Layer2 et Layer3.



Cette méthode permet de :



\- Réduire le Feature Drift.

\- Améliorer la discrimination des anomalies.

\- Améliorer la localisation des défauts.

\- Réduire les faux positifs dans plusieurs conditions d'éclairage.



La Memory Bank reste inchangée et aucun réentraînement du CNN n'est nécessaire.



\### Étape 5 — B3 : Recalibration conforme du seuil



Cette étape vise à adapter le seuil de décision aux nouvelles conditions d'éclairage en utilisant uniquement des images normales de calibration indépendantes.



\*\*État : à réaliser.\*\*



\### Étape 6 — Combinaison B2 + B3



Cette étape combine deux mécanismes complémentaires :



\- B2 pour corriger le décalage des caractéristiques.

\- B3 pour recalibrer le seuil de décision.



\*\*État : à réaliser.\*\*



\### Étape 7 — B1 : Memory Bank robuste



B1 consiste à enrichir les images normales de référence avec des transformations photométriques afin de construire une Memory Bank plus robuste aux variations d'éclairage, tout en conservant un budget mémoire comparable.



\*\*État : à réaliser.\*\*



\## 8. Résultats expérimentaux



\### 8.1. PatchCore Baseline



Performances obtenues dans les conditions d'éclairage originales :



| Métrique | Résultat |

|---|---:|

| Accuracy | 98,80 % |

| Precision | 98,44 % |

| Recall | 100 % |

| F1-score | 99,21 % |

| Image AUROC | 100 % |

| Pixel AUROC | 98,18 % |

| AUPRO | 93,18 % |

| FPR | 5 % |



Matrice de confusion :



| | Prédit normal | Prédit anormal |

|---|---:|---:|

| Réel normal | 19 | 1 |

| Réel anormal | 0 | 63 |



\### 8.2. Impact des variations d'éclairage



Les expérimentations montrent que les variations d'éclairage peuvent augmenter les scores d'anomalie des images normales.



Directional Shading représente la transformation la plus problématique pour la discrimination et la localisation parmi les conditions étudiées.



Pour un facteur de 0,8 :



| Métrique | Éclairage original | Directional Shading |

|---|---:|---:|

| Image AUROC | 100 % | 88,10 % |

| Pixel AUROC | 98,18 % | 89,47 % |

| AUPRO | 93,18 % | 64,79 % |

| F1-score | 99,21 % | 86,30 % |

| FPR | 5 % | 100 % |



\### 8.3. Résultats après B2



Comparaison sous Directional Shading avec un facteur de 0,8 :



| Métrique | Sans B2 | Avec B2 | Gain |

|---|---:|---:|---:|

| Image AUROC | 88,10 % | 98,17 % | +10,07 pts |

| Pixel AUROC | 89,47 % | 95,93 % | +6,46 pts |

| AUPRO | 64,79 % | 85,29 % | +20,50 pts |

| F1-score | 86,30 % | 86,30 % | 0 |

| FPR | 100 % | 100 % | 0 |



B2 améliore considérablement la discrimination et la localisation des anomalies. Cependant, le seuil initial reste inadapté sous un fort ombrage.



\### 8.4. Réduction du Feature Drift



Réduction moyenne sur les cinq familles de transformations :



| Indicateur | Layer2 | Layer3 |

|---|---:|---:|

| Mean Drift | 81,58 % | 74,61 % |

| Std Drift | 75,87 % | 67,03 % |



Ces résultats montrent l'efficacité de l'alignement statistique pour réduire le décalage des caractéristiques.



\### 8.5. Analyse du seuil oracle



| Transformation | F1 avec B2 | F1 avec B2 + Oracle |

|---|---:|---:|

| Brightness | 96,08 % | 100 % |

| Contrast | 97,09 % | 99,84 % |

| Gamma | 97,84 % | 100 % |

| Color Temperature | 96,09 % | 100 % |

| Directional Shading | 90,86 % | 99,19 % |



Ces résultats montrent qu'une partie importante des erreurs restantes après B2 est liée à la calibration du seuil.



Le seuil oracle utilise les étiquettes de test et sert uniquement de référence expérimentale. Il ne constitue pas une solution applicable en production.



Cette analyse motive l'introduction de B3.



\## 9. Structure du projet



```text

LightShift-PatchCore-V2/

|

|-- notebooks/

|   |-- 01\_Exploration\_MVTec\_AD.ipynb

|   |-- 02\_PatchCore\_Baseline.ipynb

|   |-- 03\_Impact\_Lighting\_Shift.ipynb

|   |-- 04\_B2\_Feature\_Alignment.ipynb

|

|-- artifacts/

|   |-- bottle\_splits.csv

|   |-- bottle\_memory\_bank.pt

|   |-- bottle\_threshold.json

|   |-- bottle\_b2\_stats.pt

|

|-- results/

|   |-- baseline/

|   |-- lighting\_shift/

|   |-- b2/

|

|-- data/

|-- requirements.txt

|-- .gitignore

|-- README.md

```



Le dataset et l'environnement virtuel ne sont pas inclus dans le dépôt GitHub.



\## 10. Installation et exécution



\### Cloner le dépôt



```bash

git clone https://github.com/Fati-Ab/-LightShift-PatchCore-V2.git

cd ./-LightShift-PatchCore-V2

```



\### Créer un environnement virtuel



```cmd

python -m venv .venv

.venv\\Scripts\\activate

```



\### Installer les dépendances



```bash

python -m pip install -r requirements.txt

```



\### Télécharger le dataset



Télécharger MVTec AD depuis le site officiel :



https://www.mvtec.com/company/research/datasets/mvtec-ad



Placer la catégorie Bottle dans le dossier suivant :



```text

data/mvtec\_ad/bottle/

```



\### Exécuter les notebooks



Ouvrir le projet avec Visual Studio Code ou Jupyter Notebook, sélectionner l'environnement virtuel Python et exécuter les notebooks dans l'ordre.



\## 11. Avancement du projet



\- \[x] Exploration du dataset MVTec AD.

\- \[x] Implémentation de PatchCore Baseline.

\- \[x] Analyse de l'impact des variations d'éclairage.

\- \[x] Analyse du Feature Drift.

\- \[x] Implémentation de B2-A.

\- \[x] Évaluation de la classification après B2-A.

\- \[x] Évaluation de la localisation après B2-A.

\- \[x] Analyse du seuil oracle.

\- \[ ] Implémentation de B3.

\- \[ ] Combinaison B2 + B3.

\- \[ ] Implémentation de B1.

\- \[ ] Implémentation des variantes B2-B et B2-C.

\- \[ ] Études d'ablation.

\- \[ ] Évaluation sur plusieurs catégories.

\- \[ ] Comparaison finale des méthodes.

\- \[ ] Développement d'une interface de visualisation.

\- \[ ] Déploiement de la solution.



\## 12. Limites actuelles



\- Les expérimentations sont actuellement limitées à la catégorie Bottle.

\- L'implémentation de PatchCore est simplifiée et adaptée à une exécution sur CPU.

\- La stabilisation numérique de B2 a été introduite pendant l'évaluation exploratoire et nécessite une validation indépendante.

\- Les variantes B2-B et B2-C restent à implémenter.

\- La robustesse sur des conditions d'éclairage réelles reste à vérifier.



\## 13. Références bibliographiques



\- Roth et al., Towards Total Recall in Industrial Anomaly Detection, CVPR 2022.

\- Bergmann et al., MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection, CVPR 2019.

\- Li et al., Revisiting Batch Normalization for Practical Domain Adaptation, 2016.

\- Angelopoulos et Bates, A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.



\## 14. Auteur



\*\*Fatima Ezzahra ABARKHA\*\*



Étudiante en troisième année du cycle ingénieur.



Filière : Systèmes d'Information et Big Data.



École Nationale des Sciences Appliquées de Berrechid — ENSA Berrechid.



\---



\*\*Statut du projet : en cours de développement.\*\*

