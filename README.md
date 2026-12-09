# LightShift-PatchCore V2

**Détection d'anomalies industrielles robuste aux variations d'éclairage par alignement des caractéristiques et recalibration conforme du seuil.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MVTec%20AD-blue)
![Categories](https://img.shields.io/badge/Categories-3-blue)
![CPU](https://img.shields.io/badge/Execution-CPU-green)
![Status](https://img.shields.io/badge/Statut-En%20cours-orange)

## 1. Présentation du projet

LightShift-PatchCore est un projet de Computer Vision consacré à la détection d'anomalies industrielles dans des conditions variables d'éclairage.

Les variations de luminosité, de contraste ou d'ombrage peuvent modifier les caractéristiques extraites par un réseau de neurones. Une image normale peut alors être considérée comme anormale, ce qui augmente le nombre de fausses alertes.

L'objectif est d'améliorer la robustesse de PatchCore sans réentraîner le réseau de neurones préentraîné.

## 2. Problématique

Comment améliorer la robustesse de PatchCore face aux changements d'éclairage tout en conservant sa capacité à détecter et à localiser les anomalies industrielles, sans réentraîner le CNN ?

Le projet étudie deux aspects complémentaires :

- **Discrimination :** capacité à distinguer les images normales des images anormales.
- **Calibration :** capacité à maintenir un seuil de décision adapté aux nouvelles conditions d'éclairage.

## 3. Solutions proposées

| Méthode | Description | Statut |
|---|---|---|
| PatchCore Baseline | Détection d'anomalies avec une Memory Bank de référence | Terminé |
| B1 | Construction d'une Memory Bank robuste aux variations photométriques | À intégrer |
| B2-A — AdaBN | Alignement des moyennes et des écarts-types des caractéristiques | Terminé |
| B2-B — Instance Normalization | Alignement individuel des caractéristiques de chaque image | Terminé |
| B2-C — CORAL | Alignement des statistiques de covariance | Terminé |
| B3 | Recalibration du seuil par prédiction conforme | À intégrer |
| B2 + B3 | Combinaison de l'alignement et de la recalibration | À réaliser |

## 4. Architecture cible

```mermaid
flowchart TD
    A[Images normales de référence] --> B[Augmentations photométriques - B1]
    B --> C[ResNet18 préentraîné]
    C --> D[Extraction Layer2 et Layer3]
    D --> E[Memory Bank]
    E --> F[Coreset 10%]

    G[Image de test] --> H[Prétraitement]
    H --> I[ResNet18 préentraîné]
    I --> J[Extraction des caractéristiques]
    J --> K[Alignement des caractéristiques - B2]

    F --> L[KNN - Distance euclidienne]
    K --> L
    L --> M[Score d'anomalie]
    L --> N[Heatmap]

    O[Images normales cibles] --> P[Calibration conforme - B3]
    P --> Q[Seuil adapté]
    M --> R[Décision]
    Q --> R

    R --> S[Image normale]
    R --> T[Image anormale]
```

Cette architecture représente la solution cible. Les expérimentations actuelles couvrent principalement PatchCore Baseline et les trois variantes B2.

## 5. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Développement |
| PyTorch | Extraction et manipulation des caractéristiques |
| Torchvision | ResNet18 préentraîné et prétraitement |
| Scikit-learn | KNN et métriques d'évaluation |
| NumPy | Calcul numérique |
| Pandas | Analyse des résultats |
| Matplotlib | Visualisation |
| SciPy | Analyse statistique et calcul des régions |
| Pillow | Transformations photométriques |
| Jupyter Notebook | Expérimentation |
| Git et GitHub | Gestion des versions |

Les expérimentations sont réalisées sur CPU, sans réentraînement du CNN.

## 6. Dataset — MVTec AD

Le projet utilise trois catégories du dataset MVTec Anomaly Detection.

| Catégorie | Train normal | Test normal | Test anormal | Total test |
|---|---:|---:|---:|---:|
| Bottle | 209 | 20 | 63 | 83 |
| Grid | 264 | 21 | 57 | 78 |
| Toothbrush | 60 | 12 | 30 | 42 |
| **Total** | **533** | **53** | **150** | **203** |

Les masques Ground Truth permettent d'évaluer la localisation des anomalies au niveau des pixels.

### Séparation des données

| Sous-ensemble | Bottle | Grid | Toothbrush |
|---|---:|---:|---:|
| Référence Memory Bank | 99 | 154 | 26 |
| Validation | 20 | 20 | 5 |
| Calibration source | 20 | 20 | 5 |
| Statistiques cibles B2 | 20 | 20 | 5 |
| Calibration cible B3 | 50 | 50 | 19 |
| **Total** | **209** | **264** | **60** |

Les sous-ensembles sont disjoints afin de limiter les risques de fuite de données.

Les images de test sont réservées à l'évaluation des performances.

## 7. Configuration expérimentale

| Paramètre | Valeur |
|---|---|
| Backbone | ResNet18 préentraîné sur ImageNet |
| Taille des images | 224 × 224 |
| Couches utilisées | Layer2 et Layer3 |
| Dimension des caractéristiques | 384 |
| Nombre de patches par image | 784 |
| Coreset | 10 % |
| Nombre de voisins KNN | 1 |
| Distance | Euclidienne |
| Score image | Distance maximale des patches |
| Calibration source | Quantile empirique à 95 % |
| Alpha cible pour B3 | 5 % |
| Random seed | 42 |
| Environnement | CPU |

La Memory Bank est construite uniquement à partir d'images normales de référence.

Le score d'anomalie correspond à la distance maximale entre les patches de l'image de test et leurs plus proches voisins dans la Memory Bank.

## 8. Variations d'éclairage

Cinq familles de perturbations photométriques sont étudiées.

| Transformation | Facteurs | Condition neutre |
|---|---|---|
| Brightness | 0.5, 0.7, 1.0, 1.3, 1.5 | 1.0 |
| Contrast | 0.5, 0.7, 1.0, 1.3, 1.5 | 1.0 |
| Gamma | 0.5, 0.7, 1.0, 1.5, 2.0 | 1.0 |
| Color Temperature | -0.3, -0.15, 0, 0.15, 0.3 | 0 |
| Directional Shading | 0, 0.2, 0.4, 0.6, 0.8 | 0 |

Chaque catégorie est évaluée sur 25 conditions expérimentales, dont 20 conditions réellement perturbées.

La comparaison globale des quatre méthodes représente 240 combinaisons catégorie-méthode-condition perturbée.

## B1 – Invariant Memory Bank

B1 vise à rendre la mémoire PatchCore plus robuste aux changements photométriques, sans réentraîner ResNet18. Pour chaque image normale du split `reference`, le pipeline conserve l'image originale et crée une seule variante photométrique. Les deux vues enrichissent ainsi la représentation des apparences normales dans la Memory Bank.

### Augmentations et construction de la mémoire

Les transformations sont réutilisées depuis `src/lighting_shift.py`. Le protocole B1 Bottle sélectionne dix couples transformation-facteur parmi les options disponibles :

| Transformation | Facteurs choisis pour B1 |
|---|---|
| Brightness | 0.7, 1.3 |
| Contrast | 0.7, 1.3 |
| Gamma | 0.7, 1.5 |
| Color Temperature | -0.15, 0.15 |
| Directional Shading | 0.2, 0.4 |

`assign_balanced_augmentations()` répartit ces dix options de façon équilibrée et reproductible avec `seed=42`. Avec 99 images, chaque option est attribuée 9 ou 10 fois. `augment_reference_images()` charge chaque image normale, conserve l'originale et applique une seule transformation à une copie, sans écrire d'image augmentée sur disque.

`build_invariant_memory_bank()` dans `src/b1_patchcore.py` reçoit les 99 chemins du split `reference` définis par `artifacts/bottle_splits.csv`. Chaque source donne deux vues, soit 198 vues. Le prétraitement reste celui de Vanilla : redimensionnement à 224 × 224, conversion en tenseur et normalisation ImageNet. L'extracteur ResNet18 gelé utilise Layer2 et Layer3 ; leurs caractéristiques sont assemblées en patches de 384 dimensions, avec 784 patches par vue. La banque complète contient donc 155 232 vecteurs avant réduction.

La fonction de construction renvoie la banque complète, sans appliquer le coreset. L'appelant réutilise `select_coreset()` de `src/patchcore.py`, avec le même algorithme que Vanilla, un ratio de 5 % et `seed=42`. Le ratio est ajusté à la taille doublée de la banque afin d'obtenir la même taille finale que Vanilla : **7 761 vecteurs de 384 dimensions**, stockés en `float32`.

Le dépôt ne fournit pas de commande CLI dédiée à la construction B1. Depuis la racine du projet, la commande PowerShell suivante compose les fonctions présentes dans le code. Elle s'arrête si le fichier de sortie existe déjà, pour ne pas écraser une mémoire :

```powershell
@'
from pathlib import Path
import torch
from src.config import ARTIFACTS_DIR, get_split_images
from src.patchcore import load_feature_extractor, select_coreset
from src.b1_patchcore import build_invariant_memory_bank

paths = get_split_images("reference", ARTIFACTS_DIR / "bottle_splits.csv")
assert len(paths) == 99, f"99 images reference attendues, {len(paths)} trouvées"
output_path = ARTIFACTS_DIR / "bottle_memory_bank_b1.pt"
if output_path.exists():
    raise FileExistsError(f"La mémoire existe déjà : {output_path}")
extractor = load_feature_extractor()
full_bank = build_invariant_memory_bank(paths, extractor, seed=42)
b1_bank = select_coreset(full_bank, ratio=0.05, seed=42)
assert tuple(b1_bank.shape) == (7761, 384), tuple(b1_bank.shape)
torch.save(b1_bank, output_path)
print(f"Mémoire B1 enregistrée : {output_path} — {tuple(b1_bank.shape)}")
'@ | python
```

Cette commande utilise les poids ResNet18 locaux attendus par `load_feature_extractor()`. Elle ne lance pas de téléchargement automatique.

### Évaluation Vanilla vs B1

Le point d'entrée réel est `src/b1_evaluation.py`. L'évaluation charge les mémoires `artifacts/bottle_memory_bank.pt` et `artifacts/bottle_memory_bank_b1.pt`, vérifie leur forme `(7761, 384)` et ajuste un index k-NN indépendant sur chaque mémoire. Elle utilise les mêmes 83 images Bottle du dossier `data/mvtec_ad/bottle/test/`, leurs mêmes labels et masques Ground Truth pour les deux méthodes.

Les cinq transformations sont évaluées avec tous les facteurs déclarés dans `TRANSFORMATIONS`, soit 25 conditions, neutres comprises. Pour chaque image et condition, la transformation est appliquée une fois ; ResNet18 extrait les patches une fois ; les mêmes patches sont ensuite interrogés contre les deux index k-NN. Le score d'image est le maximum des distances euclidiennes au plus proche voisin des patches. Le split test sert uniquement à l'évaluation, jamais à construire les banques ni à calibrer un seuil. Les mesures rapportées sont Image AUROC, Average Precision, Pixel AUROC et AUPRO, sans métrique dépendante d'un seuil.

Pour lancer le point d'entrée depuis la racine du dépôt :

```powershell
python -m src.b1_evaluation
```

Le dossier par défaut est `results/b1_vs_vanilla/bottle/`. Le module refuse de réutiliser un dossier non vide. Comme ce projet contient déjà une exécution complète à cet emplacement, cette commande s'arrêtera sur la garde anti-écrasement. Pour une nouvelle exécution, appeler la fonction réelle avec un nouveau sous-dossier dédié, par exemple :

```powershell
python -c "from src.b1_evaluation import run_b1_vs_vanilla_evaluation; run_b1_vs_vanilla_evaluation(output_dir='results/b1_vs_vanilla/bottle/run_2')"
```

Les fichiers produits comprennent `predictions.csv`, `metrics_by_condition.csv`, `metrics_summary.csv`, `config.json` et `run_status.json`. Les checkpoints par condition sont dans `condition_checkpoints/`. Si les cartes sont activées (par défaut), elles sont enregistrées séparément sous `anomaly_maps/vanilla/` et `anomaly_maps/b1/`. Le statut `complete` n'est écrit qu'après la sauvegarde des résultats finaux ; un répertoire partiel n'est pas repris automatiquement et doit être remplacé par une nouvelle destination.

### Résultats moyens — Bottle

Les valeurs ci-dessous sont les moyennes arithmétiques **non pondérées** des 25 conditions évaluées sur la catégorie Bottle. Les 25 conditions ont fourni une valeur valide pour chacune de ces métriques.

| Metric | Vanilla | B1 |
|---|---:|---:|
| Image AUROC | 0.9898 | 0.9997 |
| Average Precision | 0.9970 | 0.9999 |
| Pixel AUROC | 0.9743 | 0.9810 |
| AUPRO | 0.9073 | 0.9308 |

## 9. Méthodes d'alignement B2

### B2-A — AdaBN

Cette méthode aligne les moyennes et les écarts-types des caractéristiques cibles sur les statistiques des caractéristiques sources.

Elle utilise un sous-ensemble d'images normales cibles indépendant du test.

### B2-B — Instance Normalization

Cette méthode normalise les caractéristiques de chaque image individuellement avant de les réaligner sur les statistiques sources.

Elle ne nécessite pas de sous-ensemble d'images normales cibles pour estimer les statistiques de la condition d'éclairage.

### B2-C — CORAL

CORAL aligne les statistiques de covariance des caractéristiques sources et cibles.

Contrairement à B2-A, cette méthode prend également en compte les relations entre les différents canaux des caractéristiques.

## 10. Métriques d'évaluation

### Classification et discrimination

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate (FPR)
- Image AUROC
- Average Precision
- Matrice de confusion

### Localisation des anomalies

- Pixel AUROC
- AUPRO
- Heatmaps
- Comparaison avec les masques Ground Truth

### Robustesse et coût de calcul

- Mean Feature Drift
- Standard Deviation Feature Drift
- Corrélation de Spearman
- Latence moyenne, médiane et P95
- Taille de la Memory Bank
- Taille des paramètres d'alignement

## 11. Résultats expérimentaux

### 11.1. Comparaison globale sous éclairage perturbé

Les résultats suivants correspondent aux moyennes macro sur les trois catégories et les 20 conditions réellement perturbées.

Chaque catégorie possède le même poids dans la moyenne globale.

| Métrique | Baseline | B2-A | B2-B | B2-C |
|---|---:|---:|---:|---:|
| Accuracy | 78,14 % | **82,05 %** | 80,08 % | 80,34 % |
| Precision | 85,85 % | **89,40 %** | 80,08 % | 80,50 % |
| Recall | 87,13 % | 87,70 % | **98,72 %** | 97,75 % |
| F1-score | 84,42 % | 87,04 % | **88,14 %** | 88,06 % |
| FPR ↓ | 47,35 % | **33,48 %** | 70,06 % | 66,61 % |
| Image AUROC | 92,68 % | **94,24 %** | 88,99 % | 88,72 % |
| Average Precision | 96,91 % | **97,41 %** | 95,91 % | 93,52 % |
| Pixel AUROC | 96,07 % | 96,35 % | **96,43 %** | 93,10 % |
| AUPRO | 84,72 % | 86,12 % | **86,77 %** | 76,81 % |

B2-A présente le meilleur compromis global observé entre discrimination, précision et réduction des faux positifs.

### 11.2. Comparaison par catégorie

Image AUROC moyenne sous éclairage perturbé :

| Catégorie | Baseline | B2-A | B2-B | B2-C |
|---|---:|---:|---:|---:|
| Bottle | 98,72 % | 99,77 % | 99,63 % | **99,99 %** |
| Grid | 87,03 % | **89,73 %** | 76,95 % | 69,76 % |
| Toothbrush | 92,28 % | 93,24 % | 90,38 % | **96,42 %** |

Les résultats montrent que l'efficacité de l'alignement dépend de la catégorie industrielle.

- **Bottle :** CORAL améliore fortement la discrimination.
- **Grid :** B2-A présente le meilleur compromis pour la détection.
- **Toothbrush :** CORAL améliore la discrimination, mais conserve un taux élevé de faux positifs.

### 11.3. Étude de cas — Bottle

Comparaison sous ombrage directionnel de facteur 0,8 :

| Métrique | Éclairage original | Baseline perturbée | B2-A |
|---|---:|---:|---:|
| Image AUROC | 100 % | 88,10 % | **98,17 %** |
| Pixel AUROC | 98,18 % | 89,47 % | **95,93 %** |
| AUPRO | 93,18 % | 64,79 % | **85,29 %** |
| F1-score | 99,21 % | 86,30 % | 86,30 % |
| FPR | 5 % | 100 % | 100 % |

L'alignement améliore la discrimination et la localisation des anomalies. Cependant, le seuil initial reste inadapté sous un fort ombrage.

Ce résultat motive l'intégration de B3.

### 11.4. Analyse du seuil oracle

| Méthode | F1-score initial | F1-score oracle |
|---|---:|---:|
| Baseline | 84,42 % | 94,23 % |
| B2-A | 87,04 % | 95,56 % |
| B2-B | 88,14 % | 92,58 % |
| B2-C | 88,06 % | 95,03 % |

L'analyse du seuil oracle montre un potentiel d'amélioration par recalibration.

Le seuil oracle utilise les étiquettes des images de test. Il constitue uniquement un diagnostic expérimental et ne représente pas une solution de production ni une implémentation de B3.

### 11.5. Principales observations

- Les changements d'éclairage peuvent augmenter fortement les faux positifs.
- B2-A améliore l'Image AUROC globale d'environ 1,56 point de pourcentage.
- B2-A réduit le FPR global d'environ 13,87 points de pourcentage.
- B2-B améliore la localisation, mais génère davantage de fausses alertes.
- CORAL présente des performances variables selon la catégorie.
- Une AUROC élevée ne garantit pas un seuil de décision correctement calibré.
- L'alignement des caractéristiques seul ne résout pas entièrement le problème des variations d'éclairage.

La combinaison B2-A + B3 constitue une piste prioritaire à évaluer.

## 12. Organisation du dépôt

```text
LightShift-PatchCore-V2/
│
├── data/
│   └── mvtec_ad/
│       ├── bottle/
│       ├── grid/
│       └── toothbrush/
│
├── notebooks/
│   ├── bottle/
│   ├── grid/
│   ├── toothbrush/
│   └── 05_Global_Comparison.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   ├── patchcore.py
│   ├── lighting_shift.py
│   ├── b2_alignment.py
│   └── metrics.py
│
├── artifacts/
│   ├── Memory Banks
│   ├── Seuils de décision
│   ├── Séparation des données
│   └── Statistiques B2
│
├── results/
│   ├── baseline/
│   ├── lighting_shift/
│   ├── b2/
│   ├── b2b/
│   ├── b2c/
│   ├── b2_comparison/
│   └── global_comparison/
│
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

Le dossier `src/` contient les fonctions communes utilisées pour faciliter la réutilisation du code et la reproductibilité des expérimentations.

Les éléments affichés sous `artifacts/` représentent les types de fichiers sauvegardés.

## 13. Organisation des notebooks

Chaque catégorie possède sept notebooks expérimentaux.

| Notebook | Description |
|---|---|
| `01_Exploration_MVTec_AD.ipynb` | Exploration et séparation des données |
| `02_PatchCore_Baseline.ipynb` | Construction de la Memory Bank et évaluation initiale |
| `03_Impact_Lighting_Shift.ipynb` | Analyse de l'impact des variations d'éclairage |
| `04_B2_Feature_Alignment.ipynb` | Alignement statistique AdaBN |
| `04B_B2_Instance_Normalization.ipynb` | Alignement individuel des caractéristiques |
| `04C_B2_CORAL.ipynb` | Alignement des covariances |
| `04D_B2_Comparison.ipynb` | Comparaison des variantes B2 |

Le notebook `05_Global_Comparison.ipynb` regroupe les résultats des trois catégories sans relancer les inférences du CNN.

**Total : 22 notebooks pour les expérimentations principales et la comparaison globale.**

## 14. Installation

### Prérequis

- Python 3.11
- Git
- VS Code ou Jupyter Notebook

### Cloner le dépôt

```bash
git clone https://github.com/Fati-Ab/-LightShift-PatchCore-V2.git
cd ./-LightShift-PatchCore-V2
```

### Créer un environnement virtuel

Sous Windows PowerShell :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Sous Linux ou macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Installer les dépendances

```bash
python -m pip install -r requirements.txt
```

### Télécharger les poids préentraînés

```bash
python -c "from torchvision.models import resnet18, ResNet18_Weights; resnet18(weights=ResNet18_Weights.DEFAULT)"
```

Cette commande télécharge les poids préentraînés de ResNet18 si ceux-ci ne sont pas déjà disponibles localement. Elle ne réentraîne pas le modèle.

## 15. Préparation du dataset

Télécharger le dataset depuis le site officiel :

[MVTec Anomaly Detection Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

Extraire les trois catégories dans le dossier `data/mvtec_ad/`.

```text
data/mvtec_ad/
├── bottle/
│   ├── train/
│   ├── test/
│   └── ground_truth/
├── grid/
│   ├── train/
│   ├── test/
│   └── ground_truth/
└── toothbrush/
    ├── train/
    ├── test/
    └── ground_truth/
```

Le dataset n'est pas inclus dans le dépôt GitHub.

Son utilisation est soumise aux conditions de licence de MVTec AD.

## 16. Exécution du projet

1. Ouvrir le projet dans VS Code.
2. Sélectionner l'environnement Python `.venv`.
3. Ouvrir les notebooks de la catégorie souhaitée.
4. Exécuter les notebooks dans l'ordre indiqué.
5. Consulter les résultats sauvegardés dans `results/`.
6. Exécuter `05_Global_Comparison.ipynb` lorsque les résultats des trois catégories sont disponibles.

Les résultats intermédiaires sont sauvegardés afin d'éviter de répéter inutilement les calculs.

## 17. Questions scientifiques

| Question | Objectif | Avancement |
|---|---|---|
| QR1 | Étudier la relation entre Feature Drift et performances | Analyse exploratoire réalisée |
| QR2 | Distinguer discrimination et calibration | Analyse réalisée |
| QR3 | Évaluer les contributions de B1, B2 et B3 | B2 réalisé |
| QR4 | Étudier l'influence du nombre d'images cibles | À réaliser |
| QR5 | Évaluer la latence et la mémoire | Analyse initiale réalisée |
| QR6 | Étudier les limites face aux perturbations non photométriques | À réaliser |

## 18. Avancement du projet

### Expérimentations réalisées

- [x] Exploration de Bottle, Grid et Toothbrush
- [x] Séparation des données
- [x] Extraction des caractéristiques avec ResNet18
- [x] Construction des Memory Banks
- [x] PatchCore Baseline
- [x] Génération des variations d'éclairage
- [x] Analyse de l'impact des perturbations
- [x] Analyse du Feature Drift
- [x] B2-A — AdaBN
- [x] B2-B — Instance Normalization
- [x] B2-C — CORAL
- [x] Analyse du seuil oracle
- [x] Évaluation de la localisation
- [x] Analyse initiale de la latence et de la mémoire
- [x] Comparaison des méthodes par catégorie
- [x] Comparaison globale des trois catégories
- [x] Mutualisation du code Python

### Travaux complémentaires

- [ ] Intégration de B1 — Memory Bank robuste
- [ ] Intégration de B3 — Calibration conforme
- [ ] Combinaison B2 + B3
- [ ] Ablation Layer2 / Layer3
- [ ] Ablation de la taille des sous-ensembles cibles
- [ ] Ablation du Coreset
- [ ] Analyse des perturbations non photométriques
- [ ] Analyse statistique approfondie
- [ ] Comparaison avec d'autres méthodes
- [ ] Validation externe sur MVTec AD 2
- [ ] Développement d'une API FastAPI
- [ ] Interface de visualisation
- [ ] Intégration MLflow
- [ ] Conteneurisation Docker
- [ ] Tests et CI/CD
- [ ] Rapport scientifique final

## 19. Limites actuelles

- Les expérimentations sont limitées à trois catégories de MVTec AD.
- PatchCore utilise une implémentation simplifiée basée sur ResNet18.
- Les perturbations d'éclairage sont principalement synthétiques.
- Le nombre d'images normales disponibles pour Toothbrush est limité.
- La calibration empirique initiale ne garantit pas un FPR de 5 % sous changement d'éclairage.
- La stabilisation numérique de B2 introduite pendant l'évaluation exploratoire nécessite une validation indépendante.
- Certains résultats de latence et de mémoire ne sont pas directement comparables.
- Certains exports intermédiaires de Bottle sont indisponibles.
- La supériorité statistique des méthodes reste à démontrer.

## 20. Conclusion

Les expérimentations montrent que les changements d'éclairage affectent la robustesse de PatchCore, notamment en augmentant le nombre de faux positifs.

L'alignement statistique B2-A améliore globalement la discrimination et réduit les fausses alertes sur les trois catégories étudiées.

Les résultats obtenus avec B2-B et CORAL montrent cependant que l'efficacité d'une méthode dépend des caractéristiques de chaque catégorie industrielle.

La prochaine étape consiste à approfondir les expérimentations et à intégrer la recalibration conforme B3 afin d'améliorer simultanément la discrimination et la calibration du seuil.

## 21. Références

- Roth et al. — *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
- Bergmann et al. — *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019.
- Li et al. — *Revisiting Batch Normalization for Practical Domain Adaptation*, 2016.
- Huang et Belongie — *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization*, ICCV 2017.
- Sun et al. — *Return of Frustratingly Easy Domain Adaptation*, AAAI 2016.
- Angelopoulos et Bates — *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*.

---

**Fatima Ezzahra ABARKHA**

Cycle ingénieur — Systèmes d'Information et Big Data

École Nationale des Sciences Appliquées de Berrechid — ENSA Berrechid

Projet académique — Machine Learning et Computer Vision.
