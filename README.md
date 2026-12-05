<div align="center">

# LightShift-PatchCore V2

**Détection d'anomalies industrielles robuste aux variations d'éclairage**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-MVTec%20AD-blue)
![Statut](https://img.shields.io/badge/Statut-En%20cours-orange)

</div>

## Présentation

LightShift-PatchCore vise à améliorer la robustesse de PatchCore face aux changements d'éclairage, sans réentraîner le réseau de neurones. Les variations photométriques peuvent modifier les caractéristiques des images normales et provoquer des faux positifs.

Le projet étudie trois mécanismes complémentaires :

| Méthode | Objectif | Avancement |
|---|---|---|
| **B1** | Construire une Memory Bank robuste | À réaliser |
| **B2-A** | Aligner les statistiques des caractéristiques | Implémentée |
| **B3** | Recalibrer le seuil par prédiction conforme | À réaliser |

## Architecture cible

```mermaid
flowchart TD
    A[Image] --> B[Prétraitement]
    B --> C[ResNet18 gelé : Layer2 et Layer3]
    C --> D[B2 : Alignement statistique]
    D --> E[Vecteurs de patches]
    E --> F[Recherche KNN]
    M[Memory Bank robuste - B1] --> F
    F --> G[Score et carte d'anomalie]
    G --> H[Décision avec seuil recalibré - B3]
    H --> I[Normale ou anormale]
```

## Données et protocole expérimental

Les expériences utilisent la catégorie **Bottle** de MVTec AD : 209 images normales d'entraînement et 83 images de test (20 normales et 63 anormales).

| Sous-ensemble | Images |
|---|---:|
| Référence Memory Bank | 99 |
| Validation | 20 |
| Calibration source | 20 |
| Statistiques cible B2 | 20 |
| Calibration cible B3 | 50 |

Cinq familles de perturbations sont étudiées : luminosité, contraste, gamma, température de couleur et ombrage directionnel. Chaque famille comporte cinq niveaux, dont la condition originale.

## Résultats expérimentaux

### PatchCore et alignement B2

Comparaison sur Bottle, sous ombrage directionnel de facteur 0,8 :

| Métrique | Éclairage original | Sans B2 | Avec B2 |
|---|---:|---:|---:|
| Image AUROC | 100 % | 88,10 % | **98,17 %** |
| Pixel AUROC | 98,18 % | 89,47 % | **95,93 %** |
| AUPRO | 93,18 % | 64,79 % | **85,29 %** |
| F1-score | 99,21 % | 86,30 % | 86,30 % |
| FPR | 5 % | 100 % | 100 % |

> B2 améliore la discrimination et la localisation, mais le seuil initial reste inadapté sous un fort ombrage. Ce constat motive la combinaison B2 + B3.

### Réduction du Feature Drift

| Réduction moyenne | Layer2 | Layer3 |
|---|---:|---:|
| Décalage des moyennes | 81,58 % | 74,61 % |
| Décalage des écarts-types | 75,87 % | 67,03 % |

Sous ombrage directionnel, le F1-score moyen après B2 passe de 90,86 % à 99,19 % avec un seuil oracle. Ce seuil utilise les étiquettes de test : il constitue uniquement une référence expérimentale, et non une solution de production.

## Organisation du dépôt

```text
LightShift-PatchCore-V2/
├── notebooks/
│   ├── 01_Exploration_MVTec_AD.ipynb
│   ├── 02_PatchCore_Baseline.ipynb
│   ├── 03_Impact_Lighting_Shift.ipynb
│   └── 04_B2_Feature_Alignment.ipynb
├── artifacts/       # Memory Bank, seuil et statistiques B2
├── results/         # Métriques et résultats expérimentaux
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Prérequis : Python 3.11. Les expériences actuelles sont réalisées sur CPU.

```cmd
git clone https://github.com/Fati-Ab/-LightShift-PatchCore-V2.git
cd -LightShift-PatchCore-V2
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Télécharger le [dataset MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), puis placer la catégorie Bottle dans `data/mvtec_ad/bottle/`. Le dataset n'est pas inclus dans le dépôt.

Ouvrir les notebooks dans VS Code ou Jupyter et les exécuter dans l'ordre.

## Avancement

- [x] Exploration et séparation des données
- [x] PatchCore Baseline
- [x] Analyse des variations d'éclairage
- [x] B2-A : alignement statistique et évaluation
- [ ] B3 : recalibration conforme
- [ ] Combinaison B2 + B3
- [ ] B1 : Memory Bank robuste
- [ ] Variantes B2-B (Instance Normalization) et B2-C (CORAL)
- [ ] Ablations, validation sur plusieurs catégories et comparaison finale
- [ ] Interface et déploiement

## Limites actuelles

Les résultats sont exploratoires et limités à Bottle. PatchCore utilise une implémentation simplifiée avec ResNet18. La stabilisation numérique de B2 introduite durant l'évaluation exploratoire nécessite une validation indépendante.

## Références

- Roth et al. — *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022.
- Bergmann et al. — *MVTec AD*, CVPR 2019.
- Li et al. — *Revisiting Batch Normalization for Practical Domain Adaptation*, 2016.
- Angelopoulos et Bates — *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*.

---

**Fatima Ezzahra ABARKHA** — Cycle ingénieur, Systèmes d'Information et Big Data · ENSA Berrechid
