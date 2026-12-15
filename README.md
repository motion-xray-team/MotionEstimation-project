<div align="center">
  <img src="assets/motion-xray-banner.png" alt="Motion X-Ray — visualisation d'un champ de flot optique" width="100%">
  <br>
  <h1>Motion X-Ray</h1>
  <p><strong>Estimation dense du mouvement par flot optique</strong></p>
  <p>Comparaison de Lucas–Kanade, Lucas–Kanade pyramidal et Horn–Schunck sur des scènes synthétiques et Middlebury.</p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python 3">
    <img src="https://img.shields.io/badge/NumPy-1.26%2B-013243?logo=numpy&logoColor=white" alt="NumPy 1.26 ou plus récent">
    <img src="https://img.shields.io/badge/SciPy-1.11%2B-8CAAE6?logo=scipy&logoColor=white" alt="SciPy 1.11 ou plus récent">
    <img src="https://img.shields.io/badge/Projet-académique-6C63FF" alt="Projet académique">
  </p>
  <p>
    <a href="report/report.pdf">Lire le rapport</a> ·
    <a href="#installation">Installer</a> ·
    <a href="#reproduire-les-expériences">Reproduire les expériences</a>
  </p>
</div>

---

## Présentation

**Motion X-Ray** implémente et compare trois approches classiques du flot optique dense. À partir de deux images successives, chaque méthode estime un vecteur de déplacement pour les pixels de l’image. Le projet met l’accent sur une comparaison reproductible : mêmes entrées prétraitées, vérité terrain commune et métriques cohérentes.

Réalisé par **Mohamed et Yahya**.

### Méthodes comparées

- **Lucas–Kanade (LK)** — méthode locale qui estime le mouvement dans une fenêtre autour de chaque pixel.
- **Lucas–Kanade pyramidal** — traite les images à plusieurs échelles pour mieux gérer les déplacements plus importants.
- **Horn–Schunck (HS)** — méthode globale qui régularise le champ de mouvement afin d’obtenir une estimation dense et lisse.

Les images sont converties en niveaux de gris, normalisées et légèrement lissées avant l’estimation. Les hyperparamètres de l’expérience principale sont réglés sur la paire synthétique, puis gardés fixes pour les autres scènes.

## Résultat visuel

Exemple de vecteurs estimés sur la paire synthétique, comparés à la vérité terrain :

![Comparaison des champs de mouvement estimés par Horn–Schunck et Lucas–Kanade avec la vérité terrain](report/figures/fig_quiver_hs_vs_lk.png)

## Résultats principaux

Erreur de flot moyen (EPE, en pixels) mesurée dans les expériences du projet :

| Séquence | Lucas–Kanade | LK pyramidal | Horn–Schunck |
|:--|--:|--:|--:|
| Synthétique | 0.331 px | **0.059 px** | 0.156 px |
| RubberWhale | 0.473 px | 0.491 px | **0.439 px** |
| Venus | 2.006 px | **0.978 px** | 2.172 px |
| Grove3 | 1.840 px | **1.270 px** | 2.569 px |

Sur ces essais, le LK pyramidal obtient la meilleure EPE sur la paire synthétique, Venus et Grove3 ; Horn–Schunck est légèrement meilleur sur RubberWhale. Les résultats dépendent des scènes, des paramètres et de la machine utilisée : ils ne constituent pas une garantie de performance générale.

## Installation

Prérequis : Python 3 et `pip`.

```bash
# Depuis la racine du dépôt
python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Lancer les tests :

```bash
pytest -q
```

## Données

La paire synthétique et sa vérité terrain sont incluses dans `data/synthetic/`. Les scènes Middlebury utilisées pour l’évaluation sont **téléchargées séparément** et ne sont pas incluses dans Git.

Télécharger les scènes par défaut (RubberWhale, Venus et Grove3) :

```bash
python scripts/download_data.py
```

Voir les scènes disponibles ou choisir une sélection :

```bash
python scripts/download_data.py --list
python scripts/download_data.py --scenes RubberWhale Venus
```

Les données Middlebury proviennent du [benchmark Middlebury Optical Flow](https://vision.middlebury.edu/flow/). Consultez ses conditions d’utilisation pour les données téléchargées.

## Reproduire les expériences

Comparaison principale — écrit le tableau dans `experiments/results/` :

```bash
python experiments/run_comparison.py
```

Autres expériences disponibles :

```bash
python experiments/run_nonrigid.py
python experiments/run_lk_sweep.py
python experiments/run_hs_sweep.py
python experiments/run_noise_robustness.py
```

Les balayages de paramètres, le test de robustesse au bruit et l’expérience de déformation non rigide complètent la comparaison principale.

## Mesures

- **EPE** (*End-Point Error*) : distance moyenne, en pixels, entre le vecteur estimé et la vérité terrain.
- **Erreur angulaire** : écart angulaire moyen entre les vecteurs estimés et réels.
- **Taux de mauvais pixels** : proportion des pixels dont l’erreur dépasse le seuil défini par l’expérience.
- **Temps d’exécution** : durée mesurée par méthode ; elle dépend notamment du matériel et de l’environnement d’exécution.

## Organisation du dépôt

```text
src/                 Implémentations LK, LK pyramidal, Horn–Schunck et prétraitement
evaluation/          Chargement de la vérité terrain et métriques
visualization/       Outils de visualisation des champs de mouvement
experiments/         Scripts d’expériences et résultats
scripts/             Téléchargement des données Middlebury
tests/               Tests automatisés
data/synthetic/      Paire synthétique et flot de référence
report/              Rapport et figures
presentation/        Supports de présentation
```

## Rapport

Le rapport du projet est disponible dans [`report/report.pdf`](report/report.pdf), avec sa source LaTeX dans [`report/report.tex`](report/report.tex).
