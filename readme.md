# Détection d’anomalies sur un graphe d’aéroports

Projet réalisé dans le cadre du cours **Bio-Inspired Machine Learning** — Master 2 IA, Université Claude Bernard Lyon 1 (2025–2026).

---

## Description

Ce projet vise à **détecter des anomalies sur les nœuds d’un graphe** d’aéroports, en estimant la population des villes associées à partir de leurs connexions aériennes et de caractéristiques géographiques.

L’objectif est d’identifier les villes dont la population semble incohérente, à l’aide de modèles de graphes (GCN, GraphSAGE) et d’une validation automatique via **Wikidata**.

---

## Architecture du projet

- main.py : point d entre du projet
- readme
- requierment.text
- data : fichier avec les données pour le projet
- output :
  - artifacts : resultats brut
  - auto_validation : resultats de wikidata
  - cache_wiki : cache local
- src :
  - config : pour centraliser les variables
  - preprocess : conversion du graphe vers le bon format pytoch gemetric
  - model :
    - mlp : modele baseline d un reseau de neurone donc sans structure de graphe
    - gcn : implémentation d un graph neural network
  - train : bouche d'entrainement
  - wikieval : validation des anomalis via l api wikidata
  - utils : fonction utilitaire pour le calcul de précision, la gestion des sauvegarde ...
  - experiments : le script pour lancer toutes les expereinces donc toutes les combinaisons possible ainqi que les tableau comparatifs

---

## Installation

### 1. Créer un environnement virtuel

```bash
python -m venv venv
source venv/bin/activate     # macOS / Linux
venv\Scripts\activate        # Windows
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 3. lancer le code -> toutes les exprience

```bash
python main.py
```

---

## Résultats

- output/artifacts/top40*node_anomalies*\*.csv : villes les plus suspectes
- output/artifacts/precision_at_k.png : comparaison de la précision des modèles
- output/auto_validation/topk_anomalies_verified.csv : validation via Wikidata
