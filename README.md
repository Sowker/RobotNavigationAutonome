<h1 align="center">Navigation autonome : recherche et localisation de source de pollution</h1>

<p align="center">
  Projet du cours <b>ST2ROB – Robotique</b> · EFREI Paris · Majeure systèmes robotiques et drones
</p>

<p align="center">
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white">
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-11557C">
  <img alt="Résultats" src="https://img.shields.io/badge/cartes%20al%C3%A9atoires-150%2F150-2ca02c">
</p>

<p align="center">
  <img src="docs/demo_difficulte3_aleatoire.gif" alt="Animation du robot sur une carte aléatoire à trois sources" width="460">
</p>

Un robot mobile intervient sur un site d'où s'échappe un polluant. Il ne dispose que d'un capteur qui mesure le niveau de pollution **à l'endroit où il se trouve**. Il doit :

- **Mission 1** : localiser la source principale du polluant et relever son niveau de pollution ;
- **Mission 2** : déterminer la forme du nuage de polluant.

Le nombre de sources (jusqu'à 3) et la valeur de leurs pics sont inconnus : le robot n'utilise jamais la valeur du maximum pour décider.

## Sommaire

- [Exemple : trois sources, carte aléatoire](#exemple--trois-sources-carte-aléatoire)
- [L'idée de départ](#lidée-de-départ)
- [La méthode, étape par étape](#la-méthode-étape-par-étape)
- [Résultats](#résultats)
- [Lancer le projet](#lancer-le-projet)
- [Fichiers](#fichiers)
- [Limites](#limites)

## Exemple : trois sources, carte aléatoire

`Potential(difficulty=3, random=True)`, graine 42 (figure 5 du rapport).

![Graine 42, sans et avec vérification des coins](docs/verification_coins.png)

Le robot part de (−20 ; −20) et tombe d'abord sur le nuage d'une **petite source isolée**, en bas à gauche.

- **À gauche, sans vérification des coins**, il ne fait que le tour de ce nuage et finit sur le mauvais pic.
- **À droite, avec la méthode finale**, il vérifie les coins de la carte (losanges orange) pendant le tour. En partant vers le coin (−25 ; 25), il rencontre le nuage de la **source principale**, en fait le tour, le retient comme le plus grand, puis rejoint son pic.

```
Pic trouvé    : f = 313.201 en (-3.782, 13.446)
Pic théorique : f = 313.202 en (-3.764, 13.521)
```

Le pic est trouvé à 8 cm près. Le pic théorique n'est affiché que pour vérification : le robot ne l'utilise jamais pour naviguer.

| Couleur | Phase |
|---|---|
| gris | approche en ligne droite |
| rouge | tour du contour f = 240 |
| orange | aller-retour vers un coin |
| vert | finition pas à pas jusqu'au pic |

## L'idée de départ

Chercher le pic directement (en remontant le gradient, par exemple) ne permet pas de distinguer un maximum local du maximum global quand il y a plusieurs sources, et oblige le robot à parcourir des distances juste pour prendre des mesures.

J'ai donc commencé par la mission 2 : le robot **fait le tour du nuage** en suivant la ligne de niveau f = fSeuil = 240. Le contour donne la forme du nuage, et les points enregistrés pendant ce tour servent à trouver la source, sans trajet supplémentaire.

En regardant comment `Potential.py` construit la pollution, `f = 310 + log10(Σ poids × gaussienne)`, on voit qu'au niveau 240 chaque source est entourée d'une zone fermée dont la taille dépend de son poids :

| Source | Poids | Pic | Zone au niveau 240 |
|---|---|---|---|
| g1 (principale) | 10 000 | ≈ 313,2 | disque de rayon ≈ 18,4 m |
| g2 | 1 | ≈ 309,6 | ellipse de 16 × 8 m |
| g3 | 10⁻⁸ | ≈ 301,3 | disque de rayon ≈ 15 m |

D'où l'intuition qui guide tout le projet : **la source principale est celle qui a la plus grande zone**. Quand plusieurs nuages se touchent, le contour est formé d'arcs de cercle, un par source, et la source principale correspond à l'arc de plus grand rayon.

La méthode a été construite progressivement, comme le propose le sujet : une source, puis plusieurs sources collées, puis les cartes aléatoires.

## La méthode, étape par étape

### 1. Une seule source : tour du contour et centre du cercle

Le robot suit la ligne f = 240 en gardant le nuage à sa gauche, avec un correcteur proportionnel-dérivé sur l'écart au niveau :

```
θr = θ − kp · (f − fSeuil) − kd · df/dt        (kp = 0,06 ; kd = 0,08)
```

Il n'enregistre un point que s'il est vraiment sur le contour (`|f − fSeuil| < 3`). Avec une seule source, le contour est un cercle : on ajuste l'équation `x² + y² + D·x + E·y + F = 0`, linéaire en D, E et F, par moindres carrés (`np.linalg.lstsq`), ce qui donne directement le centre et le rayon.

Depuis ce centre, une **recherche pas à pas** affine la position : le robot mesure f en quatre points voisins, se déplace vers le meilleur, ou divise le pas par deux si aucun n'est meilleur, jusqu'à un pas de 10 cm.

![Une source : tour du contour, cercle ajusté et zoom sur la recherche pas à pas](docs/une_source.png)

### 2. Plusieurs sources : découpage en arcs

Un nuage formé par une seule source est convexe : en le contournant, le robot tourne toujours à gauche et son cap augmente. Là où deux nuages se rejoignent, il franchit un creux par un **virage à droite** et son cap baisse brutalement. Ces virages découpent le contour en arcs, un par source, et on ajuste un cercle sur chacun.

![Cap du robot pendant le tour et arcs obtenus](docs/decoupage_arcs.png)

### 3. Choix de la source : le test du disque

Le plus grand cercle n'est pas toujours le bon : le côté plat de l'ellipse de g2 ressemble localement à un cercle d'environ 30 m, plus grand que celui de la source principale (18,4 m).

f est le logarithme d'une somme : les autres sources ajoutent de la surface au nuage, elles n'en retirent jamais. Le disque de chaque source est donc entièrement contenu dans le nuage, et **aucun point du contour ne peut se trouver à l'intérieur du cercle d'une vraie source**. Pour chaque arc, on calcule la distance entre le centre du cercle ajusté et tous les points du contour : si l'un d'eux est à l'intérieur, le cercle est rejeté.

<p align="center">
  <img src="docs/test_disque.png" alt="Test du disque : le faux cercle de l'ellipse est rejeté" width="480">
</p>

Ici, le faux cercle (rouge, R = 29,4 m) contient des points du contour : il est rejeté. Le vrai cercle (vert, R = 18,4 m) est retenu.

### 4. Cartes aléatoires : ne pas oublier un nuage séparé

Dans environ 13 % des cartes aléatoires, le nuage d'une petite source ne touche pas celui de la source principale. Comme les zones au niveau 240 sont très larges, une source cachée finit forcément par être touchée si le robot va voir du côté de chaque coin de la carte. Pendant le tour du premier nuage, le robot vérifie donc les coins (−25 ; 25), (25 ; 25) et (25 ; −25) :

```
pour chaque coin non testé :
    au point du contour le plus proche du coin :
        Rarret = plus grand cercle valide déjà mesuré
        si distance au coin < Rarret : pas la place pour une source plus grande, rester sur le contour
        sinon : partir tout droit vers le coin
            si un nouveau nuage est rencontré : en faire le tour, mémoriser son cercle
            revenir au point de départ et reprendre le tour
à la fin du tour : garder le plus grand cercle (nuage initial ou nuage d'un coin)
```

C'est ce qui permet de résoudre l'exemple de la graine 42 [plus haut](#exemple--trois-sources-carte-aléatoire).

### Machine à états

| Phase | Rôle |
|---|---|
| 0 | approche en ligne droite jusqu'au contour |
| 1 | tour du contour, nuage à gauche |
| 2 | aller vers un coin |
| 3 | retour au contour et reprise du tour |
| 4 | aller au centre du plus grand cercle |
| 5 | recherche pas à pas |
| 6 | aller au meilleur point, afficher le pic |

## Résultats

Une carte est réussie si le robot s'arrête à moins de 0,5 m du vrai maximum.

| Scénario | Résultat | Écart à la source | Distance parcourue |
|---|---|---|---|
| `difficulty=1, random=False` | réussi | 2,3 cm | 172 m |
| `difficulty=2, random=False` | réussi | 5,3 cm | 188 m |
| `difficulty=3, random=False` | réussi | 9,3 cm | 199 m |
| `difficulty=1, random=True` (20 cartes) | 20 / 20 | | |
| `difficulty=2, random=True` (20 cartes) | 20 / 20 | | |
| `difficulty=3, random=True` (20 cartes) | 20 / 20 | 5 cm en moyenne | 295 m en moyenne |

![Exemples de cartes aléatoires à trois sources](docs/cartes_aleatoires.png)

Exemples de cartes aléatoires (figure 6 du rapport). Sur les cartes en bas à gauche et à droite, le robot commence par le tour d'une petite source et trouve la source principale grâce aux coins. Sur la carte en haut au milieu, l'ellipse de g2 forme un nuage séparé.

## Lancer le projet

Python ≥ 3.14 avec matplotlib, numpy et scipy :

```bash
uv sync                 # ou : pip install matplotlib numpy scipy
python RobotNavPot.py
```

Le scénario se choisit à la ligne 24 de `RobotNavPot.py` :

```python
pot = Potential.Potential(difficulty=3, random=True)   # difficulty = 1, 2 ou 3
```

Le programme affiche le pic trouvé et le pic théorique, trace la trajectoire sur la carte de pollution, puis enregistre une animation dans `robot.gif`, ce qui prend quelques minutes.

## Fichiers

| Fichier | Contenu |
|---|---|
| `RobotNavPot.py` | algorithme de navigation (à lancer) |
| `Potential.py` | génération du nuage de pollution (fourni) |
| `Robot.py`, `Timer.py` | modèle du robot, points de passage et minuteries (fournis) |
| `RémiPyt-Projet-IntroRobotique.pdf` / `.docx` | rapport détaillé : démarche, pseudo-code, tests |
| `Projet - Recherche de source.pdf` | sujet |
| `docs/` | images de ce README |

## Limites

- La méthode suppose que la source principale a le plus grand nuage au niveau 240 : c'est vrai avec les poids de `Potential.py`, pas en général.
- La vérification des coins repose sur la largeur des zones au niveau 240 : elle est validée par la simulation, pas démontrée pour n'importe quelle carte.
- Quand deux nuages se rejoignent sans creux marqué, leurs bords forment un seul arc et la source principale peut être rejetée.
- Les marges (`tolDisque` = 2 m, `tolContour` = 3) sont réglées empiriquement.

---

<p align="center">
  Rémi Pyt · EFREI Paris, 2026<br>
  <sub>Fichiers <code>Potential.py</code>, <code>Robot.py</code> et <code>Timer.py</code> fournis par S. Bertrand.</sub>
</p>
