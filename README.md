# Simulateur de lame vibrante

Application Python qui simule les vibrations d'une lame encastrée à une extrémité, sur laquelle on dépose une masse. Elle calcule la déformation de la lame au cours du temps, estime sa fréquence d'oscillation et compare le résultat aux mesures d'un prototype réel.

Projet de cours réalisé seul par Gaspari Mekogtso Labissinie à l'Université Laval, hiver 2026.

![Comparaison entre la simulation et le prototype pour une masse de 50 g](images/simulation-prototype-50g.png)

## Résultats

Essai avec une masse de 50 g déposée sur le plateau :

| Mesure | Simulation | Prototype | Écart |
|---|---|---|---|
| Fréquence d'oscillation | 8,6 Hz | 8,7 Hz | 1,5 % |
| Position finale du bout de la lame | −5,85 mm | −5,82 mm | 0,5 % |

Sur les six premières secondes, l'écart quadratique moyen est de 0,3 mm. Il vient surtout d'un léger décalage de phase et d'un amortissement un peu différent.

## Fonctionnalités

- Réglage de la lame, du plateau, de la masse déposée, de l'aimant et de l'actionneur
- Animation de la lame et courbe de déflexion
- Import d'un essai réel en CSV et superposition avec la simulation
- Estimation de la fréquence par FFT
- Profil de masse le long de la lame
- Export des résultats en CSV et sauvegarde des réglages en JSON

![Interface du simulateur](images/interface.png)

## Modèle physique

![Forces appliquées à la lame](images/schema.png)

La lame suit l'équation d'Euler-Bernoulli amortie, résolue par différences finies avec un schéma explicite. Le modèle prend en compte :

- la masse de la lame ;
- le plateau, réparti sur un segment ;
- la masse déposée et l'aimant, considérés comme ponctuels ;
- le poids de chaque élément ;
- l'amortissement ;
- la force d'un actionneur : constante, impulsion ou sinus.

Le calcul se fait en deux temps. La lame se stabilise d'abord sous le poids du plateau et de l'aimant, puis la masse est déposée et la simulation enregistre la réponse.

Le passage de l'équation continue à la formule programmée est détaillé dans [equations.pdf](equations.pdf).

## Lancer le simulateur

Avec Python 3 et Tkinter, inclus dans l'installation Windows standard :

```
pip install -r requirements.txt
python simulateur.py
```

Pour comparer avec le prototype : **Choisir fichier**, sélectionner `essai_prototype_50g.csv`, puis **Lancer la simulation**. L'essai commence à 2 s dans ce fichier et la masse est posée vers 2,2 s : il faut décaler les temps pour superposer les courbes comme ci-dessus. Le calcul prend plusieurs dizaines de secondes.

## Limites connues

- **Longueur simulée.** Les conditions aux limites sont appliquées sur les nœuds ajoutés aux extrémités. La lame calculée mesure donc 26,3 cm au lieu de 24,6 cm avec le maillage par défaut. Pour une lame nue, la fréquence obtenue est de 14,6 Hz, contre 16,7 Hz en théorie. L'accord avec le prototype dépend donc aussi du réglage des paramètres, comme le module de Young. L'écart diminue avec un maillage plus fin.
- **Unité du CSV.** L'en-tête de l'essai indique des millimètres, mais les valeurs sont en mètres.
- **Stabilité.** Un maillage plus fin demande un pas de temps plus petit, sinon le calcul diverge.

## Technologies

Python, NumPy, Matplotlib, Tkinter.
