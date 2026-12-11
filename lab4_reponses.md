# Lab 4 — CI/CD MLOps avec GitHub Actions et GitFlow

**Étudiante :** Safae El Ouajidi

## Étape 1 — Dépôt GitHub et branches GitFlow

### 1. Quelle est la différence entre un dépôt local et un dépôt distant ?
Le dépôt local se trouve sur mon ordinateur et permet de modifier les fichiers, créer des branches et enregistrer des commits. Le dépôt distant est hébergé sur GitHub et permet de partager le code, de synchroniser les modifications et de déclencher les workflows automatisés.

### 2. Pourquoi créer develop plutôt que développer directement sur main ?
La branche `develop` permet d'intégrer et de tester les nouvelles fonctionnalités avant leur livraison. La branche `main` reste réservée aux versions stables et validées du projet.

### 3. Quel est le rôle de git push -u origin develop ?
Cette commande publie la branche locale `develop` sur le dépôt distant `origin`. L'option `-u` configure la branche distante comme branche de suivi, ce qui permet ensuite d'utiliser `git push` et `git pull` sans préciser son nom.

## Étape 2 — Variables, secrets et environnement

### 1. Pourquoi F1_GATE_THRESHOLD est-il une variable ordinaire ?
Cette variable contient le seuil minimal de performance du modèle, fixé à 0,70. Ce paramètre de configuration n'est pas confidentiel et peut être modifié sans changer le code du workflow.

### 2. Pourquoi une clé d'accès SSH ou un token réel doit-il être stocké comme secret ?
Ces informations donnent accès à des ressources protégées. Les stocker dans les secrets GitHub Actions évite de les inscrire directement dans le code versionné. Elles ne doivent pas être affichées dans les logs. Dans ce TP, `DEMO_SECRET` est un secret fictif qui n'est pas utilisé lors du déploiement simulé.

### 3. Quelle différence existe-t-il entre une branche Git et un environnement de déploiement ?
Une branche Git représente une ligne de développement du code. Un environnement de déploiement représente une cible de livraison, comme `staging` ou `production`, à laquelle peuvent être associées des règles de protection et des configurations spécifiques.

## Étape 3 — Workflow CI/CD adapté à GitFlow

Le fichier `.github/workflows/mlops-ci-cd.yml` définit trois jobs :

- `ci` : installation des dépendances et vérification de la syntaxe Python.
- `ml_validation` : exécution du pipeline DVC, contrôle du F1-score et publication des artefacts ML.
- `cd` : téléchargement des artefacts validés et simulation de la livraison vers `staging` après un push sur `main`.

L'ordre d'exécution sur `main` est `ci → ml_validation → cd`. Aucun serveur réel n'est utilisé.

## Étape 4 — Déclenchement et analyse des pipelines

### 1. Pourquoi faut-il se positionner sur develop avant de commiter le workflow ?
Cela permet d'intégrer et de tester le workflow sur la branche de développement avant de le transférer vers `main`. On évite ainsi de modifier directement la branche stable.

### 2. Pourquoi le job cd n'est-il pas exécuté sur une branche feature/* ?
Une branche `feature/*` sert à développer une fonctionnalité qui n'est pas encore prête à être livrée. La condition du job `cd` autorise uniquement les événements `push` sur `main`. Sur une branche feature, seule la CI s'exécute.

### 3. Quel est le rôle de needs: ci ?
Cette instruction définit une dépendance entre les jobs. Le job `ml_validation` attend la réussite de `ci` avant de démarrer, à condition que ses propres conditions d'exécution soient satisfaites. Si la CI échoue, la validation ML est ignorée.

### 4. Quelle différence existe-t-il entre le cache pip et les artefacts ML ?
Le cache pip conserve les fichiers téléchargés lors de l'installation des dépendances afin d'accélérer les prochaines exécutions. Les artefacts ML sont les résultats du pipeline, notamment les modèles, les métadonnées du registre et les rapports de métriques. Ils sont publiés par `ml_validation`, puis téléchargés par `cd` pour la livraison simulée.

### 5. Que se passe-t-il si le F1-score est inférieur au seuil de validation ?
Si le F1-score est inférieur à 0,70, le Quality Gate échoue et le script retourne un code de sortie non nul. Le job `ml_validation` échoue, les artefacts ne sont pas publiés par l'étape suivante et le job `cd` ne s'exécute pas. Un score égal au seuil est accepté par le Quality Gate du workflow.

### 6. Pourquoi le workflow applique-t-il davantage de contrôles sur release/* que sur feature/* ?
Une branche feature contient des modifications en cours de développement, pour lesquelles une vérification rapide du code suffit dans ce TP. Une branche release prépare une version stable : il faut donc vérifier également la reproductibilité du pipeline DVC et les performances du modèle avant la fusion vers `main`.

### 7. Pourquoi faut-il réintégrer les éventuelles corrections de release dans develop ?
Les corrections réalisées pendant la préparation de la release doivent être conservées dans la branche de développement afin d'éviter leur perte lors des prochaines versions. Cette réintégration permet de maintenir la cohérence entre les branches.

### 8. Comment ajouter une approbation manuelle avant une livraison en production ?
Il faut créer un environnement `production` dans `Settings → Environments`, puis configurer des approbateurs dans la règle `Required reviewers`, si cette fonctionnalité est disponible pour le dépôt. Le job de livraison doit référencer cet environnement avec `environment: production`. Il attend alors une approbation autorisée avant de démarrer. Cette configuration est une possibilité d'évolution, non une étape réalisée dans le TP.

### Résultats observés

| Événement | CI | Validation ML | CD |
|---|---|---|---|
| Push sur feature/ci-experiment | Réussi | Ignoré | Ignoré |
| Push sur develop | Réussi | Réussi | Ignoré |
| Push sur release/v1.0.0 | Réussi | Réussi | Ignoré |
| Pull request vers develop ou main | Réussi | Ignoré | Ignoré |
| Push sur main après fusion | Réussi | Réussi | Réussi |

Les statuts des jobs hors `main` sont présentés selon les conditions du workflow et les exécutions globalement réussies. Le comportement sur `hotfix/*` n'a pas été testé : selon le workflow, seule la CI s'exécuterait lors d'un push sur cette branche.

L'exécution n°8 sur `main` a confirmé le succès des trois jobs : CI (29 s), validation ML (44 s) et déploiement staging (5 s). La durée totale affichée est de 1 min 28 s, avec un artefact publié. Les avertissements liés à Node.js 20 n'ont pas empêché la réussite du workflow.

La branche utilisée est `release/v1.0.0`, au lieu de la version d'exemple `release/1.3.0`. La synchronisation de `develop` a été réalisée par fusion de `main` dans `develop` ; les deux branches pointaient ensuite vers le même commit `2da3fce`. La publication d'un tag correspondant à ce commit n'a pas été confirmée. Le workflow ne possède pas de déclencheur sur les tags.
