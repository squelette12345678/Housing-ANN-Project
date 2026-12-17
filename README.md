# Housing ANN — Application Streamlit

Application web de prédiction de `furnishingstatus` à partir du modèle ANN entraîné dans le notebook.

## 1. Structure attendue

```text
housing_ann_streamlit/
├── app.py
├── requirements.txt
├── runtime.txt
├── .gitignore
└── models/
    ├── ann_model.keras
    ├── preprocessor.joblib
    ├── label_encoder.joblib
    └── model_metadata.json
```

## 2. Préparer les fichiers du modèle

Le notebook fourni contient le code d'entraînement et de sauvegarde, mais ses cellules ne contiennent pas de résultats d'exécution. Il faut donc :

1. Ouvrir `01_Housing_ANN_entrainement_complet.ipynb`.
2. Vérifier que `Housing.csv` est accessible dans le dossier `data/` ou à la racine.
3. Exécuter toutes les cellules, jusqu'à la section « Test de rechargement ».
4. Récupérer les quatre fichiers créés dans le dossier `models/` du notebook.
5. Copier ces quatre fichiers dans le dossier `models/` de cette application.

**Important :** les versions de TensorFlow et scikit-learn utilisées pour charger les artefacts doivent être compatibles avec celles qui ont servi à les créer. Les versions dans `requirements.txt` sont une base de déploiement. Si l'environnement du notebook utilise d'autres versions, alignez-les avant le déploiement.

## 3. Tester localement

Avec Python 3.11 :

```bash
python -m venv .venv
```

Windows :
```bash
.venv\Scripts\activate
```

Linux/macOS :
```bash
source .venv/bin/activate
```

Installer les dépendances et démarrer l'application :

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 4. Déployer sur Streamlit Community Cloud

1. Créer un dépôt GitHub et y ajouter `app.py`, `requirements.txt`, `runtime.txt`, `.gitignore` et le dossier `models/` contenant les quatre artefacts.
2. Vérifier que les fichiers du modèle sont bien présents sur GitHub.
3. Ouvrir https://share.streamlit.io/ et se connecter avec GitHub.
4. Cliquer sur **Create app**.
5. Sélectionner le dépôt, la branche et `app.py` comme fichier principal.
6. Déployer l'application.

Le dépôt doit contenir les artefacts du modèle pour que l'application puisse démarrer. Vérifier la taille du dépôt et les limites courantes de GitHub/Streamlit avant d'y pousser les fichiers.

## 5. Sécurité et limites

- Ne pas téléverser de données personnelles ou confidentielles dans un dépôt public.
- Ne charger que les fichiers `joblib` que vous avez vous-même générés et dont vous connaissez la provenance.
- Les prédictions sont indicatives et dépendent des données et des performances du modèle.
