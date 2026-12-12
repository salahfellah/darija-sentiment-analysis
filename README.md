# Analyse de sentiment en darija algérienne 🇩🇿

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.15-red) ![Transformers](https://img.shields.io/badge/🤗%20Transformers-5-yellow) ![License](https://img.shields.io/badge/License-MIT-green)

Classification du sentiment (positif / négatif) de commentaires écrits en **darija algérienne**, une langue
peu dotée en ressources numériques, écrite en lettres arabes **et** latines (« arabizi » : `3lach`, `s7a`, `bzaf`)
et souvent mélangée au français.

Le projet compare des modèles classiques (TF-IDF) au fine-tuning de **DziriBERT**, un modèle BERT pré-entraîné
sur la darija, et fournit un **outil d'annotation** pour construire un jeu de données personnel plus varié.

## Résultats

| Modèle | F1 macro (test) | Accuracy (test) |
|---|---|---|
| Régression logistique (TF-IDF) | 0,849 | 0,860 |
| Naive Bayes (TF-IDF) | 0,855 | 0,869 |
| SVM linéaire (TF-IDF mots + caractères) | 0,881 | 0,890 |
| **DziriBERT fine-tuné** | **0,922** | **0,925** |

Jeu de test : 335 commentaires jamais vus pendant l'entraînement ni le choix des modèles.

![Comparaison des modèles](reports/figures/04_comparaison_modeles.png)

**Ce que montre l'analyse des erreurs** (`notebooks/02_dziribert.ipynb`) : une partie des erreurs vient
d'étiquettes discutables dans les données publiques, du français écrit en lettres arabes (« ميرسي بور توت »)
et de l'ironie.

**Limite importante :** 99 % des commentaires annotés disponibles sont en écriture arabe. Les performances
sur l'arabizi ne sont donc pas mesurées par ce jeu de test, d'où le jeu de données personnel ci-dessous.

## Exemples de prédictions

| Commentaire | Prédiction |
|---|---|
| ربي يحفظك خويا، فيديو هايل وفادني بزاف | positif (1,00) |
| خدمة خايبة، ضيعتولنا الوقت | négatif (1,00) |
| bravo 3lik khouya, s7a ftourek | positif (1,00) |
| wallah ghir khayba had l'application, ma tekhdemch | négatif (1,00) |
| c'est nul, ma fhemt walou | négatif (0,99) |

## Données

| Source | Contenu | Utilisation |
|---|---|---|
| [Algerian_sentiment](https://huggingface.co/datasets/sepidmnorozy/Algerian_sentiment) | ≈ 730 commentaires annotés positif / négatif | Entraînement / évaluation |
| [Algerian-Arabic](https://huggingface.co/datasets/ranim/Algerian-Arabic) — *RANIM for Arabic NLP Solutions* | 1 500 commentaires annotés positif / négatif | Entraînement / évaluation |
| [Algerian-Youtube-Comments](https://huggingface.co/datasets/touati-kamel/Algerian-Youtube-Comments) (MIT) | 55 365 commentaires non annotés | Jeu de données personnel (annotation) |

Après fusion, normalisation et suppression des doublons : **2 227 commentaires**, 40,3 % positifs,
découpage stratifié 70 / 15 / 15.

## Méthode

1. **Normalisation** (`src/preprocessing.py`) : suppression des URL et mentions, des diacritiques et du tatweel,
   unification des variantes de lettres (أ إ آ → ا, ة → ه, ى → ي), réduction des répétitions
   (`bzzzzaf` → `bzzaf`, `ههههه` → `هه`), détection de l'écriture (arabe, arabizi, latin, mixte).
2. **Modèles de référence** (`src/baselines.py`) : TF-IDF combinant mots et n-grammes de caractères (2 à 5),
   avec régression logistique, Naive Bayes et SVM linéaire.
3. **Fine-tuning de [DziriBERT](https://huggingface.co/alger-ia/dziribert)** (`src/train_transformer.py`) :
   4 époques, taux d'apprentissage 3e-5, sélection de la meilleure époque sur le F1 macro de validation.
4. **Évaluation** : F1 macro (classes déséquilibrées), matrice de confusion, analyse des erreurs.

## Jeu de données personnel (en cours)

Pour aller au-delà des données publiques, le projet inclut un outil d'annotation en **3 classes**
(positif / négatif / neutre) sur 3 000 commentaires YouTube algériens, dont ≈ 12 % en arabizi ou en lettres latines :

```bash
python -m src.annotate sample --n 3000          # tirer l'échantillon
python -m src.annotate label --annotator salah  # interface d'annotation dans le navigateur
python -m src.agreement salah annotateur2       # accord inter-annotateurs (kappa de Cohen)
```

Pour mesurer ce que le jeu de test public ne voit pas, les 369 commentaires en lettres latines de l'échantillon
(225 en arabizi, 102 en lettres latines, 42 mixtes) sont étiquetés à partir de suggestions pré-remplies par un grand modèle de langue (LLM),
confirmées ou corrigées une par une ; la suggestion est conservée à côté du choix final. Les modèles sont ensuite
évalués écriture par écriture ([`notebooks/03_ecritures_latines.ipynb`](notebooks/03_ecritures_latines.ipynb),
à exécuter sur Google Colab) :

```bash
python -m src.annotate review --annotator salah --suggestions data/annotation/suggestions_latin.csv
python -m src.eval_by_script --annotator salah  # F1 macro par écriture, DziriBERT et SVM TF-IDF
```

Les règles d'annotation sont dans [`data/annotation/GUIDE_ANNOTATION.md`](data/annotation/GUIDE_ANNOTATION.md).

## Démo

```bash
python app/app.py
```

Interface web (Gradio) : on tape un commentaire, le modèle affiche le sentiment et sa probabilité.

## Installation

```bash
git clone https://github.com/salahfellah/darija-sentiment-analysis.git
cd darija-sentiment-analysis
python -m venv .venv
# Windows : .venv\Scripts\activate   |   Linux/macOS : source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m src.data                 # télécharge et prépare les données
python -m src.train_transformer    # fine-tuning de DziriBERT (≈ 45 min sur CPU, quelques minutes sur GPU)
pytest
```

## Structure

```
├── app/app.py                  démo Gradio
├── data/annotation/            guide et échantillon pour le jeu de données personnel
├── notebooks/
│   ├── 01_donnees_et_baselines.ipynb
│   └── 02_dziribert.ipynb
├── reports/                    métriques (JSON), prédictions et figures
├── src/
│   ├── preprocessing.py        normalisation de la darija
│   ├── data.py                 téléchargement, fusion, découpage
│   ├── baselines.py            modèles TF-IDF
│   ├── train_transformer.py    fine-tuning de DziriBERT
│   ├── annotate.py             outil d'annotation
│   └── agreement.py            accord inter-annotateurs
└── tests/                      tests unitaires (pytest)
```

## Ce que j'ai appris

- **Une base solide d'abord.** Le SVM sur TF-IDF (mots + n-grammes de caractères) atteint déjà 0,881 de F1 macro.
  Sans cette référence, impossible de savoir si les 0,922 de DziriBERT valent les 46 minutes d'entraînement :
  le gain réel est de 4 points.
- **La normalisation compte autant que le modèle** : en darija, un même mot s'écrit de plusieurs façons
  (`bzaf`, `bzzzaf`, `بزاف`). D'où la normalisation (`src/preprocessing.py`) et le TF-IDF qui combine mots et
  n-grammes de caractères, plus robustes aux variantes d'écriture.
- **Les données sont la vraie limite.** L'analyse des erreurs montre que plusieurs « erreurs » du modèle sont des
  étiquettes discutables dans les jeux publics, et 99 % des commentaires annotés sont en écriture arabe : le score
  ne dit rien de l'arabizi. D'où l'outil d'annotation et le guide, pour construire un jeu plus représentatif.
- **Choisir la bonne métrique** : avec 40 % de positifs, l'accuracy flatte le modèle ; le F1 macro donne le même
  poids aux deux classes.
- **Surveiller la perte de validation**, pas seulement le score : elle remonte alors que le F1 progresse encore,
  signe d'un modèle trop confiant. Avec 2 227 exemples, plus d'époques mèneraient au sur-apprentissage.

## Remerciements

Données : *Algerian_sentiment*, **RANIM for Arabic NLP Solutions**, *Algerian-Youtube-Comments*.
Modèle : **DziriBERT** (Abdaoui et al., 2021).

## Auteur

Gofrane El-Hadj Salah Fellah — élève ingénieur en génie logiciel (5ᵉ année), Université Constantine 2 – Abdelhamid Mehri

- GitHub : [salahfellah](https://github.com/salahfellah)
- LinkedIn : [salah-fellah](https://www.linkedin.com/in/salah-fellah)
- Email : [eng.fellahsalah@gmail.com](mailto:eng.fellahsalah@gmail.com)
