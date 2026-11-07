"""Modèles de référence : TF-IDF + modèles linéaires.

Les n-grammes de caractères sont adaptés à la darija : ils captent les racines communes malgré
les variantes d'orthographe (arabe / arabizi) et les préfixes ou suffixes collés aux mots.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import RANDOM_STATE


def tfidf_features() -> FeatureUnion:
    return FeatureUnion([
        ("words", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


def baseline_models() -> dict[str, Pipeline]:
    return {
        "Naive Bayes (TF-IDF)": Pipeline([
            ("tfidf", tfidf_features()), ("clf", ComplementNB())]),
        "Régression logistique (TF-IDF)": Pipeline([
            ("tfidf", tfidf_features()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))]),
        "SVM linéaire (TF-IDF)": Pipeline([
            ("tfidf", tfidf_features()),
            ("clf", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE))]),
    }
