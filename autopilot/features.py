"""What the router reads: the words of the prompt, which product feature sent it, and its length.

Word and word-pair weights (TF-IDF) learned from the training questions. An earlier version used a
sentence embedding (bge-small, a 67 MB download); on the same questions the words did as well, start
instantly and are small enough to run in a browser, so they are what ships.
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_CHARS = 2000        # a prompt's opening says what it is; the rest is only counted
WORDS = 6000


class Features:
    def __init__(self, tasks, words=WORDS):
        self.tasks = list(tasks)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, max_features=words)

    def fit(self, questions):
        self.vec.fit([q[:MAX_CHARS] for q in questions])
        return self

    def transform(self, questions, tasks):
        """One row per prompt: its words, a one for its task, and its length in words."""
        onehot = np.array([[t == name for name in self.tasks] for t in tasks], float).reshape(len(questions), -1)
        length = np.log1p([[len(q.split())] for q in questions]).reshape(-1, 1) / 8
        return sp.csr_matrix(sp.hstack([self.vec.transform([q[:MAX_CHARS] for q in questions]), onehot, length]))
