import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as LR

fscore_fuse = sys.argv[1]
fscores_dev = sys.argv[2:]

def load_score(fscore):
    score = pd.read_csv(
            fscore, sep=' ', header=None, 
            names=['enroll', 'test', 'flag', 'score']
    )
    return score

def load_eval_score(fscore):
    score = pd.read_csv(
            fscore.replace('dev_t12', 'eval_t12'), sep=' ', header=None, 
            names=['enroll', 'test', 'score']
    )
    return score

scores_dev = [load_score(fscore) for fscore in fscores_dev]
t = []
for scores in scores_dev:
    t.append(np.array(scores['score']))
x = np.stack(t).T
y = scores_dev[0]['flag']
model = LR(class_weight={1:1, 0:19}, fit_intercept=False)
model.fit(x, y)
print(model.coef_, model.intercept_)
y = model.decision_function(x)
score_new = scores_dev[0]
score_new['score'] = y
score_new.to_csv(f'{fscore_fuse}', sep=' ', header=None, index=False)

"""
scores_eval = [load_eval_score(fscore) for fscore in fscores_dev]
t = []
for scores in scores_eval:
    t.append(np.array(scores['score']))
x = np.stack(t).T
x_n = model.decision_function(x)
score_new = scores_eval[0]
score_new['score'] = x_n
score_new.to_csv(f'{fscore_fuse}', sep=' ', header=None, index=False)
"""
