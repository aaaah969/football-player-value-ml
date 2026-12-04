"""Project B as importable modules: the same steps as notebooks task1–task3, without the explanations.

config.py   paths, reference date, seed, feature lists, search spaces
data.py     load players + appearances, Task 1 scope and cleaning, the frozen train/test split
features.py Task 2 features and the preprocessing ColumnTransformer
train.py    Task 3: 5-fold CV of every model on TRAIN only, pick the winner, save it
evaluate.py the ONLY module that reads the test split; guarded so it scores at most once
"""
