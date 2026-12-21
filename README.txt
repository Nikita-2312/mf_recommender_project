MATRIX FACTORIZATION WITH BIASES - MODULAR PYTHON PROJECT
=========================================================

1. Install Python packages:
   pip install -r requirements.txt

2. Download MovieLens 100K:
   https://grouplens.org/datasets/movielens/100k/

3. Extract the dataset and put the file u.data here:
   dataset/ml-100k/u.data

4. Run from this project directory:
   python main.py

FILES
-----
config.py                 Project settings and paths
data_loader.py            Loads MovieLens 100K ratings
data_split.py             Reproducible train/test and validation splits
metrics.py                MAE, RMSE, NDCG@10
baselines.py              Global mean, item mean and bias-only models
item_based.py             Item-based cosine collaborative filtering
matrix_factorization.py   Biased matrix factorization trained with SGD
tuning.py                 Validation-based hyperparameter selection
visualization.py          Saves evaluation graphs
experiment.py              Runs repeated experiments and saves results
main.py                    Program entry point

IMPORTANT RESEARCH NOTES
------------------------
- The outer test set is not used for hyperparameter tuning.
- Similarities and model parameters are fitted using training data only.
- Results are reported over multiple fixed random splits.
- NDCG@10 is computed over held-out interactions for each user. It is not
  full-catalogue top-N recommendation evaluation.
- This is an implementation and experimental analysis of biased matrix
  factorization, not a novel algorithmic contribution by itself.
- The included item-based comparison uses cosine similarity. It is a
  comparison model, not the main selected research paper implementation.

For an M.Tech submission, document the exact experimental setup, report
actual measured values (never estimated values), discuss limitations, and
follow your institute's formatting and originality requirements.
