
# Movie Recommendation System Using Biased Matrix Factorization

## 1. Project Overview

This project implements a personalized movie recommendation system using **Biased Matrix Factorization**, based on the research paper:

**"Matrix Factorization Techniques for Recommender Systems"**

Authors: Yehuda Koren, Robert Bell, and Chris Volinsky  
Published in: IEEE Computer, Volume 42, Issue 8, 2009.

The system predicts user ratings for movies using historical rating data. It uses global average ratings, user biases, movie biases, and latent factor vectors to generate personalized rating predictions.

The implementation is evaluated using the MovieLens 100K dataset.

## 2. Objectives

- Implement a biased matrix factorization recommendation model.
- Predict movie ratings based on user preferences and movie characteristics.
- Apply Stochastic Gradient Descent (SGD) for model optimization.
- Use regularization to reduce overfitting.
- Compare matrix factorization with baseline recommendation methods.
- Evaluate model performance using MAE, RMSE, and NDCG@10.
- Analyze the effect of different hyperparameter configurations.

## 3. Research Paper

**Title:** Matrix Factorization Techniques for Recommender Systems

**Authors:** Yehuda Koren, Robert Bell, and Chris Volinsky

**Publication:** IEEE Computer, 42(8), 30–37, 2009.

**DOI:** https://doi.org/10.1109/MC.2009.263

## 4. Dataset

This project uses the MovieLens 100K dataset.

Dataset details:

| Description | Value |
|---|---:|
| Total ratings | 100,000 |
| Total users | 943 |
| Total movies | 1,682 |
| Rating range | 1 to 5 |

Dataset source:

https://grouplens.org/datasets/movielens/100k/

Download the dataset and place the `u.data` file inside:

    dataset/
        ml-100k/
            u.data

## 5. Methodology

The project follows these major steps:

1. Load the MovieLens dataset.
2. Preprocess user, movie, and rating information.
3. Divide the dataset into training, validation, and testing sets.
4. Implement baseline recommendation models.
5. Train the biased matrix factorization model.
6. Tune hyperparameters using validation data.
7. Evaluate the models using test data.
8. Compare results across multiple random splits.
9. Generate performance comparison graphs.

### 5.1 Biased Matrix Factorization

The predicted rating is calculated using:

    r_hat(u,i) = μ + b_u + b_i + q_i^T p_u

Where:

- μ = Global average rating.
- b_u = User bias.
- b_i = Item (movie) bias.
- p_u = Latent factor vector of the user.
- q_i = Latent factor vector of the movie.

### 5.2 Optimization

The model uses Stochastic Gradient Descent (SGD) with L2 regularization to learn user and movie latent factors and bias values.

## 6. Algorithms Implemented

The following recommendation methods are included:

1. Global Mean Baseline
2. Item Mean Baseline
3. Bias Only Model
4. Item-Based Collaborative Filtering
5. Biased Matrix Factorization

## 7. Project Structure

    MF_Recommender_Project/
    │
    ├── dataset/
    │   └── ml-100k/
    │       └── u.data
    │
    ├── results/
    │
    ├── config.py
    ├── data_loader.py
    ├── data_split.py
    ├── metrics.py
    ├── baselines.py
    ├── item_based.py
    ├── matrix_factorization.py
    ├── tuning.py
    ├── visualization.py
    ├── experiment.py
    ├── main.py
    │
    ├── requirements.txt
    └── README.md

## 8. Technologies Used

- Python 3.11
- NumPy
- Pandas
- Matplotlib
- Conda Environment

## 9. Installation and Setup

### Step 1: Clone or download the project

Open the project directory in your terminal.

### Step 2: Create a Conda environment

    conda create -n matrix_factorization python=3.11 -y

### Step 3: Activate the environment

    conda activate matrix_factorization

### Step 4: Install dependencies

    pip install -r requirements.txt

### Step 5: Run the project

    python main.py

## 10. Experimental Configuration

The model is evaluated using three random splits:

    SPLIT_SEEDS = [42, 52, 62]

Hyperparameter tuning considers:

- Latent factors: 10, 20, 30, 50
- Regularization: 0.01, 0.05, 0.10
- Learning rate: 0.005
- Training epochs: 25

The best hyperparameter combination is selected using validation performance.

## 11. Evaluation Metrics

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted ratings.

### Root Mean Square Error (RMSE)

Measures prediction error while penalizing larger errors more heavily.

### Normalized Discounted Cumulative Gain (NDCG@10)

Evaluates the ranking quality of recommended items.

## 12. Results

The project generates performance comparisons for the implemented recommendation models.

Results include:

- MAE comparison
- RMSE comparison
- NDCG@10 comparison
- Hyperparameter tuning results
- Training loss visualization
- Average performance across random splits

Generated result files and graphs are stored in the `results/` directory.

Final experimental results should be added here after all three splits have completed.

## 13. Future Scope

- Incorporate implicit user feedback.
- Explore temporal dynamics in user preferences.
- Improve recommendations for new users and movies.
- Experiment with additional optimization techniques.
- Compare performance with other recommendation algorithms.

## 14. References

Koren, Y., Bell, R., & Volinsky, C. (2009).

"Matrix Factorization Techniques for Recommender Systems."

IEEE Computer, 42(8), 30–37.

https://doi.org/10.1109/MC.2009.263
