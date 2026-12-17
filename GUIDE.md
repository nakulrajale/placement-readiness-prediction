# Step-by-step guide

## Step 1: Install the tools
Install Python 3.11 or newer (tick "Add Python to PATH" on Windows), VS Code and Git.

## Step 2: Open and set up
Unzip the project, open the folder in VS Code, open a terminal and run:

    python -m venv .venv
    .venv\Scripts\activate          (Mac/Linux: source .venv/bin/activate)
    pip install -r requirements.txt

## Step 3: Understand the code, in this order
1. **config.py** lists the 15 student attributes and their valid ranges.
2. **data_generator.py** creates 5,000 synthetic students. A hidden "ability"
   value makes skills correlated; a weighted score plus noise gives the label.
3. **preprocessing.py** validates data and makes a stratified 80/20 split.
4. **train.py** fills missing values, scales features, then trains logistic
   regression, an ANN (32 neurons) and a DNN (64-32-16). It uses 5-fold
   cross-validation, early stopping and macro F1.
5. **skill_gap.py** compares a student with the median "Ready" student, then
   raises one skill at a time to see how the Ready probability changes.
6. **app.py** is the web form.

## Step 4: Run it
    python -m src.data_generator
    python -m src.train
    python -m pytest
    streamlit run app.py
The app opens at http://localhost:8501

## Step 5: Upload to GitHub
1. Sign in at github.com, click **New repository**, name it
   `placement-readiness-prediction`, choose Public, and do NOT add a README.
2. In the project folder run (replace YOUR-USERNAME):

        git init
        git add .
        git commit -m "Initial version of placement readiness predictor"
        git branch -M main
        git remote add origin https://github.com/YOUR-USERNAME/placement-readiness-prediction.git
        git push -u origin main

3. If Git asks who you are, run these, then commit again:

        git config --global user.name "Your Name"
        git config --global user.email "you@example.com"

4. When pushing, sign in through the browser window. A normal account password
   does not work; use browser sign-in or a personal access token.

## Step 6: Later changes
    git add .
    git commit -m "Describe what changed"
    git push

## Questions an interviewer may ask
- **ANN vs DNN?** A DNN is an ANN with several hidden layers.
- **Why scale features?** Neural networks train poorly when ranges differ widely.
- **Why macro F1?** It gives each of the three classes equal weight.
- **How do you prevent leakage?** Scaling is inside the pipeline and fitted on training data only.
- **How do you handle overfitting?** Early stopping, L2 regularisation and cross-validation.
- **Did deep learning beat the baseline?** No. Say so, and explain why (see README).
- **Is the data real?** No, it is synthetic. Always say this.
