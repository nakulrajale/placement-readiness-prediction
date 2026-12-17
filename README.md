# AI-Based Student Placement Readiness and Skill-Gap Prediction

Predicts whether a student is **Not Ready**, **Almost Ready** or **Ready** for
placements, and shows which skills to improve first.

**Status:** In development

## Features
- Uses academics, technical skills, certifications, projects, aptitude and preparation
- Compares an ANN and a DNN with a logistic regression baseline
- Ranks individual skill gaps and suggests actions
- Streamlit web app and command-line tool

## Tech stack
Python, Pandas, NumPy, Scikit-learn (MLPClassifier for ANN/DNN), Matplotlib, Streamlit

## Run it
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data_generator
python -m src.train
streamlit run app.py
```
Other commands: `python -m src.predict sample_student.json` and `python -m pytest`

## Results (1,000 held-out records)
| Model | CV macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|
| Logistic Regression (baseline) | 0.908 | 91.4% | 0.915 |
| ANN, 1 hidden layer (used in app) | 0.903 | 89.2% | 0.892 |
| DNN, 3 hidden layers | 0.898 | 91.1% | 0.912 |

The neural network used in the app is chosen by cross-validation on training data.
The simple baseline performs as well or better, which is expected because the
synthetic labels come from a mostly linear rule. Exact numbers may differ
slightly across library versions.

![Confusion matrix](reports/confusion_matrix.png)
![Feature importance](reports/feature_importance.png)

## Limitations
- **The data is synthetic.** Labels come from a rule written in
  `src/data_generator.py`, so the scores show that the models learned that rule,
  not that they predict real placements.
- Skill-gap impact describes model behaviour and does not prove cause and effect.
- Real use would need consented, anonymised college data and a fairness review.

## Future work
- Train on real placement records
- Role-specific benchmarks (developer, data analyst, tester)
- Track a student's progress over time

## Structure
```
app.py                  web interface
src/config.py           features and settings
src/data_generator.py   synthetic data
src/preprocessing.py    loading, validation, splitting
src/train.py            training and evaluation
src/skill_gap.py        prediction and gap analysis
src/predict.py          command line
tests/test_project.py   tests
```
