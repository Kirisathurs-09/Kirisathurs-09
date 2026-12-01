<div align="center">

# Kirisathurs

### AI & Computer Vision Engineer

Machine learning, computer vision, AI automation, LLM integration, LLMOps, and embodied AI.

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/Kirisathurs-09/Sale-Prediction-from-Existing-customer---Logistic-Regression) [![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://github.com/Kirisathurs-09/BreastCancerDetection_VariousMLAlgorithm) [![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)](https://github.com/Kirisathurs-09/Car-Price-Prediction-using-RANDOM-FOREST) [![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)](https://github.com/Kirisathurs-09/Sale-Prediction-from-Existing-customer---Logistic-Regression) [![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=flat-square&logo=matplotlib&logoColor=white)](https://github.com/Kirisathurs-09/BreastCancerDetection_VariousMLAlgorithm) [![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://github.com/Kirisathurs-09/BreastCancerDetection_VariousMLAlgorithm)

</div>

I train supervised models in Python, keep the split and the metric next to the code, and publish the limit of what a stranger can rerun. The three experiments below are that public record. Computer vision systems, API products, local LLM infrastructure, and robotics are the engineering direction for 2027. A public repository for those areas is still in progress.

## Technical skills

Badges above match libraries imported by the public projects. The status column is the rule for everything else.

| Area | Technology | Status |
| --- | --- | --- |
| AI & ML | Python, scikit-learn, pandas, NumPy, Matplotlib, Jupyter | Used in the public projects |
| AI & ML | Logistic regression, random forests, LDA, k-NN, decision trees, naive Bayes, SVM | Trained in the public notebooks and script |
| AI & ML | Train/test split, scaling, stratified k-fold, confusion matrix, accuracy, R² | Present in the public code |
| AI & ML | PyTorch and deep learning training | Development target. No public project yet |
| Computer Vision | Pillow: open, resize, rotate, flip, mirror, grayscale, invert | Four scripts in [Image_P](https://github.com/Kirisathurs-09/Image_P) |
| Computer Vision | OpenCV, object detection, image classification, image retrieval, vision inference | Development target. No public project yet |
| AI Integration | FastAPI, REST services, PostgreSQL, Docker, deployed model APIs | Development target. No public project yet |
| AI Integration | Linux | Current development machine |
| AI Infrastructure | Local LLMs, GPU inference, model serving, monitoring | Development target. No public project yet |
| Embodied AI | Robot perception, ROS 2, navigation, simulation | Development target. No public project yet |

Model evaluation in the public work is classical validation on tabular data. Production monitoring, reliability test suites, and LLM evaluation are part of the learning list below.

## Featured projects

These three repositories are the canonical public machine learning work. The same notebooks also sit in other repositories on this account. None of the three publishes a license file.

| Project | Method | Saved measurement | Rerun from a clean checkout |
| --- | --- | --- | --- |
| [Sales prediction](https://github.com/Kirisathurs-09/Sale-Prediction-from-Existing-customer---Logistic-Regression) | Logistic regression | Computed when the script runs. No score is stored | CSV is in the repo. A Windows path stops the script first |
| [Diagnostic classification](https://github.com/Kirisathurs-09/BreastCancerDetection_VariousMLAlgorithm) | Six classifiers, 10-fold stratified CV | CV means stored in the notebook | `data.csv` is not in the repo |
| [Car price regression](https://github.com/Kirisathurs-09/Car-Price-Prediction-using-RANDOM-FOREST) | Random forest regressor | Stored print `R2Score 90.13073478747098` | `dataset.csv` is not in the repo |

### Sales prediction

**Problem.** Classify whether a customer represented by age and salary has purchase status 1 or 0.

**What is in the repository.** `logistic_regression_sales.py` and `DigitalAd_dataset.csv` (400 data rows, columns `Age`, `Salary`, `Status`).

**Method.** Features are the first two columns. The split is 75/25 with `random_state=0`. `StandardScaler` is fit on the training split. The model is `LogisticRegression(random_state=0)`. The script then asks for a new age and salary, prints the class, and prints a confusion matrix and an accuracy percentage.

**Result.** The repository does not store a confusion matrix or an accuracy number. This profile does not quote one.

**Limits.** The script reads a Windows absolute path before the relative CSV path. On a machine without that path, execution stops before training. There is no `requirements.txt`, test suite, or README in the repository.

### Diagnostic classification

**Problem.** Classify a diagnostic label from numeric features.

**What is in the repository.** `BreastCancerDetection_VariousMLAlgorithm.ipynb` and a second teaching notebook, `Day_10_BreastCancerDetection_VariousMLAlgorithm.ipynb`. The CSV is not committed. The saved notebook output shows a table of 569 rows and 33 columns, with `diagnosis` mapped from `B`/`M` to `0`/`1`, and features taken from columns 3 through 32.

**Method.** Split 75/25 with `random_state=0`, then scale using the training split. Models compared with `StratifiedKFold` (10 splits) and `cross_val_score` on the training portion: logistic regression, linear discriminant analysis, k-nearest neighbors, a decision tree, Gaussian naive Bayes, and an SVM (`gamma='auto'`).

**Saved training-fold means, accuracy.** These numbers are the printed notebook output. They are cross-validation means on the training portion, not a test-set score. The decision tree uses no `random_state`, so a fresh run can print a different tree score.

| Model | Mean accuracy |
| --- | --- |
| Logistic regression | 0.981285 |
| SVM | 0.979014 |
| k-NN | 0.964839 |
| LDA | 0.957863 |
| Gaussian naive Bayes | 0.941417 |
| Decision tree | 0.932004 |

The last cell fits the SVM on the training split and prints paired predictions. It does not print a test accuracy.

**Limits.** A clean checkout has no `data.csv`, no pinned dependencies, no README, and no separate test script. The notebook still contains an Open in Colab badge aimed at the username `kirisathurs1977`, which is not this account.

### Car price regression

**Problem.** Predict a numeric `price` from numeric vehicle fields.

**What is in the repository.** `Car_Price_Prediction_using_RANDOM_FOREST.ipynb`. The notebook reads `dataset.csv`, drops `car_ID`, keeps numeric columns, and uses `price` as the target. That CSV is not in the repository.

**Method.** All numeric features are scaled with `sklearn.preprocessing.scale` before the split. The split is 80/20 with `random_state=0`. The model is `RandomForestRegressor()` with library defaults, including an unset `random_state`.

**Saved result.** The notebook output prints `R2Score 90.13073478747098`. That is one saved run of an unseeded forest. It is not a figure reproduced for this profile.

**Limits.** `dataset.csv` is absent, so the notebook cannot be rerun from GitHub alone. Scaling before the split fits the scaler on the full table, including rows that later become the test set. There is no README, dependency pin, or license.

### Image scripts

[Image_P](https://github.com/Kirisathurs-09/Image_P) is early image practice with Pillow: open, resize, rotate, flip, mirror, grayscale, and invert. Each script opens a hardcoded local image path. The image is not in the repository, and the scripts do not train a model.

## Service lines for 2027

The public evidence above is what a client can inspect today. The service names are the practice I am building toward international project work.

### AI and computer vision development

Inspectable today: tabular classification, tabular regression, preprocessing, cross-validation, and small Pillow transforms.

Still to publish: object detection, image classification from pixels, image retrieval, and a documented vision inference example.

### AI automation and API integration

Inspectable today: Python training scripts and notebooks.

Still to publish: a FastAPI or other HTTP service, a workflow automation example, an LLM application, and an MCP server.

### AI infrastructure and LLMOps

Inspectable today: held-out splits, scaling, stratified cross-validation, a confusion matrix in code, and one stored R² print.

Still to publish: local LLM deployment, GPU inference, a Dockerized model service, monitoring, and a reliability test.

Development path for this work: AI integration, then AI evaluation, then LLMOps.

## Current learning

These items are developing specializations. This account does not yet contain a finished public project for them.

- Model Context Protocol (MCP)
- AI agents
- AI evaluation and reliability engineering
- LLMOps and production AI systems

## Contact

GitHub: [https://github.com/Kirisathurs-09](https://github.com/Kirisathurs-09)

Earlier public repositories on this account include C and C++ exercises and electronics sketches. This profile is the AI engineering record.

## Portfolio rules

- Linked projects are public repositories under `Kirisathurs-09`.
- Quoted scores are copied from saved notebook output.
- Unpublished work stays off this page.
- No license file is published in the featured repositories. Ask before reusing the code.
