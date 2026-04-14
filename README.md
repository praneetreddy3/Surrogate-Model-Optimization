# Surrogate-Model-Optimization

**Machine Learning Surrogate Model for Satellite Magnetorquer Optimization**

## Overview

This project develops a **surrogate machine learning model** that replaces computationally expensive Gurobi optimization solvers for satellite attitude control. The system first generates training data by solving 2,000 quadratic optimization problems using Gurobi, then trains a Random Forest regressor to approximate the solver's optimal solutions in real-time.

**Problem Domain:** Satellite attitude control via magnetorquer optimization
**Optimization Solver:** Gurobi (Quadratic Programming)
**ML Model:** Random Forest Regressor (R² = 0.97+)
**Dataset:** 2,000 synthetically generated optimization instances

## Problem Statement

Satellites use **magnetorquers** to control their orientation by generating magnetic moments that interact with Earth's geomagnetic field. Given a desired torque vector, the optimization problem finds the minimum-power magnetic moment vector that produces the required torque.

The relationship is governed by the cross product: **τ = m × b**, where τ is the desired torque, m is the magnetic moment (control variable), and b is the geomagnetic field vector.

### Optimization Formulation

```
Minimize:    mx² + my² + mz²        (minimize power consumption)

Subject to:  τx = bz·my - by·mz     (torque constraint x)
             τy = bx·mz - bz·mx     (torque constraint y)
             τz = by·mx - bx·my     (torque constraint z)
             -M ≤ mx, my, mz ≤ M    (magnetorquer saturation bounds)
```

**Input Variables (7 features):**
- Torque components: τx, τy, τz (range: ±3.5×10⁻⁵)
- Geomagnetic field: bx, by, bz (range: ±2.5×10⁻⁵)
- Maximum magnetic moment bound: M (range: 0.8–1.2)

**Output Variables (3 targets):**
- Optimal magnetic moment: mx*, my*, mz*

## System Architecture

```
[Data Generation Pipeline]
    |
    ├── Randomly generate τ, b, M within specified ranges
    ├── Ensure τ ⊥ b (perpendicularity constraint for feasibility)
    ├── Solve QP using Gurobi optimizer
    ├── Store feasible solutions: (τ, b, M) → (mx*, my*, mz*)
    └── Repeat 2,000 times
    |
[ML Training Pipeline]
    |
    ├── Load generated dataset (7 inputs → 3 outputs)
    ├── StandardScaler normalization
    ├── Train/Test split (80/20)
    ├── Random Forest Regressor (500 trees, max_depth=20)
    ├── GridSearchCV hyperparameter tuning
    └── Evaluate: MSE, MAE, R² Score
    |
[Real-time Inference]
    |
    └── RF model predicts optimal m* in milliseconds
        (vs. seconds per Gurobi solve)
```

## Results

### Random Forest Performance

```
Model:              Random Forest Regressor
Trees:              500
Max Depth:          20
R² Score:           ~0.97
Mean Squared Error: ~1.2e-12
Mean Absolute Error: ~8.5e-07
```

### Hyperparameter Tuning (GridSearchCV)

```
Best Parameters:    n_estimators=500, max_depth=20
Cross-Validation:   5-fold CV
Scoring:            Negative MSE
```

The surrogate model achieves near-perfect approximation of the Gurobi solver while providing orders-of-magnitude speedup for real-time satellite control applications.

## Technical Implementation

### Data Generation (Gurobi_Optimization.py)

The data generation script creates feasible optimization instances by randomly sampling torque vectors, geomagnetic fields, and magnetorquer bounds. It ensures feasibility by constructing torque as the cross product of the magnetic field with a random vector, guaranteeing the perpendicularity condition.

### ML Model (RandomForest_Model.py)

The training pipeline loads the generated dataset, normalizes features using StandardScaler, trains a Random Forest regressor with 500 estimators, and validates using GridSearchCV. An SVR (Support Vector Regression) model is also explored as a comparison baseline.

## Prerequisites

- Python 3.7+
- Gurobi Optimizer (academic license available free)
- scikit-learn, NumPy, Pandas, Matplotlib

## Installation

```bash
pip install -r src/requirements.txt
```

**Note:** Gurobi requires a separate license. Academic licenses are available at [gurobi.com](https://www.gurobi.com/academia/academic-program-and-licenses/).

## Usage

### Step 1: Generate Training Data

```bash
python src/Gurobi_Optimization.py
```

This generates 2,000 optimization instances and saves them to `data/Created_DataSet.csv`.

### Step 2: Train the Surrogate Model

```bash
python src/RandomForest_Model.py
```

This trains the Random Forest model and outputs evaluation metrics.

## Repository Structure

```
Surrogate-Model-Optimization/
├── README.md
├── .gitignore
├── src/
│   ├── Gurobi_Optimization.py    # Data generation via Gurobi solver
│   ├── RandomForest_Model.py     # ML surrogate model training
│   └── requirements.txt          # Python dependencies
└── data/
    └── README.md                 # Data documentation
```

## Key Insights

**Why Random Forest?** The relationship between inputs (τ, b, M) and optimal outputs (m*) is highly nonlinear due to the cross-product constraint. Random Forest handles this nonlinearity well with minimal feature engineering, and the relatively small dataset (~2,000 samples with 7 features) is well-suited to ensemble tree methods.

**Practical Impact:** In operational satellite systems, the optimization solver must run onboard in real-time. Replacing Gurobi with a trained RF model reduces inference time from seconds to milliseconds, enabling faster attitude control loops.

## Limitations & Future Work

**Current Limitations:**
- Dataset limited to 2,000 samples (expandable)
- Single optimization formulation (minimum power only)
- No uncertainty quantification on predictions

**Future Improvements:**
- Neural network surrogate for higher-dimensional problems
- Active learning to efficiently sample the input space
- Uncertainty-aware predictions using Bayesian methods
- Multi-objective optimization (power + accuracy tradeoffs)

## Author

**Praneet Chinthala**
- B.Tech. Electronics and Computer Engineering, Mahindra University
- Email: praneetreddy66@gmail.com
- GitHub: [@praneetreddy3](https://github.com/praneetreddy3)

## License

This project is for educational purposes.

---

**Last Updated:** April 2026
