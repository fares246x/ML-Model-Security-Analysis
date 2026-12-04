# Machine Learning Model Security Analysis (FGSM)

**Course:** Data Security and Privacy  
**Type:** Individual academic project  
**Tools:** Python, PyTorch, scikit-learn, NumPy, Matplotlib

## Overview
This project studies the vulnerability of a convolutional neural network (CNN) for handwritten-digit recognition to adversarial examples generated using the **Fast Gradient Sign Method (FGSM)**. It demonstrates how modest changes to input pixels can affect model predictions.

## Dataset and method
- **Dataset:** scikit-learn Digits — 1,797 grayscale 8×8 digit images (not MNIST).
- **Split:** Stratified 80% training / 20% testing (360 test images).
- **Model:** Small CNN trained with Adam for 25 epochs, learning rate 0.001.
- **Attack:** Untargeted, white-box FGSM at epsilon values 0.00, 0.05, 0.10, 0.15, 0.20, and 0.30.
- **Evaluation:** Classification accuracy and attack success on previously correct test predictions.

## Reported results

| FGSM epsilon | Test accuracy |
|---:|---:|
| 0.00 | 96.11% |
| 0.05 | 81.11% |
| 0.10 | 49.72% |
| 0.15 | 20.56% |
| 0.20 | 5.56% |
| 0.30 | 0.28% |

These are the experimental results reported in the accompanying course report; results may vary with the compute environment and library versions. **The FGSM experiment is an attack evaluation, not a claim that the model was improved against attacks.**

## How to reproduce

```bash
python -m pip install -r requirements.txt
python fgsm_digits_experiment.py
```

The script generates `results.json`, `accuracy_vs_epsilon.png`, `fgsm_examples.png`, and `model_weights.pth`. The trained weights are excluded from version control by `.gitignore`.

## Limitations
This is a teaching experiment with a small built-in digit dataset. FGSM is a single-step, white-box attack, so its results should not be generalized to stronger attack settings or production systems.

## Reference
Goodfellow, Shlens & Szegedy (2015), *Explaining and Harnessing Adversarial Examples*: https://arxiv.org/abs/1412.6572
