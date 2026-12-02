# Unsupervised Anomaly Detection on UR3 CobotOps

This repository contains the official implementation and evaluation scripts for the paper: **"Comparative Analysis of Classical Methods of Unsupervised Anomaly Detection on Telemetry of An Industrial Robotic Manipulator"**.

The study provides a rigorous benchmark of three classical unsupervised anomaly detection algorithms — **Isolation Forest**, **One-Class Support Vector Machine (OC-SVM)**, and **Local Outlier Factor (LOF)** — on the public UR3 CobotOps dataset.

## Key Methodology and Implementation Details

To simulate real-world industrial deployment and prevent data leakage, the following strict protocols are implemented in the code:

*   **Chronological 60/20/20 Split:** The dataset is divided strictly by time into train (60%), validation (20%), and test (20%) sets. 
*   **Validation-Based Hyperparameter Selection:** Hyperparameters and alert thresholds are selected *exclusively* on the validation set (maximizing Average Precision for the "Protective Stop" event). The test set is kept completely untouched until final evaluation.
*   **Buffer Zone:** Training and validation sets exclude a buffer zone (K=2) around any active or unknown events to prevent information leakage.
*   **Missing Labels Handling:** Unknown labels (`NaN` in the raw dataset) are preserved and explicitly filtered out before metric calculation. They are **not** treated as negative (normal) class. (See `known_labels()` function).
*   **LOF Configuration (`novelty=True`):** The LOF algorithm runs in novelty detection mode. This means test points are evaluated against the fixed training set, completely eliminating the "self-neighborhood" bias where a point is considered its own neighbor during scoring.
*   **Threshold Calibration:** The anomaly alert threshold is set as the 95th percentile of anomaly scores on known-normal validation data.

## Repository Structure

*   `main.py` — The main script to run the entire pipeline (data loading, training, validation, testing, and figure generation).
*   `requirements.txt` — Python dependencies.
*   `figures/` — Output directory for generated PR curves and metric bar charts.
*   `results/` — Output directory for CSV files containing validation and test metrics.

## Requirements and Installation

1. Clone this repository:
```bash
git clone https://github.com/sabridge-nauka/ur3-cobotops-anomaly-detection.git
cd ur3-cobotops-anomaly-detection
```
2. Install dependencies:
```bash
pip install -r requirements.txt
```
3. Prepare the data:
Download the dataset_02052023.xlsx file from the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/1086/ur3+cobotops.
Create a folder named data in the root of the project and place the downloaded file inside it:
```bash
ur3-cobotops-anomaly-detection/
├── data/
│   └── dataset_02052023.xlsx
├── main.py
└── requirements.txt
```
4. Run the code
```bash
python main.py
```
The script will print the selected configurations and final test metrics to the console, and save the generated plots to the figures/ folder.
