# README – PrivMed-Caps Implementation Guide

## 1. Project Title

PrivMed-Caps: A Hierarchical Federated Capsule–CNN Architecture for Privacy-Guaranteed Multimodal Medical Knowledge Retrieval and Cross-Disease Brain Disorder Diagnostics

---

## 2. Overview

This supplementary file provides complete technical instructions for executing the PrivMed-Caps framework using the single consolidated implementation file provided in Supplementary File S1. The purpose of this document is to ensure full reproducibility, transparency, and structured deployment guidance consistent with Scopus/SCI journal standards.

The PrivMed-Caps framework integrates structured 3D Capsule–CNN encoding, multimodal harmonization, privacy-calibrated federated optimization, and hierarchical knowledge retrieval within a unified architecture. The implementation supports centralized and federated execution modes for experimental validation.

---

## 3. System Requirements

### Operating System

Ubuntu 22.04 LTS or Windows 11 with WSL2

### Programming Environment

Python 3.10

### Required Libraries

* torch 2.1
* numpy 1.26
* scikit-learn 1.3
* monai 1.2
* matplotlib 3.8
* pandas 2.1

Install dependencies using:

```
pip install torch numpy scikit-learn monai matplotlib pandas
```

CUDA 12.1 is recommended for GPU acceleration.

---

## 4. File Structure

Only one executable file is required:

```
privmed_caps_single_file.py
```

All model components, training logic, privacy calibration, federated simulation, and evaluation procedures are embedded within this file.

No external configuration files are required.

---

## 5. Execution Instructions

### 5.1 Centralized Training Mode

To execute centralized training:

```
python privmed_caps_single_file.py
```

The script automatically initializes model parameters, generates synthetic structured data for reproducibility testing, performs training, and prints final classification accuracy.

---

### 5.2 Federated Simulation Mode

The federated workflow is embedded in the script and runs automatically when executed. It simulates:

* Five institutional clients
* Local training
* Differential privacy noise injection
* Secure aggregation
* Global parameter update

Federated training progress is printed as:

```
Federated Round 1 completed.
Federated Round 2 completed.
...
```

---

## 6. Model Architecture Summary

The architecture consists of the following integrated modules:

### Capsule–CNN Encoder

* 3D convolutional feature extraction
* Primary capsule formation
* Dynamic routing refinement
* Structured embedding generation

### Multimodal Harmonization Layer

* Projection of imaging embeddings
* Clinical vector alignment
* Genomic feature projection
* Weighted latent fusion

### Federated Aggregation Engine

* Local gradient computation
* Privacy noise injection
* Secure averaging
* Global parameter redistribution

### Diagnostic and Retrieval Head

* Dense refinement layers
* Softmax classification
* Semantic similarity computation

---

## 7. Hyperparameters

| Parameter          | Value  |
| ------------------ | ------ |
| Learning Rate      | 0.0005 |
| Batch Size         | 4      |
| Routing Iterations | 3      |
| Clients            | 5      |
| Privacy Budget     | 1.8    |
| Local Epochs       | 1      |
| Random Seed        | 42     |

All values are embedded in the script header and can be modified manually if required.

---

## 8. Output

Upon completion, the script outputs:

* Federated round completion logs
* Final classification accuracy

The trained model can be saved by adding:

```
torch.save(model.state_dict(), "privmed_caps_model.pth")
```

to the end of the script.

---

## 9. Reproducibility Guidance

To replicate the results reported in the manuscript:

1. Replace synthetic dataset generation with real MRI, clinical, and genomic data.
2. Preserve modality dimensions.
3. Maintain federated partitioning across institutions.
4. Apply identical preprocessing steps described in Supplementary File S2.
5. Keep privacy budget and routing iterations consistent.

Random seed control ensures deterministic behavior across runs.

---

## 10. Privacy and Security Implementation

The model applies calibrated Gaussian noise scaled by the defined privacy budget before federated aggregation. Noise injection is applied directly to model parameters after local updates. No raw data are transmitted between simulated clients.

For real-world deployment, integration with secure aggregation frameworks such as secure multi-party computation libraries is recommended.

---

## 11. Known Limitations

* Synthetic dataset used in example script for demonstration purposes
* Federated communication simulated within a single process
* Encryption layer represented abstractly

For production deployment, real distributed networking infrastructure must be implemented.

---

## 12. Contact and Support

For implementation clarification or replication inquiries, contact the corresponding author listed in the manuscript.

---

## 13. Submission Compliance Statement

This README document provides complete implementation guidance, environment specification, hyperparameter disclosure, execution instructions, and reproducibility notes. It ensures transparency and replicability consistent with Scopus Q1 journal requirements. No undocumented components or hidden dependencies exist outside the provided single code file.
