#OMA-NN-BiGRU-Attention

Hybrid Deep Learning Model for Construction Cost and Schedule Prediction using OMA, BiGRU, and Attention mechanism.


#Overview

This project presents an extended implementation of the OMA-NN-BiGRU model for predicting construction cost and schedule. The model integrates a temporal attention mechanism with BiGRU to improve prediction performance by focusing on important sequential features.


#Model Architecture

The proposed hybrid model consists of:
* Neural Network (NN) branch for time-independent (static) features
* Bidirectional GRU (BiGRU) layers for time-dependent (sequential) features
* Attention mechanism to capture important temporal information
* Feature fusion using concatenation
* Final prediction using a sigmoid activation layer

 
#Optimization Strategy

The model is optimized using a two-stage Optical Microscope Algorithm (OMA):
Stage 1: Hyperparameter optimization (neurons, GRU units, dropout, learning rate, attention dimension)
Stage 2:Output layer weight optimization using extracted features


#Experiments

Cost Prediction
Run:

```
python Cost_main.py
```

Schedule Prediction

Run:

```
python schedule_main.py
```

 
#Installation

Install required libraries:

```
pip install -r requirements.txt
```


#Dataset

The datasets used in this project are not publicly available. They can be provided upon request.


#Acknowledgement

This implementation is adapted from the original OMA-NN-BiGRU model proposed by Cheng et al. The work extends the base framework by incorporating an attention mechanism and improving the optimization process using a two-stage OMA strategy.


#Reference

Cheng, M.-Y., Vu, Q.-T., & Gosal, F. E. (2025).
Hybrid deep learning model for accurate cost and schedule estimation in construction projects using sequential and non-sequential data.
