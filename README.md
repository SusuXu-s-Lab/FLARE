# FLARE: Facilitating LLM for Advanced Reasoning on Wildfire Evacuation Decision Prediction (Paper coming soon.)

This is the repo for the BLIPPED project, which proposes **an LLM-based framework incorporating psycholxogical knowledge into the post-wildfire social survey to evaluate the evacuation decision of each individual.** 


## News
- [2025/01] We initialized the BLIPPED repo.

## Contents
- [Overview](#overview)
- [Install](#install)
- [Run Code](#run-code)
- [ToDo](#todo)
- [Citation](#citation)

## Overview
Wildfires increasingly threaten natural ecosystems and human communities worldwide, creating a demand for better predictive models of evacuation decisions. We introduce \emph{BLIPPED}, a framework that fuses Large Language Models (LLMs) with psychological insights to address the shortcomings of existing methods. By refining the Protective Action Decision Model (PADM), BLIPPED systematically standardizes threat and risk variables from diverse surveys and employs Chain-of-Thought (CoT) templates to streamline LLM inference. A memory-based Reinforcement Learning (RL) module further improves accuracy by incorporating context from past errors. Experiments on three post-wildfire surveys show a significant accuracy gain over baseline methods and demonstrate robust generalizability.

<p align="center" width="50%">
<a ><img src="figure/overview.png" alt="overview" style="width: 50%; min-width: 300px; display: block; margin: auto;"></a>
</p>

## Install

1. Install the dependencies
```bash
pip install -r requirements.txt
```

## Run Code

### base version
```bash
python code/BLIPPED.py 
```
### w/o classifier version
```bash
python code/BLIPPED_w_o_classifier.py 
```
### w/o RL module version
```bash
python code/BLIPPED_w_o_reflection.py 
```


## ToDo
- [x] Initialize the repo.
- [ ] Release paper on Arxiv.

## Citation

Please consider citing our papers if you think our codes, data, or models are useful. Thank you! <br>



```



