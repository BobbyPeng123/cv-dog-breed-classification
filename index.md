# A Dog Breed Recognition System
**CS 566 Final Project**

Xuechen Jin, Zhibin Shen, Zhuoran Peng, Xiangyi Peng

## Contents
- [Problem Statement](#problem-statement)
- [Motivation](#motivation)
- [Datasets](#datasets)
- [Approach](#approach)
- [Implementation](#implementation)
- [Results](#results)
- [Problems Encountered](#problems-encountered)
- [Lessons Learned and Future Work](#lessons-learned-and-future-work)

## Problem Statement
The goal of this project is to build a dog breed recognition system. Given a photo of a dog, the system estimates the most likely breed or combination of breeds based on its appearance. The system is designed to help animal shelters better understand a dog's possible breed, so they can provide adopters with more accurate expectations and adoption recommendations. 

There are three main challenges in building this system:
1. Some dog breeds have very similar physical characteristics. For example, Siberian Huskies and Alaskan Malamutes can be difficult to tell apart.
2. Even dogs of the same breed can look quite different depending on their pose, lighting, and background.
3. For mixed-breed dogs, one breed's characteristics can be much more noticeable than the others, making the less dominant breed harder to identify.

## Motivation
The reason we wanted to conduct this research is may mixed-breed dogs in shelters can give adopters the wrong expectation based on their appearance. As a result, some dogs may be returned to shelters when adopters realize that their actual behavior and needs do not match their expectations. For example, a dog may look like a Labrador, but actually have a large proportion of Husky in its genetic. An adopter might expect a calm and loyal companion, while the dog may actually be very energetic and require much more time and effort to take care of. 

We hope that by making more accurate predictions of mixed-breed dogs, our system can help shelters set more realistic expectations and provide better care recommendations to adopters, and eventually reducing the chances of dogs being return to shelters.

## Datasets
Our dataset is divided into two categories: purebred dogs and mixed-breed dogs.

**Purebred dogs**: We used a public Stanford Dogs dataset for training. Each image has only one breed label. For the purebred baseline model, we used 1,206 training images, 259 validation images, and 258 test images. For fine-tuning the VLM adapter, we used approximately 1,900 images. 

**Mixed-Breed dogs**: We used an external mixed-breed dog dataset containing 399 images across 20 crossbreed types made up of 24 parent breeds. Each image is labeled with two parent breeds.

## Problems Encountered

## Lessons Learned and Future Work
**Lessons we learned:**

- Pretrained features improve classification performance significantly.
- Single-label classification is not suitable for mixed-breed dogs. Softmax tends to assign most of the probability to the dominant parent breed, making it difficult for the second parent breed to appear in the top predictions.

**Future work:**

- Evaluate the system on a larger database with DNA-verified breed labels would be helpful.
- Observe and understand how shelter staff and adopters handle uncertain prediction results. 





