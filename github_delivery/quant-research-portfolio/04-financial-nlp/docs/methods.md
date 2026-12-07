# Methods: NLP sentiment

The offline baseline learns TF-IDF vocabulary/weights and logistic regression from the chronological training partition. For three classes, score = P(positive|text) − P(negative|text), lying in [−1,1]. Class probabilities here are not calibrated market probabilities. Classification metrics are computed on the held-out toy texts, not used to select a model.

The optional transformer interface uses a local sequence-classification model with softmax over logits. A verified label map is mandatory. It is not a reproduction of prior BERT fine-tuning and has not been run here.

For decision t and previous decision t−1, average scores for releases whose available timestamp lies in (t−1,t]. Empty buckets remain missing rather than being interpreted as neutral. Publication and availability dates must both be accurate; for supervised training the labels must also be known at the training cutoff (assumed in this synthetic example). Downstream market alignment and predictive factor testing are not implemented.