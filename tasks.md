TASK ID: ML-001
Job title: Junior ML Engineer, Forecasting Platform Team
Priority: High (onboarding diagnostic, and it blocks your next assignment)

Business context

Our logistics platform predicts delivery duration for each parcel. The current model is a black-box dependency from a vendor, and we are replacing it. Before anyone trusts you with a neural network, I need to know you understand what happens underneath one. The first model is deliberately simple: a linear regressor. You will build it from primitives, not from nn.Linear and optim.SGD.

Problem statement

Given tabular features of a delivery, predict its duration in minutes. You will generate synthetic data with a known ground truth, so you can verify your implementation against reality.

Data generator (you write it, seeded):

n = 5000 samples, d = 8 features drawn from a standard normal
True weights w* and bias b* of your choosing (non-trivial, mixed signs)
Target: y = X @ w* + b* + noise, noise ~ N(0, σ²)
Split: 70% train / 15% validation / 15% test