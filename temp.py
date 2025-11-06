import numpy as np
x = np.array([[1, 1], [1, 2], [2, 2], [2, 3]])
y = np.dot(x, np.array([1, 2])) + 3
from sklearn import linear_model
from scipy.stats import linregress

lm = linear_model.LinearRegression()
lm.fit(x, y)

print(lm.intercept_)

print(lm.coef_)

print(lm.score(x, y))

