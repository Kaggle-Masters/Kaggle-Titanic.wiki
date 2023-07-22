
***

**XGBoost** is an optimized distributed **gradient boosting** library designed to be highly efficient, flexible and portable. It implements machine learning algorithms under the [Gradient Boosting](https://en.wikipedia.org/wiki/Gradient_boosting) framework. 

XGBoost provides a parallel tree boosting (also known as GBDT, GBM) that solve many data science problems in a fast and accurate way.

Note: User shall have a knowledge of how trees based models work as well as what gradient boosting does.

***
# XGBOOST (Extreme Gradient Boosting)

XGBoost (eXtreme Gradient Boosting) is an open source machine learning algorithm developed by [Tianqi Chen's paper](https://arxiv.org/abs/1603.02754) as part of the Distributed (Deep) Machine Learning Community (DMLC) group. It became popular after winning Kaggle [Higgs Machine Learning Challenge](https://www.kaggle.com/c/higgs-boson).

## [Model Description](https://xgboost.readthedocs.io/en/stable/tutorials/model.html):
XGBoost is used for supervised learning problems, where we use the training data (with multiple features) to predict a target variable. Before learning about trees specifically, let's review the basic elements of supervised learning.

### Models and Parameters:

In a supervised learning, model refers to the mathematical structure of predicting yi with inputs xi. 

Common example is a linear model where prediction, yi, is made a linear combination of weighted input features, xi. 

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/de057c78-f757-4ad0-a27f-298034fbd28c)

The parameters are the undetermined part that we need to learn from data. In linear regression problems, the parameters are the coefficients,_θ_.

### Objective Function: Training Loss + Regularization

The task of training the model amounts to finding the best parameters θ that best fit the training data xi and labels yi.

In order to train the model, we need to define the **objective function** to measure how well the model fit the training data.

A salient characteristic of objective functions is that they consist of two parts: **Training Loss** and **Regularization Term**.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/34ab4b7b-48dc-41db-9a61-04f93680ef79)

The **training loss** measures how predictive our model is with respect to the training data. 

A common choice for training loss function L(θ) is the _mean squared error _

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/bf576842-0164-473d-9c26-fa13e1c7539d)

or _logistic loss_ to be used for logistic regression.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/c416e823-f30c-42e3-b8ec-efa5966f774f)

The regularization term controls the complexity of the model, which helps us to avoid overfitting. In other words, it adjusts **bias-variance tradeoff**.

## Decision Tree Ensemble:

Let's first learn about the model cohice of XGBoost :**decision tree ensembles***. 

Tree ensemble models consists of a set of classification and regression trees (CART).

Below is simple example of CART that classifies whether someone will like a hypothetical computer game X.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/8c0afab0-da48-43ea-a078-cd60a466a9a9)

(A divorced woman with two kids living with her parents.)

We classify the members of a family into different leaves, and assign them the score on the corresponding leaf.

A CART is different from decision trees, in which the leaf only contains decision values. In CART, a real score is associated with each of the leaves, which gives us richer interpretations that go beyond classification. 

This also allows for a principled, unified approach to optimization.

Usually, a single tree is not strong enough to be used in practice. What is actually used is the ensemble model, which sums the prediction of multiple trees together.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/73a438ac-f334-486f-b681-c99834d06edb)

The prediction scores of each individual tree are summed up to get the final score. 

If you look at the example, the two trees try to complement each other. Mathematically;

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/7f815b76-2de7-48ed-959a-2e80121b70a8)

where K is the number of trees, fk is a fucntion in the functional space of F, and F is the set of all possible CARTS.

The objective function to be optimized is

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/e16d6e3b-d8b2-4de4-b74c-48c94a36716e)

where w(fk) is the complexity of the tree fk.

Note: Random forest and boosted trees are using the same model. The difference arises from how we train them. This means that, if you write a predictive service for tree ensembles, you only need to write one and it should work for both random forests and gradient boosted trees.


## Parameters:






