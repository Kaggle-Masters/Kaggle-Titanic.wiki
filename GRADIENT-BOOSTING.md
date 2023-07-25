
***
Gradient boosting is typically used with decision trees (especially CART trees) of fixed size as a base learners. Gradient boosting method improves the quality of fit of each base learner.

References:

StatQuest Gradient Boost Part 1 (of 4): Regression Main Ideas :  https://www.youtube.com/watch?v=3CC4N4z3GJc

 

Krish Naik's Gradient Boosting Intuition: https://www.youtube.com/watch?v=Nol1hVtLOSg

Krish Naik's Gradient Boosting Algorithm : https://www.youtube.com/watch?v=Oo9q6YtGzvc&t=19s

***
# StatQuest Gradient Boosting







# Krish Naik's Gradient Boosting

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/8878d319-1c5d-4bd8-bc6c-c393486b4df8)

## How Gradient Boosting Works by Example

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/5ac620e5-37e9-4d90-913e-e38c2714e562)

***First step in decision tree***: Construct a base model

To compute the base model which will give one output. 

This output will be the average of the all dependent feature. --> (50+70+80+100)/4 = 75

Remember whenever I give my training dataset the output will only be 75. This is ŷ.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/226f64a7-ede0-4d1d-aa77-928e25401658)

**Second step in decision tree:**

To compute the pseudo residuals (errors). 

Why do we call pseudo is because in order to compute errors we basically use a loss function. Based on the method we opt for, we will then compute the residual errors. 

In regression we have MSE or Root MSE, in classifications we have log loss, hinge loss etc.

In this example, we will assume that our loss function is simple and we will use (actual value – prediction value) 

[this is just a made up loss function. There is no such function. We are using to understand how the boosting is working]

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/24eea533-5d9c-4af8-a132-258d5dea7bc1)

***Third thing to do***: 

Construct decision tree sequentially after constructing base model.
In this decision tree the inputs will be experience and degree [xi] but the output values will be residual [R1]. {xi , R1} 

When we train decision tree with this data {xi}, decision tree will predict the output of residuals only. 

So if we past the independent feature once again, we will be having R2 feature.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/59201473-17d4-4848-b9cd-f62779b8b052)

We made up the R2 values, there was no calculation.

We still do not know how to compute salary. Now, suppose we pass particular experience and degree value to base model and decision tree. 

However, if we subtract r2 from ŷ, we will be making error of overfitting. We should have generalized model which has low variance and low bias. 

if we subtract R2 from ŷ, I will have low bias but high variance, because when I change into the train dataset Salary figures might give different results.

To prevent that there  needs to be a Learning Rate. LR is in between [0,1]

When we add that we will be adding a learning rate and R2 value. 

Lets say LR is 0,1

= ŷ + LR * (R2) -->  

75 +[0,1 * -23 ] --> 

75 – 2,3 = 72,7

Still there is a huge difference between 72,7 and 50K. So we require to pass this data to another decision tree.

So the generic formula is 

F(x) = h0(x) [base model] + L1* h1(x) + L2 * h2(x) + … + Ln * hn(x) 

-->

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/2a90c7cc-970f-41e1-88d1-2642b7690148)

We are adding sequential decision trees based on the residuals that are we are getting. 

By that after some time the residuals will also be decreasing up till some decision tree will be going.

Our main aim is to basically to reduce this residual amounts. 
After the base model, we are adding decision trees sequentially. We are boosting.

## The Algorithm:

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/53a25cf8-ee9e-41b0-91f5-7d1e83fc4266)

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/ffc94524-201b-445e-a74c-f7e5b12873ec)

Lets work mathematical algorithm with the example step by step:

Let’s examine first our dataset: While our independent features are experience and degree, dependent feature (output feature) is salary. 
So what is the first input that is actually required for gradient boosting? 

The first thing that we need to provide is basically the inputs. 


![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/3a152f50-a33b-4f16-8691-667511870ef6)

Inputs:

1-) Training Set: xi is independent features (Experience and Degree) and yi is the dependent feature (salary).

2-) Differentiable Loss Function: Loss function can be different from regression problem and for classification problem it can be different. For regression problems we can have Mean-Square 

Error function. The only condition is loss function should be differentiable. We can provide any loss function with respect to the different kinds of problems.

3-) Number of Trees: How many number of trees you want in gradient boosting algorithm.

Let’s go through the pseudo algorithm.

Step 1: 
Initializing model with a constant value. 
We need to create base model. 

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/ca32ec42-a322-4121-a454-7b85c7b029a3)

This mathematical concept is just arg min of gamma value where the summation of i’s is equal to 1 to n and loss of y, gamma. Gamma is predicted value.

Let’s define Loss function: 

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/bbaacc3a-1206-480c-8e36-8394630c28a7)

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/2969658d-5121-4e44-a025-b0ed3f45a88b)

So we need to find out ŷ (gamma) value in a such way that summation value in loss function should go down and minimal. Our aim is then getting minimal error (yi – ŷ).

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/ff6a8b6f-dedd-4bea-9ae8-b579c7b7b2ad)

***He uses 1/n as ½**

Loss is = sum of  ½ [ yi- ŷ] -->

 ½ (50000 – ŷ) ^2 +  ½ (70000 - ŷ) ^2 +  ½ (60000 - ŷ) ^2

If we want to find out predicted value we need to take first order of derivative. We want find gamma (ŷ) value that minimizes this loss and when we minimize the loss, we find the gradient descent (trying to find the slope of the loss)

= 2/2 * (50 – ŷ) (0-1) + 2/2 /(70 – ŷ) (0-1)+ 2/2 (60- ŷ)(0-1)-->

Ŷ-50 + ŷ – 70 + ŷ – 60 =0 --> 3 ŷ = 180  -->

ŷ = 60000  

We have initialized the model with the constant value. 60000 is the constant value (ŷ)  of the base model.

Step 2: 

m = 1 (m is number of trees)

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/029e666b-4870-44a2-b744-9b1ed2bd5ddf)

Now we will compute pseudo residuals (pseudo errors);

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/d7fabd0e-5076-4636-a6aa-524396566043)

This formula means derivative of loss y ,  f of xi --> 

when we were calculating constant value our f(x) is f0(X). 

Soooo -->
Suppose we erase summation so our Loss function  = ½ (y- ŷ) 

Derivative of this loss function -  
![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/ea7d99a3-7856-41c3-8b77-f08159becfca)= (y- ŷ) 


This
![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/851e7ce9-d180-4631-bdf8-4917d9278b1c)is actually the same as 
![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/0a6ee9fb-7bcb-4d79-988f-bbfa6c57c848)


What we are doing is we are calculating error by subtracting y – ŷ (which is salary - ŷ)

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/f3121abc-5226-4ee7-870f-9ea27e31a28e)

Now we will create a decision tree -->


![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/27a360bf-15c5-4b0d-9bc4-a62bac3803fe)

So what this says is that our dependent feature now is pseudo residuals (not ŷ) and our independent features will remain same (experience and degree)

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/f3bed3c9-76a6-4d16-bc47-5822c8c5d4c4)

Compare 3 step with the beginning 

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/dda8d0ff-14a8-42d1-adac-3d20df8f0c14)

See the equation is almost the same but in 3 we have 
![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/9f666e92-63a5-49f8-ac0d-fc75761faf00)instead of gamma ![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/cc620f1f-689c-4409-a079-c401ebf4736a)

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/8d7b68ec-0ff8-4126-bfab-9f13dd1e878f)this is the previous model output ( pseudo residuals) 

Suppose after base model, we have a created a decision tree with residuals.

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/af748a6d-977a-4bd0-958a-ae63f50f6416)

This particular equation says we have to find out gamma which is ŷ (which minimizes this loss).

What is this particular loss?


= Ʃ ½ (yi – (60 + γ (=which is actually ŷ) ) ^2
So we need to minimize this. And repeat over

![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/76f3ff32-e7f0-4616-8533-7aa3b5d210ff)

= ŷ (60) + pseudo residuals (-10) *  γ (learning rate) (0,1)


![image](https://github.com/Kaggle-Masters/Kaggle-Titanic/assets/96684213/d8b6eafa-b564-4934-86dd-ea0727f9efd3)

Then this will continue until we find the best fit.




