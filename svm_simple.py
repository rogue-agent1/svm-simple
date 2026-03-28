#!/usr/bin/env python3
"""svm_simple - Simple SVM with SGD."""
import sys,random
def svm_sgd(X,y,lr=0.001,epochs=1000,C=1.0):
    d=len(X[0]);w=[0]*d;b=0
    for _ in range(epochs):
        for i in range(len(X)):
            if y[i]*(sum(w[j]*X[i][j] for j in range(d))+b)>=1:
                w=[wi-lr*2*wi/len(X) for wi in w]
            else:
                w=[wi-lr*(2*wi/len(X)-C*y[i]*X[i][j]) for j,wi in enumerate(w)]
                b+=lr*C*y[i]
    return w,b
def predict(x,w,b):return 1 if sum(wi*xi for wi,xi in zip(w,x))+b>=0 else -1
if __name__=="__main__":
    random.seed(42);X=[];y=[]
    for _ in range(50):X.append([random.gauss(-2,1),random.gauss(-2,1)]);y.append(-1)
    for _ in range(50):X.append([random.gauss(2,1),random.gauss(2,1)]);y.append(1)
    w,b=svm_sgd(X,y)
    correct=sum(1 for xi,yi in zip(X,y) if predict(xi,w,b)==yi)
    print(f"Weights: {[round(wi,3) for wi in w]}, Bias: {round(b,3)}")
    print(f"Accuracy: {correct/len(y):.1%}")
