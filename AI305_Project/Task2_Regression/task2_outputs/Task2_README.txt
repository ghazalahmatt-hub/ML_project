Best model: SVR (RBF). Trained on rows with Price >= 5000 SAR.
model.predict(X) returns log1p(price); use numpy.expm1() to get SAR.
Requires scikit-learn==1.9.0.
