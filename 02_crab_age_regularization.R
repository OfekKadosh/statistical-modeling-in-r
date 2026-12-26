# Crab Age Prediction: polynomial regression, Ridge, Lasso, Stepwise and Best Subset selection
# Author: Ofek Kadosh

#טעינת הנתונים
file_path <- if (file.exists("CrabAgePrediction.csv")) {
  "CrabAgePrediction.csv"
} else if (file.exists("HOMEWORK2/CrabAgePrediction.csv")) {
  "HOMEWORK2/CrabAgePrediction.csv"
} else {
  file.choose()
}
crab_data <- read.csv(file_path, stringsAsFactors = TRUE)
# בדיקה מהירה של מבנה הנתונים והערכים החסרים
str(crab_data)
sum(is.na(crab_data))

# 1. הכנת הנתונים: פיצול ל-80% אימון ו-20% בדיקה עם seed קבוע לשחזוריות
set.seed(123)
n <- nrow(crab_data)
train_indices <- sample(1:n, size = floor(0.8 * n))

train_data <- crab_data[train_indices, ]
test_data  <- crab_data[-train_indices, ]

cat("מספר תצפיות בסט האימון:", nrow(train_data), "\n")
cat("מספר תצפיות בסט הבדיקה:", nrow(test_data), "\n")

# 2. בניית מודל רגרסיה פולינומיאלית מדרגה 3 על סט האימון
poly_model <- lm(Age ~ Sex + 
                   poly(Length, 3, raw = TRUE) + 
                   poly(Diameter, 3, raw = TRUE) + 
                   poly(Height, 3, raw = TRUE) + 
                   poly(Weight, 3, raw = TRUE) + 
                   poly(Shucked.Weight, 3, raw = TRUE) + 
                   poly(Viscera.Weight, 3, raw = TRUE) + 
                   poly(Shell.Weight, 3, raw = TRUE), 
                 data = train_data)

# 3. הצגת סיכום המודל ומקדמי הבטא
summary(poly_model)
coef(poly_model)

# 4. הערכת המודל: חיזוי על סט הבדיקה וחישוב MSE
test_predictions <- predict(poly_model, newdata = test_data)
mse_poly <- mean((test_data$Age - test_predictions)^2)

cat("MSE על סט הבדיקה (מודל פולינומיאלי מלא מדרגה 3):", round(mse_poly, 4), "\n")

#חלק 2: צמצום המודל
# רגולריזציה
if (!require(glmnet)) install.packages("glmnet")
library(glmnet)

# הכנת מטריצות הנתונים (X) ווקטורי המטרה (y) עבור glmnet
X_train <- model.matrix(formula(poly_model), data = train_data)[, -1]
y_train <- train_data$Age

X_test  <- model.matrix(formula(poly_model), data = test_data)[, -1]
y_test  <- test_data$Age

# --- א. Ridge Regression (alpha = 0) ---
set.seed(123)
cv_ridge <- cv.glmnet(X_train, y_train, alpha = 0)
best_lambda_ridge <- cv_ridge$lambda.min
cat("Ridge - ערך lambda האופטימלי:", best_lambda_ridge, "\n")

# גרף CV ל-Ridge
plot(cv_ridge, main = "Cross-Validation: Ridge")

# אימון המודל הסופי וחישוב MSE על סט הבדיקה
ridge_model <- glmnet(X_train, y_train, alpha = 0, lambda = best_lambda_ridge)
pred_ridge <- predict(ridge_model, s = best_lambda_ridge, newx = X_test)
mse_ridge <- mean((y_test - pred_ridge)^2)
cat("Ridge - MSE על סט הבדיקה:", round(mse_ridge, 4), "\n")


# --- ב. Lasso Regression (alpha = 1) ---
set.seed(123)
cv_lasso <- cv.glmnet(X_train, y_train, alpha = 1)
best_lambda_lasso <- cv_lasso$lambda.min
cat("Lasso - ערך lambda האופטימלי:", best_lambda_lasso, "\n")

# גרף CV ל-Lasso
plot(cv_lasso, main = "Cross-Validation: Lasso")

# אימון המודל הסופי וחישוב MSE על סט הבדיקה
lasso_model <- glmnet(X_train, y_train, alpha = 1, lambda = best_lambda_lasso)
pred_lasso <- predict(lasso_model, s = best_lambda_lasso, newx = X_test)
mse_lasso <- mean((y_test - pred_lasso)^2)
cat("Lasso - MSE על סט הבדיקה:", round(mse_lasso, 4), "\n")


# --- ג. טבלת השוואת מקדמים (מקורי מול Ridge ו-Lasso) ---
coef_comparison <- data.frame(
  Variable = names(coef(poly_model)),
  OLS_Original = round(as.vector(coef(poly_model)), 5),
  Ridge = round(as.vector(coef(ridge_model)), 5),
  Lasso = round(as.vector(coef(lasso_model)), 5))

print(coef_comparison, row.names = FALSE)

# חלק 2: צמצום המודל - 2. Stepwise Selection (Forward / Backward)
# שימוש בפונקציה step() המובנית ב-R (מבוססת על קריטריון AIC)
step_model <- step(poly_model, direction = "both", trace = 0)

# הצגת המודל הסופי שנבחר והמקדמים שלו
summary(step_model)

# הצגת רשימת המשתנים שנכללו במודל הסופי
cat("המשתנים שנכללו במודל Stepwise הסופי:\n")
print(names(coef(step_model)))

# חיזוי וחישוב MSE על סט הבדיקה
pred_step <- predict(step_model, newdata = test_data)
mse_step <- mean((test_data$Age - pred_step)^2)
cat("MSE על סט הבדיקה (Stepwise):", round(mse_step, 4), "\n")

# חלק 2: צמצום המודל - 3. All Subset Regression (חבילת leaps)
if (!require(leaps)) install.packages("leaps")
library(leaps)

# הרצת All Subset Regression על כל 23 העמודות הפולינומיאליות ומשתני הדמי
# nvmax = 23 מאפשר לבחון תתי-קבוצות בכל גודל מ-1 ועד 23 משתנים
subsets_fit <- regsubsets(x = X_train, y = y_train, nvmax = 23)
subsets_summary <- summary(subsets_fit)

# מציאת מספר המשתנים האופטימלי לפי מדד BIC (מינימום BIC)
best_size_bic <- which.min(subsets_summary$bic)
cat("מספר המשתנים האופטימלי לפי BIC:", best_size_bic, "\n")

# גרף בחירת המודל לפי BIC (מומלץ לצלם מסך לדוח)
graphics.off()
par(mar = c(4, 4, 3, 2))
plot(subsets_summary$bic, xlab = "Number of Variables", ylab = "BIC", type = "b", pch = 19,
     main = "All Subset Regression - BIC by Number of Variables")
points(best_size_bic, subsets_summary$bic[best_size_bic], col = "red", cex = 2, pch = 20)

# הצגת המקדמים של המודל שנבחר לפי BIC
best_coefs_bic <- coef(subsets_fit, best_size_bic)
cat("המשתנים והמקדמים במודל שנבחר לפי BIC:\n")
print(best_coefs_bic)

# התאמת מודל lm סופי על המשתנים שנבחרו לצורך הצגת summary מלא וחישוב MSE על סט הבדיקה
selected_vars <- names(best_coefs_bic)[-1] # הסרת החותך
train_sub_df <- data.frame(Age = y_train, X_train[, selected_vars, drop = FALSE])
test_sub_df  <- data.frame(Age = y_test,  X_test[, selected_vars, drop = FALSE])

best_subset_model <- lm(Age ~ ., data = train_sub_df)
summary(best_subset_model)

# חיזוי וחישוב MSE על סט הבדיקה
pred_subset <- predict(best_subset_model, newdata = test_sub_df)
mse_subset <- mean((y_test - pred_subset)^2)
cat("MSE על סט הבדיקה (All Subset - BIC):", round(mse_subset, 4), "\n")

# חלק 3: השוואת המודלים
# 1. בניית טבלת השוואת ביצועים (MSE ו-RMSE על סט הבדיקה) עבור כל 5 המודלים
models_comparison <- data.frame(
  Model = c("Full Polynomial (Degree 3)", 
            "Ridge Regression", 
            "Lasso Regression", 
            "Stepwise Selection (AIC)", 
            "All Subset Regression (BIC)"),
  Num_Variables = c(length(coef(poly_model)) - 1,
                    sum(coef(ridge_model)[-1] != 0),
                    sum(coef(lasso_model)[-1] != 0),
                    length(coef(step_model)) - 1,
                    length(coef(best_subset_model)) - 1),
  Test_MSE = round(c(mse_poly, mse_ridge, mse_lasso, mse_step, mse_subset), 4),
  Test_RMSE = round(sqrt(c(mse_poly, mse_ridge, mse_lasso, mse_step, mse_subset)), 4))

# מיון הטבלה מהמודל בעל ה-MSE הנמוך ביותר לגבוה ביותר
models_comparison <- models_comparison[order(models_comparison$Test_MSE), ]
print(models_comparison, row.names = FALSE)
