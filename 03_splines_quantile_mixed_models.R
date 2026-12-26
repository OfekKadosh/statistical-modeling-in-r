# Advanced regression: natural splines (Boston), quantile regression (mtcars), mixed-effects model (Pastes)
# Author: Ofek Kadosh

# ---- טעינת חבילות ----
library(splines)   # הפונקציה ns
library(ggplot2)   # גרפים
library(quantreg)  # רגרסיה קוונטילית
library(lme4)      # מודלים מעורבים והדאטה Pastes
library(lmerTest)  # מוסיפה p-value לפלט של lmer
library(MASS)

# ==== חלק 1: רגרסיית ספליין (Boston) ====

# ---- 1.0 הכנת הנתונים ----
data("Boston")
boston <- Boston[, c("medv", "zn", "nox", "indus")]
summary(boston)
sum(is.na(boston))

# פיצול ל-80% אימון ו-20% בדיקה עם seed קבוע לשחזוריות
set.seed(123)
n <- nrow(boston)
train_indices <- sample(1:n, size = 0.8 * n)
train <- boston[train_indices, ]
test  <- boston[-train_indices, ]
nrow(train)
nrow(test)

# ---- 1.1א פיזור zn ----
ggplot(boston, aes(x = zn, y = medv)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = FALSE, color = "blue") +
  labs(title = "medv vs. zn", x = "zn", y = "medv") +
  theme_minimal()

# ---- 1.1ב פיזור nox ----
ggplot(boston, aes(x = nox, y = medv)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = FALSE, color = "blue") +
  labs(title = "medv vs. nox", x = "nox", y = "medv") +
  theme_minimal()

# ---- 1.1ג פיזור indus ----
ggplot(boston, aes(x = indus, y = medv)) +
  geom_point(alpha = 0.5) +
  geom_smooth(method = "lm", se = FALSE, color = "blue") +
  labs(title = "medv vs. indus", x = "indus", y = "medv") +
  theme_minimal()

# ---- 1.2א האם לחלק את zn? ----
# כמה תצפיות מתוך 506 הן עם zn = 0
sum(boston$zn == 0)

# ---- 1.2ב מודל ספליין עם knots ----
knots_nox   <- c(0.5, 0.6, 0.7)
knots_indus <- c(5, 10, 18)

knots_model <- lm(medv ~ zn + ns(nox, knots = knots_nox) + ns(indus, knots = knots_indus),
                  data = train)
summary(knots_model)

# ---- 1.3 מודל ספליין עם df ----
df_model <- lm(medv ~ zn + ns(nox, df = 4) + ns(indus, df = 4), data = train)
summary(df_model)

# ---- 1.4 מודל פולינומיאלי מדרגה 3 ----
poly_model <- lm(medv ~ poly(zn, 3) + poly(nox, 3) + poly(indus, 3), data = train)
summary(poly_model)

# ---- 1.5 השוואת RMSE על סט הבדיקה ----
# מודל לינארי פשוט, כבסיס להשוואה
linear_model <- lm(medv ~ zn + nox + indus, data = train)

pred_knots  <- predict(knots_model, newdata = test)
pred_df     <- predict(df_model, newdata = test)
pred_poly   <- predict(poly_model, newdata = test)
pred_linear <- predict(linear_model, newdata = test)

rmse_knots  <- sqrt(mean((test$medv - pred_knots)^2))
rmse_df     <- sqrt(mean((test$medv - pred_df)^2))
rmse_poly   <- sqrt(mean((test$medv - pred_poly)^2))
rmse_linear <- sqrt(mean((test$medv - pred_linear)^2))

results <- data.frame(
  Model = c("Natural Spline (knots)", "Natural Spline (df = 4)",
            "Polynomial (degree 3)", "Linear Regression"),
  Test_RMSE = round(c(rmse_knots, rmse_df, rmse_poly, rmse_linear), 3))
print(results)

# ==== חלק 2: רגרסיה קוונטילית (mtcars) ====

# ---- 2.1 התאמת המודלים ----
data("mtcars")
fit_25 <- rq(mpg ~ cyl + hp + wt, data = mtcars, tau = 0.25)
fit_50 <- rq(mpg ~ cyl + hp + wt, data = mtcars, tau = 0.50)
fit_75 <- rq(mpg ~ cyl + hp + wt, data = mtcars, tau = 0.75)

summary(fit_25)
summary(fit_50)
summary(fit_75)

# ---- 2.2 טבלת מקדמים ----
coef_table <- data.frame(
  Q25 = round(coef(fit_25), 3),
  Q50 = round(coef(fit_50), 3),
  Q75 = round(coef(fit_75), 3))
print(coef_table)

# ==== חלק 3: מודל לינארי עם אפקטים מעורבים (Pastes) ====

# ---- 3.1א סטטיסטיקה תיאורית ----
# הדאטה Pastes נמצא בחבילה lme4 (ולא ב-MASS)
data("Pastes", package = "lme4")
str(Pastes)
summary(Pastes)
aggregate(strength ~ cask, data = Pastes, FUN = mean)
aggregate(strength ~ cask, data = Pastes, FUN = sd)
aggregate(strength ~ batch, data = Pastes, FUN = mean)

# ---- 3.1ב גרף לפי cask ----
ggplot(Pastes, aes(x = cask, y = strength)) +
  geom_boxplot() +
  geom_point(color = "blue", alpha = 0.6) +
  labs(title = "Strength by cask", x = "cask", y = "strength") +
  theme_minimal()

# ---- 3.1ג גרף לפי batch ----
# הקו המקווקו הוא הממוצע הכללי
ggplot(Pastes, aes(x = batch, y = strength)) +
  geom_point(aes(color = cask), size = 2) +
  geom_hline(yintercept = mean(Pastes$strength), linetype = "dashed") +
  labs(title = "Strength by batch", x = "batch", y = "strength") +
  theme_minimal()

# ---- 3.3 התאמת המודל המעורב ----
mixed_model <- lmer(strength ~ cask + (1 | batch), data = Pastes)
summary(mixed_model)

# ---- 3.4 האפקטים האקראיים ----
# הסטייה של כל batch מהחותך הכללי
ranef(mixed_model)

# ---- 3.5 השוואה לרגרסיה רגילה ----
lm_model <- lm(strength ~ cask, data = Pastes)
summary(lm_model)
anova(mixed_model, lm_model)
