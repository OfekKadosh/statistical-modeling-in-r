# Multiple Linear Regression on the Mayo Clinic PBC dataset
# Missing values, ANOVA, interaction terms, assumption checks and test-set evaluation
# Author: Ofek Kadosh

#חלק א
# 1. טעינת הנתונים
pbc <- read.csv("PBC_dataset.csv")

# בדיקת מספר השורות והעמודות (312 שורות, 20 עמודות)
dim(pbc)

# 2. בדיקת כמות ואחוז הערכים החסרים בכל עמודה
missing_summary <- data.frame(Variable = names(pbc),
  Missing_Count = colSums(is.na(pbc)),
  Missing_Percent = round(colSums(is.na(pbc)) / nrow(pbc) * 100, 2))
print(missing_summary)

# 3. הפקת סטטיסטיקה תיאורית לכלל הנתונים
summary(pbc)

# חישוב סטיית תקן למשתנים הכמותיים הרלוונטיים
sd(pbc$platelet, na.rm = TRUE)
sd(pbc$age, na.rm = TRUE)
sd(pbc$bili, na.rm = TRUE)

# התפלגות שכיחויות למשתנים הקטגוריאליים
table(pbc$sex)
table(pbc$hepato)
table(pbc$stage)

# 4. טיפול בערכים חסרים: השמטת 4 הרשומות שבהן חסר platelet בלבד
pbc_clean <- subset(pbc, !is.na(platelet))

# אימות שנשארנו עם 308 תצפיות מלאות ללא ערכים חסרים במשתני המודל
nrow(pbc_clean)
colSums(is.na(pbc_clean[, c("platelet", "age", "bili", "sex", "hepato", "stage")]))

#חלק ב
# 1. הגדרת משתנים קטגוריאליים כפקטורים וקביעת קטגוריות ייחוס (Baseline)
pbc_clean$sex <- relevel(factor(pbc_clean$sex), ref = "f")
pbc_clean$stage <- relevel(factor(pbc_clean$stage), ref = "1")

# 2. בניית מודל הרגרסיה הלינארית הרב-משתני
model_main <- lm(platelet ~ age + bili + sex + hepato + stage, data = pbc_clean)

# 3. הצגת פלט המודל המלא (מקדמים, מבחני t, R^2 ומבחן F כולל)
summary(model_main)

# 4. טבלת ניתוח שונות (ANOVA)
# א. ניתוח שונות סדרתי (Type I)
anova(model_main)

# ב. בדיקת תרומת כל משתנה כמכלול בהינתן יתר המשתנים (Type II / Partial F-test)
drop1(model_main, test = "F")

#חלק ג
library(ggplot2)

# 1. התאמת מודל הרגרסיה הכולל אינטראקציה בין בילירובין למין
model_inter <- lm(platelet ~ age + bili * sex + hepato + stage, data = pbc_clean)

# 2. הצגת פלט המודל המלא
summary(model_inter)

# 3. השוואה פורמלית (מבחן F חלקי) בין המודל ללא אינטראקציה למודל עם אינטראקציה
anova(model_main, model_inter)

# 4. גרף אינטראקציה: ספירת טסיות כנגד רמת בילירובין לפי מין
ggplot(pbc_clean, aes(x = bili, y = platelet, color = sex)) + geom_point(alpha = 0.6) +
  geom_smooth(method = "lm", se = FALSE, linewidth = 1.2) +
  scale_color_manual(values = c("f" = "#E64B35", "m" = "#4DBBD5"),
                     labels = c("נקבה (f)", "זכר (m)")) +
  labs(title = "גרף אינטראקציה: ספירת טסיות כנגד רמת בילירובין לפי מין",
       x = "רמת בילירובין בסרום (bili)",
       y = "ספירת טסיות (platelet)",
       color = "מין") +
  theme_minimal()

#חלק ד
if (!require(lmtest)) install.packages("lmtest")
library(lmtest)
library(ggplot2)

# נבדוק את ההנחות על מודל האפקטים העיקריים (model_main)
# (הערה: מכיוון שהאינטראקציה בחלק ג' לא הייתה מובהקת, model_main הוא מודל הבסיס שלנו)

# 1. בדיקת שוויון שונויות (Homoscedasticity)
# א. מבחן פורמלי: Breusch-Pagan (H0: קיים שוויון שונויות)
bptest(model_main)

# ב. גרף שאריות כנגד ערכים חזויים (Residuals vs Fitted)
plot(model_main, which = 1, main = "Residuals vs Fitted")

# 2. בדיקת נורמליות השגיאות (Normality of Residuals)
# א. מבחן פורמלי: Shapiro-Wilk (H0: השאריות מתפלגות נורמלית)
shapiro.test(model_main$residuals)

# ב. גרף Q-Q והיסטוגרמה של השאריות
par(mfrow = c(1, 2))
plot(model_main, which = 2, main = "Normal Q-Q Plot")
hist(model_main$residuals, breaks = 20, col = "lightblue", border = "white",
     main = "היסטוגרמה של השאריות", xlab = "שאריות (Residuals)", ylab = "שכיחות")
par(mfrow = c(1, 1))

# 3. בדיקת לינאריות של המשתנה המנבא bili ביחס למשתנה התלוי platelet
ggplot(pbc_clean, aes(x = bili, y = platelet)) +
  geom_point(alpha = 0.6, color = "darkgray") +
  geom_smooth(method = "lm", se = FALSE, color = "blue", linewidth = 1.2) +
  geom_smooth(method = "loess", se = FALSE, color = "red", linetype = "dashed", linewidth = 1.2) +
  labs(title = "בדיקת לינאריות: ספירת טסיות כנגד רמת בילירובין (bili)",
       subtitle = "קו כחול = רגרסיה לינארית | קו אדום מקווקו = מגמה לא-לינארית (LOESS)",
       x = "רמת בילירובין בסרום (bili)",
       y = "ספירת טסיות (platelet)") +
  theme_minimal()

# 4. בדיקת הפתרון המוצע: טרנספורמציית שורש ריבועי על המשתנה התלוי sqrt(platelet)
model_sqrt <- lm(sqrt(platelet) ~ age + bili + sex + hepato + stage, data = pbc_clean)
shapiro.test(model_sqrt$residuals)
bptest(model_sqrt)

#חלק ה
# חלוקת הנתונים (80% אימון, 20% מבחן)
set.seed(123) # לקיבוע האקראיות לצורך שחזור התוצאות

sample_indices <- sample(1:nrow(pbc_clean), 0.8 * nrow(pbc_clean))
train_data <- pbc_clean[sample_indices, ]
test_data  <- pbc_clean[-sample_indices, ]

# בדיקת גודל הקבוצות (246 לאימון, 62 למבחן)
nrow(train_data)
nrow(test_data)

# התאמת שני המודלים על קבוצת האימון בלבד (train_data)
train_model_main  <- lm(platelet ~ age + bili + sex + hepato + stage, data = train_data)
train_model_inter <- lm(platelet ~ age + bili * sex + hepato + stage, data = train_data)

summary(train_model_main)
summary(train_model_inter)

#חלק ו
# חישוב תחזיות ו-3 מדדי ביצועים על קבוצת המבחן (test_data)
pred_main  <- predict(train_model_main, newdata = test_data)
pred_inter <- predict(train_model_inter, newdata = test_data)

actual <- test_data$platelet

# 1. RMSE
rmse_main  <- sqrt(mean((actual - pred_main)^2))
rmse_inter <- sqrt(mean((actual - pred_inter)^2))

# 2. MAE
mae_main  <- mean(abs(actual - pred_main))
mae_inter <- mean(abs(actual - pred_inter))

# 3. MAPE (%)
mape_main  <- mean(abs((actual - pred_main) / actual)) * 100
mape_inter <- mean(abs((actual - pred_inter) / actual)) * 100

# טבלת השוואה מסכמת על קבוצת המבחן
comparison_table <- data.frame(
  Model = c("ללא אינטראקציה (Main Effects)", "עם אינטראקציה (With Interaction)"),
  RMSE  = round(c(rmse_main, rmse_inter), 3),
  MAE   = round(c(mae_main, mae_inter), 3),
  MAPE_Percent = round(c(mape_main, mape_inter), 3))
print(comparison_table)
