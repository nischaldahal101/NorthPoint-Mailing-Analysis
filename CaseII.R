install.packages("skimr")
install.packages("glmnet")
install.packages("tidyverse")
install.packages("reshape2")
install.packages("pROC")

library(caret)
library(skimr)
library(ggcorrplot)
library(dplyr)
library(tidyverse)
library(reshape2)
library(glmnet) 


path = "Software_Mailing_list.csv"
north_data = read.csv(path)

skim(north_data)
summary(north_data)

#Checking if there is any NAs in the data
sum(is.na(north_data))

#checking for outliers in dataset using histogram of each variable

num_cols = north_data[, sapply(north_data, is.numeric)]


for (col in names(num_cols)) {
  hist(num_cols[[col]],
       main = paste("Histogram of", col),
       xlab = col,
       col = "orange",
       border = "black")
}

# Frequency of Purchases

ggplot(north_data, aes(x = Freq)) +
  geom_histogram(binwidth = 1, fill = "orange", color = "black") +
  labs(title = "Purchase Frequency Distribution", x = "Frequency", y = "Count")


# Gender vs Purchase
ggplot(north_data, aes(x = factor(Gender.male), fill = factor(Purchase))) +
  geom_bar(position = "fill") +
  labs(title = "Purchase Rate by Gender", x = "Gender (1 = Male)", y = "Proportion")

# Residential vs Purchase
ggplot(north_data, aes(x = factor(Address_is_res), fill = factor(Purchase))) +
  geom_bar(position = "fill") +
  labs(title = "Purchase Rate by Address Type", x = "Residential Address (1=Yes)", y = "Proportion")


#Recency (Days since updates)

ggplot(north_data, aes(x = last_update_days_ago, fill = factor(Purchase))) +
  geom_density(alpha = 0.5) +
  labs(title = "Last Update Days vs Purchase", x = "Days Since Last Update", y = "Density")



#Converting anomaly (Spending = 1 when purchase = 0. So, making spending = 0 when purchase= 0)

north_data$Spending[north_data$Spending == 1 & north_data$Purchase == 0] = 0



corr_df = north_data[sapply(north_data, is.numeric)]
#Computing correlation matrix
corr_mat = cor(corr_df, use = "complete.obs") #Complete Obs selects only rows with data for correlation
corr_mat
#Plotting heat map of the matrix
ggcorrplot(corr_mat, lab = TRUE, hc.order = TRUE, type = "lower",
           colors = c("red","white","blue"),
           title = "Correlation Matrix Heatmap")



#Removing sequence number from dataset

north_data = subset(north_data, select = -c(sequence_number))
summary(north_data)



#----------x-------------------x-------------------x----------------x-----------

#CLUSTERING

#Rescaling the data

#Scaling numerical data
numericalscale.df = scale(north_data[,c("last_update_days_ago", "X1st_update_days_ago", "Freq")])
numericalscale.df = as.data.frame(numericalscale.df)



#Converting categorical variables into factors

categorical_data = north_data %>%
  mutate(across(
    where(~ all(.x %in% c(0,1))),   # condition: only columns with values 0/1
    ~ factor(.x, levels = c(0,1), labels = c("0","1"))
  ))

#Removing same columns with scaled numerical data and also Purchase variable 

categorical_data = subset(categorical_data, select = -c(Freq, last_update_days_ago, X1st_update_days_ago,Spending, Purchase))

#Combining both

clusterdata.df = cbind(categorical_data, numericalscale.df)

#----------x-----------------x-------------------x-----------------x------------

#K-Means clustering

library("cluster")

#Tuning k parameter
Ks = 2:20
silK = numeric(length(Ks))
clusterdata.df = as.matrix(clusterdata.df)

for (i in seq_along(Ks)) {
  km = kmeans(clusterdata.df, centers = Ks[i], nstart = 20)
  # Silhouette needs a distance on clusterdata.df (Euclidean is fine for numeric + 0/1)
  dis = dist(clusterdata.df)
  sil = silhouette(km$cluster, dis)
  silK[i] = mean(as.matrix(sil)[,3])
}
data.frame(k=Ks, avg_sil=silK)

#Since k=3 has the highest avgerage shileuette, we chose it
K =  Ks[which.max(silK)]
set.seed(123)
km_final = kmeans(clusterdata.df, centers = K, nstart = 50)


dis_km = dist(clusterdata.df)
sil_km = silhouette(km_final$cluster, dis_km)
summary(sil_km)

plot(sil_km, col = 1:K, border = NA)

#Cluster profiling

cluster_km = factor(km_final$cluster)

# Numeric means (original units are easier to read)
num_cols = names(north_data)[sapply(north_data, is.numeric)]


if (length(num_cols)) {
  prof_num = aggregate(north_data[, num_cols, drop=FALSE], list(Cluster = cluster_km), mean, na.rm=TRUE)
  print(prof_num)
}


#----------------x---------------------------x------------------------x---------




#------------x------------------x------------------x-------------------x--------
#CLASSIFICATION

#DATA PARTITION

Index = createDataPartition(north_data$Purchase, p = 0.6, list = FALSE  )
train = north_data[Index,]
temp = north_data[-Index,]


#Splitting temp data into test and validation

Index_val = createDataPartition(temp$Purchase, p = 0.50, list = FALSE)
holdout = temp[Index_val,]
test = temp[-Index_val,]


#Performing Lasso for Variable Importance and classification
#Removing Spending from both the training and testing

train = train[,-c(24)]
holdout = holdout[,-c(24)]


#Removing predictor variable
y =  train$Purchase
x = model.matrix(Purchase ~., train)

#set family for binary classification
family = 'binomial' 

#select Predictors searching the best lambda for lasso
set.seed(2024)

#perform k-fold cross-validation to find optimal lambda value

lasso.cv = cv.glmnet(x, y, family = family, alpha = 1) #with cross-validation of K = 10
lasso = glmnet(x, y, alpha = 1)

par(mfrow=c(1,2))
plot(lasso.cv)
plot(lasso, xvar = 'lambda')
abline(v = log(lasso.cv$lambda.min), lty = 3)
abline(v = log(lasso.cv$lambda.1se), lty = 3) #Cross validation errors are generated with respect to each lambda

best_lambda = lasso.cv$lambda.min
best_lambda



#Displaying predictors identified as significant.
#with best Lambda we find the best model
#Predict with lasso model


x_valid = model.matrix(Purchase ~., holdout)

y_valid = holdout$Purchase



coef_lasso = coef(lasso.cv, s = "lambda.min")
lasso_vars = as.data.frame(as.matrix(coef_lasso))

lasso_vars$Variable = rownames(lasso_vars)
colnames(lasso_vars)[1] = "Coefficient"

# Keeing only non-zero coefficients (important predictors)
lasso_imp = subset(lasso_vars, Coefficient != 0)

# Sort by absolute importance
lasso_imp = lasso_imp[order(abs(lasso_imp$Coefficient), decreasing = TRUE), ]

# Viewing top 20
head(lasso_imp, 20)


lasso.pred = as.numeric(predict(lasso, x_valid, family = 'binomial', s = best_lambda))
lasso.pred = ifelse(lasso.pred >= .50, 1, 0) 
confusionMatrix(as.factor(lasso.pred), as.factor(y_valid), positive = "1")




#----x---------------------x----------------------------x-----------------------

#Logistic Regression
set.seed(123)
glm_model = glm(
  Purchase ~ .,   
  data = train,
  family = binomial
)

summary(glm_model)


#prediction

predict_logistic = predict(glm_model, holdout, type = "response")

predict_logistic  = ifelse(predict_logistic >= 0.5, 1 ,0)

confusion_matrix_logistic = confusionMatrix(as.factor(holdout$Purchase), as.factor(predict_logistic), positive = "1")
confusion_matrix_logistic


#Using only important variables as predictors

train_imp = train[,c("source_a","Freq", "source_h", "source_u", "Web.order", "Address_is_res", "Purchase")]
holdout_imp = holdout[,c("source_a","Freq", "source_h", "source_u", "Web.order", "Address_is_res", "Purchase")]

glm_imp = glm(
  Purchase ~ .,   
  data = train_imp,
  family = binomial
)

summary(glm_imp)
predict_glm_imp = predict(glm_imp, holdout_imp, type = "response")

predict_glm_imp  = ifelse(predict_glm_imp >= 0.5, 1 ,0)



confusionMatrix(as.factor(predict_glm_imp), as.factor(holdout_imp$Purchase), positive = "1")

#----------------x-----------------------x--------------------x-----------------

#Random Forest

library(randomForest)

set.seed(123)
rf_classification = randomForest(as.factor(Purchase) ~ ., data = train, ntree = 500, mtry = 2, importance = TRUE)
predict_forest = predict(rf_classification, holdout)
predict_forest

confusion_matrix_rf = confusionMatrix(as.factor(holdout$Purchase), predict_forest, positive = "1")
confusion_matrix_rf


varImp_rf = varImp(rf_classification)
print(varImp_rf)

#-----------------x-------------------------x-----------------------x-----------

#Final Calibration on Logistic Regression

#Using the test data and only the important variables

set.seed(123)
test_imp = test[,c("source_a","Freq", "source_h", "source_u", "Web.order", "Address_is_res", "Purchase")]

predict_test = predict(glm_imp, test_imp, type = "response")

confusionMatrix(as.factor(ifelse(predict_test >= 0.5,1,0)), as.factor(test_imp$Purchase))

# Adjust from sample rate to true population rate (5.3%)
calibration_factor = 0.053 / 0.50   # = 0.106

calibrated_prob = predict_test * calibration_factor
calibrated_prob

#ROC AND AUC
library(pROC)

roc_obj = roc(
  response = test_imp$Purchase,
  predictor = calibrated_prob
)

#Plotting ROC curve
plot(
  roc_obj,
  col = "red",
  
  main = "ROC Curve (Calibrated Probabilities)"
)

#AUC
auc_value = auc(roc_obj)
auc_value


#Gains chart



gains_df = data.frame(
  actual = test_imp$Purchase,
  prob = calibrated_prob
) %>%
  arrange(desc(prob)) %>%
  mutate(
    cum_actual = cumsum(actual),
    total_actual = sum(actual),
    gain = cum_actual / total_actual,
    pct_population = row_number() / n()
  )

plot(
  gains_df$pct_population,
  gains_df$gain,
  type = "l",
  lwd = 2,
  col = "darkgreen",
  xlab = "Proportion of Customers Mailed",
  ylab = "Proportion of Purchasers Captured",
  main = "Gains Chart"
)
abline(0, 1, lty = 2, col = "gray")

#Lift Chart
gains_df =  gains_df %>%
  mutate(
    lift = gain / pct_population
  )

plot(
  gains_df$pct_population,
  gains_df$lift,
  type = "l",
  lwd = 2,
  col = "purple",
  xlab = "Proportion of Customers Mailed",
  ylab = "Lift",
  main = "Lift Chart"
)

abline(h = 1, lty = 2, col = "gray")



#Decile Anlaysis

decile_df = data.frame(
  actual = test_imp$Purchase,
  prob = calibrated_prob
) %>%
  arrange(desc(prob)) %>%
  mutate(
    decile = ntile(-prob, 10)
  ) %>%
  group_by(decile) %>%
  summarise(
    customers = n(),
    purchasers = sum(actual),
    response_rate = purchasers / customers
  ) %>%
  mutate(
    lift = response_rate / mean(test_imp$Purchase)
  )

decile_df


#Checking top 30% customer

scored_customers = test_imp %>%
  mutate(
    calibrated_prob = calibrated_prob
  )

scored_customers = scored_customers %>%
  arrange(desc(calibrated_prob))

top_30_customers = scored_customers %>%
  mutate(decile = ntile(-calibrated_prob, 10)) %>%
  filter(decile <= 3)
top_30_customers
