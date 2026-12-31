# Sensitivity analyses for the mixed-effects model (revisions of the MathE article; v1.2 adds section 4c).
# Run after revision_analyses.py, which writes output/mathe_clean_for_R.csv.
#   Rscript mixed_model_sensitivity.R
# Requires R >= 4.0 and the lme4 package.
suppressMessages(library(lme4))
d <- read.csv("output/mathe_clean_for_R.csv", stringsAsFactors = TRUE)
d$student_id  <- factor(d$student_id)
d$question_id <- factor(d$question_id)
d$question_level  <- relevel(d$question_level, "Basic")
d$topic           <- relevel(d$topic, "Linear Algebra")
d$student_country <- relevel(d$student_country, "Portugal")
ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

vc <- function(m) {              # SDs, latent-scale shares (residual pi^2/3) and student/question ratio
  v <- as.data.frame(VarCorr(m)); s <- setNames(v$vcov, v$grp)
  tot <- sum(s) + pi^2 / 3
  round(c(sd_student = sqrt(s[["student_id"]]), sd_question = sqrt(s[["question_id"]]),
          share_student = s[["student_id"]] / tot, share_question = s[["question_id"]] / tot,
          ratio = s[["student_id"]] / s[["question_id"]]), 4)
}
null_fit <- function(data) glmer(correct ~ 1 + (1 | student_id) + (1 | question_id), data, binomial, control = ctl)
desc <- function(data) c(rows = nrow(data), students = nlevels(droplevels(data$student_id)),
                         questions = nlevels(droplevels(data$question_id)))

# 1. All rows (as in Table 7)
cat("\n1. Null model, all rows\n"); print(desc(d)); m_all <- null_fit(d); print(vc(m_all))

# 2. Without exact duplicate rows
dd <- unique(d)
cat("\n2. Null model, de-duplicated rows\n"); print(desc(dd)); m_dd <- null_fit(dd); print(vc(m_dd))
m1_dd <- glmer(correct ~ question_level + topic + student_country + (1 | student_id) + (1 | question_id),
               dd, binomial, control = ctl)
cat("Full model, de-duplicated rows: LRTs\n"); print(drop1(m1_dd, test = "Chisq")); print(vc(m1_dd))

# 3. Questions and students with at least 10 answers (counted on all rows)
nq <- table(d$question_id); ns <- table(d$student_id)
d10 <- droplevels(d[nq[as.character(d$question_id)] >= 10 & ns[as.character(d$student_id)] >= 10, ])
cat("\n3. Null model, questions and students with >= 10 answers\n"); print(desc(d10)); print(vc(null_fit(d10)))
d10dd <- unique(d10)
cat("   same subset, de-duplicated\n"); print(desc(d10dd)); print(vc(null_fit(d10dd)))

# 4. Country effect without the five small countries as separate groups
big <- c("Portugal", "Lithuania", "Italy")
d$country_pooled <- factor(ifelse(d$student_country %in% big, as.character(d$student_country), "Other"))
d$country_pooled <- relevel(d$country_pooled, "Portugal")
m_pool <- glmer(correct ~ question_level + topic + country_pooled + (1 | student_id) + (1 | question_id),
                d, binomial, control = ctl)
cat("\n4a. Small countries pooled as Other: LRTs\n"); print(drop1(m_pool, test = "Chisq"))
cf <- summary(m_pool)$coefficients; k <- grep("country", rownames(cf))
print(round(cbind(OR = exp(cf[k, 1]), low = exp(cf[k, 1] - 1.96 * cf[k, 2]), high = exp(cf[k, 1] + 1.96 * cf[k, 2]),
                  p = cf[k, 4]), 3))
d3 <- droplevels(d[d$student_country %in% big, ])
m_3 <- glmer(correct ~ question_level + topic + student_country + (1 | student_id) + (1 | question_id),
             d3, binomial, control = ctl)
cat("\n4b. Only Portugal, Lithuania and Italy: LRTs\n"); print(desc(d3)); print(drop1(m_3, test = "Chisq"))

# 4c. The same two country specifications on de-duplicated rows
dd$country_pooled <- factor(ifelse(dd$student_country %in% big, as.character(dd$student_country), "Other"))
dd$country_pooled <- relevel(dd$country_pooled, "Portugal")
m_pool_dd <- glmer(correct ~ question_level + topic + country_pooled + (1 | student_id) + (1 | question_id),
                   dd, binomial, control = ctl)
cat("\n4c. De-duplicated rows, small countries pooled as Other: LRTs\n"); print(desc(dd)); print(drop1(m_pool_dd, test = "Chisq"))
cf <- summary(m_pool_dd)$coefficients; k <- grep("country", rownames(cf))
print(round(cbind(OR = exp(cf[k, 1]), low = exp(cf[k, 1] - 1.96 * cf[k, 2]), high = exp(cf[k, 1] + 1.96 * cf[k, 2]),
                  p = cf[k, 4]), 3))
d3dd <- droplevels(dd[dd$student_country %in% big, ])
m_3_dd <- glmer(correct ~ question_level + topic + student_country + (1 | student_id) + (1 | question_id),
                d3dd, binomial, control = ctl)
cat("\n4c. De-duplicated rows, only Portugal, Lithuania and Italy: LRTs\n"); print(desc(d3dd)); print(drop1(m_3_dd, test = "Chisq"))
cf <- summary(m_3_dd)$coefficients; k <- grep("country", rownames(cf))
print(round(cbind(OR = exp(cf[k, 1]), low = exp(cf[k, 1] - 1.96 * cf[k, 2]), high = exp(cf[k, 1] + 1.96 * cf[k, 2]),
                  p = cf[k, 4]), 3))

# 5. Reduction of the student variance by the fixed effects, from unrounded values
m1 <- glmer(correct ~ question_level + topic + student_country + (1 | student_id) + (1 | question_id),
            d, binomial, control = ctl)
v0 <- as.data.frame(VarCorr(m_all)); v1 <- as.data.frame(VarCorr(m1))
cat("\n5. Student variance: null", v0$vcov[v0$grp == "student_id"], " full", v1$vcov[v1$grp == "student_id"],
    " reduction", round(100 * (1 - v1$vcov[v1$grp == "student_id"] / v0$vcov[v0$grp == "student_id"]), 1), "%\n")
