# Mixed-effects logistic regression for the revised MathE article.
# Run after revision_analyses.py, which writes output/mathe_clean_for_R.csv.
#   Rscript mixed_model.R
# Requires R >= 4.0 and the lme4 package (install.packages("lme4")).
suppressMessages(library(lme4))
d <- read.csv("output/mathe_clean_for_R.csv", stringsAsFactors = TRUE)
d$student_id  <- factor(d$student_id)
d$question_id <- factor(d$question_id)
d$question_level  <- relevel(d$question_level, "Basic")
d$topic           <- relevel(d$topic, "Linear Algebra")
d$student_country <- relevel(d$student_country, "Portugal")
ctl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

shares <- function(m) {          # latent-scale variance shares (residual variance pi^2/3)
  v <- as.data.frame(VarCorr(m))
  setNames(round(v$vcov / (sum(v$vcov) + pi^2 / 3), 3), v$grp)
}

# Null model: crossed random intercepts for student and question
m0 <- glmer(correct ~ 1 + (1 | student_id) + (1 | question_id), d, binomial, control = ctl)
cat("\nNull model\n"); print(VarCorr(m0)); print(shares(m0))

# Full model: level, topic and country as fixed effects
m1 <- glmer(correct ~ question_level + topic + student_country + (1 | student_id) + (1 | question_id),
            d, binomial, control = ctl)
cat("\nFull model\n"); print(VarCorr(m1)); print(shares(m1))
cf <- summary(m1)$coefficients
print(round(cbind(cf, OR = exp(cf[, 1]), OR_low = exp(cf[, 1] - 1.96 * cf[, 2]),
                  OR_high = exp(cf[, 1] + 1.96 * cf[, 2])), 3))
cat("\nLikelihood-ratio tests (each term dropped from the full model)\n")
print(drop1(m1, test = "Chisq"))
v0 <- as.data.frame(VarCorr(m0)); v1 <- as.data.frame(VarCorr(m1))
cat("\nReduction of the student variance by the fixed effects:",
    round(1 - v1$vcov[v1$grp == "student_id"] / v0$vcov[v0$grp == "student_id"], 3), "\n")
