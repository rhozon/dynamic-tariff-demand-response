# Causal forest for the household response to High prices.
#   Rscript r/grf.R <households.csv> <outdir>
# households.csv: hh, tou, y (2013 High-hour response minus its 2012 placebo, kWh per hour),
# and pre-2013 features. The dynamic group was recruited, not drawn by lot, so the forest also
# estimates the propensity of being in it from the same features.
suppressPackageStartupMessages({library(grf); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
d <- fread(args[1]); out <- args[2]
feats <- c("pre_daily_kwh", "pre_peak_share", "pre_daily_cv", "pre_winter_ratio", "pre_daily_p05")
X <- as.matrix(d[, ..feats]); Y <- d$y; W <- d$tou
set.seed(14)
cf <- causal_forest(X, Y, W, num.trees = 4000, seed = 14)
ate <- average_treatment_effect(cf, target.sample = "treated")
cal <- test_calibration(cf)
tau <- predict(cf)$predictions
scores <- get_scores(cf)
d[, `:=`(tau_hat = tau, dr = scores, w_hat = cf$W.hat)]

# Targeting: among dynamic-tariff households, rank by predicted response (out of bag) and compare
# the doubly robust mean response of the top 20% with that of everyone.
t <- d[tou == 1]
t[, rank_q := frank(tau_hat) / .N]
top <- t[rank_q <= 0.2]            # most negative predicted response = largest cut
s <- function(x) c(mean(x), sd(x) / sqrt(length(x)))
tg <- rbind(data.table(group = "all", n = nrow(t), mean = s(t$dr)[1], se = s(t$dr)[2]),
            data.table(group = "top20", n = nrow(top), mean = s(top$dr)[1], se = s(top$dr)[2]),
            data.table(group = "rest80", n = nrow(t) - nrow(top), mean = s(t[rank_q > 0.2]$dr)[1], se = s(t[rank_q > 0.2]$dr)[2]))
fwrite(tg, file.path(out, "targeting.csv"))

# Rank-weighted check on a held-out half: forest on one half, priorities scored on the other
idx <- sample(nrow(d), nrow(d) / 2); tr <- setdiff(seq_len(nrow(d)), idx)
cf_a <- causal_forest(X[tr, ], Y[tr], W[tr], num.trees = 2000, seed = 15)
cf_b <- causal_forest(X[idx, ], Y[idx], W[idx], num.trees = 2000, seed = 16)
rate <- rank_average_treatment_effect(cf_b, -predict(cf_a, X[idx, ])$predictions, target = "AUTOC")

vi <- variable_importance(cf)
blp <- best_linear_projection(cf, X)
fwrite(data.table(term = c("ate_treated", "ate_treated_se", "calib_mean", "calib_mean_se", "calib_diff", "calib_diff_se",
                           "rate_autoc", "rate_autoc_se", "w_hat_min_tou", "w_hat_max_std"),
                  value = c(ate[1], ate[2], cal[1, 1], cal[1, 2], cal[2, 1], cal[2, 2], rate$estimate, rate$std.err,
                            min(d[tou == 1]$w_hat), max(d[tou == 0]$w_hat))),
       file.path(out, "forest_summary.csv"))
fwrite(data.table(feature = feats, importance = as.numeric(vi)), file.path(out, "forest_importance.csv"))
fwrite(data.table(term = rownames(blp), coef = blp[, 1], se = blp[, 2]), file.path(out, "forest_blp.csv"))
fwrite(d[, .(hh, tou, y, tau_hat, dr, w_hat)], file.path(out, "forest_households.csv"))
print(ate); print(cal); print(rate); print(tg)
