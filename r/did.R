# Difference in differences and its placebos on the hourly household panel.
#   Rscript r/did.R <panel.parquet> <out.csv>
# Three periods: pre (Jul-Dec 2012, flat rate for all, placebo calendar), trial (2013, real
# calendar), post (Jan-Feb 2014, flat rate again, placebo calendar).
#   y = sum over periods p and price levels k of b[p,k] * ToU * 1{price k at this hour in p}
#       + household x hour-of-day x period + date x hour-of-day; errors clustered by household.
# The trial is split in halves so that the second half (Jul-Dec 2013) can be set against the
# placebo of the same weeks in 2012: triple difference = b[trial H2] - b[pre].
suppressPackageStartupMessages({library(arrow); library(data.table); library(fixest)})
args <- commandArgs(trailingOnly = TRUE)
setFixest_nthreads(8)
d <- as.data.table(read_parquet(args[1], col_select = c("hh", "tou", "hour", "kwh", "tariff", "period")))
d[, `:=`(hod = as.integer(format(hour, "%H", tz = "UTC")), day = as.IDate(hour), h2 = as.integer(format(hour, "%m", tz = "UTC")) >= 7)]
H <- d$tou * (d$tariff == "High"); L <- d$tou * (d$tariff == "Low")
d[, `:=`(high_trial_h1 = H * (period == "trial" & !h2), high_trial_h2 = H * (period == "trial" & h2),
         low_trial_h1 = L * (period == "trial" & !h2), low_trial_h2 = L * (period == "trial" & h2),
         high_pre = H * (period == "pre"), low_pre = L * (period == "pre"),
         high_post = H * (period == "post"), low_post = L * (period == "post"),
         lkwh = log(kwh + 0.01))]
rm(H, L); d[, `:=`(hh = as.integer(factor(hh)), period = as.integer(factor(period)))]
terms <- c("high_trial_h1", "high_trial_h2", "low_trial_h1", "low_trial_h2", "high_pre", "low_pre", "high_post", "low_post")
out <- list()
add <- function(...) out[[length(out) + 1]] <<- data.table(...)
for (y in c("kwh", "lkwh")) {
  f <- as.formula(paste(y, "~", paste(terms, collapse = " + "), "| hh^hod^period + day^hod"))
  m <- feols(f, d, cluster = ~hh, lean = TRUE, mem.clean = TRUE)
  b <- coef(m); V <- vcov(m)
  for (v in names(b)) add(outcome = y, term = v, coef = b[v], se = sqrt(V[v, v]))
  lin <- function(w) { w <- w[names(b)]; w[is.na(w)] <- 0; c(sum(w * b), sqrt(drop(t(w) %*% V %*% w))) }
  for (k in c("high", "low")) {
    n1 <- d[get(paste0(k, "_trial_h1")) == 1, .N]; n2 <- d[get(paste0(k, "_trial_h2")) == 1, .N]
    w <- setNames(c(n1, n2) / (n1 + n2), paste0(k, c("_trial_h1", "_trial_h2")))
    r <- lin(w); add(outcome = y, term = paste0(k, "_trial"), coef = r[1], se = r[2])
    r <- lin(setNames(c(1, -1), paste0(k, c("_trial_h2", "_pre")))); add(outcome = y, term = paste0("triple_", k), coef = r[1], se = r[2])
  }
  add(outcome = y, term = "nobs", coef = nobs(m), se = NA_real_)
  rm(m); gc()
}
mt <- d[tou == 1 & hour >= as.POSIXct("2013-01-01", tz = "UTC") & hour < as.POSIXct("2014-01-01", tz = "UTC"), .(coef = mean(kwh)), by = tariff]
for (i in seq_len(nrow(mt))) add(outcome = "kwh", term = paste0("mean_tou_trial_", mt$tariff[i]), coef = mt$coef[i], se = NA_real_)
res <- rbindlist(out)
res[, `:=`(lo = coef - 1.96 * se, hi = coef + 1.96 * se)]
fwrite(res, args[2])
print(res)
