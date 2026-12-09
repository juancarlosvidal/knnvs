# Load the necessary library
library(gamlss)

gamlss_data <- function(x, y) {
  df <- data.frame(x)
  df$y <- y
  return (df)
}

gamlss_train <- function(df) {
  model <- gamlss(y ~ ., sigma.formula = ~ ., family = NO, data = df)
  print(model)
  return (model)
}

gamlss_pred <- function(x, model, df) {
  dfn <- data.frame(x)
  print(dfn)
  pre <- predictAll(model, newdata = dfn, data = df)
  print(pre)
  return (pre)
}

gamlss_cdf <- function(x, model, df, x_values) {
  dfn <- data.frame(x)
  pre <- predictAll(model, newdata = dfn, data = df)
  cdf <- pNO(x_values, mu = pre$mu, sigma = pre$sigma)
  #pNO(0, mu = fitted(model, "mu")[1], sigma = fitted(model, "sigma")[1])
  return (cdf)
}

# Whole-test-set version of gamlss_cdf. The caller used to invoke gamlss_cdf
# once per test point, which meant one rpy2 round-trip and one predictAll per
# point, each re-processing the full training frame passed as `data`. Measured
# on this design that is 93x to 131x the cost of a single call covering every
# point, and the gap grows with nrow(df).
#
# Returns a (nrow(x) x length(x_values)) matrix whose (i, j) entry is
# pNO(x_values[j], mu_i, sigma_i), identical to stacking the old per-point
# results. The matrix `m` holds x_values[j] in column j; mu and sigma are
# length nrow(x) and R recycles them down each column, which pairs each row
# with its own fitted parameters.
gamlss_cdf_matrix <- function(x, model, df, x_values) {
  dfn <- data.frame(x)
  pre <- predictAll(model, newdata = dfn, data = df)
  mu <- as.numeric(pre$mu)
  sg <- as.numeric(pre$sigma)
  m <- matrix(rep(x_values, each = length(mu)), nrow = length(mu))
  pNO(m, mu = mu, sigma = sg)
}

# ---------------------------------------------------------------------------
# The hierarchy of parametric rivals used in Section 5.2, ordered by how much
# each one is told about the data-generating process. gamlss_train above is
# the first rung: a linear predictor with the identity link for mu, which
# knows nothing.
# ---------------------------------------------------------------------------

# Second rung: the same linear predictor with a log link for mu. Under a mean
# of the form exp(.) this is what any competent analyst would try next, so it
# is the strongest cheap parametric rival -- and it already uses the knowledge
# that the mean is exponential, which the k-NN estimator is never given.
gamlss_train_log <- function(df) {
  # The log link needs a strictly positive mu throughout the iteration. With
  # gamlss's default start it does not get one: the IRLS working variate is
  # eta + (y - mu)/mu, and the response here goes negative (additive noise
  # around a mean of order one), which drives mu to zero and the fit dies with
  # "NA's in the working vector or weights for parameter mu". Starting from the
  # identity-link fit, floored away from zero, removes that. The extra linear
  # fit costs well under a second and makes the variant converge reliably
  # instead of intermittently, which matters when 300 replicates must all
  # produce a number.
  lin <- gamlss(y ~ ., sigma.formula = ~ ., family = NO, data = df,
                control = gamlss.control(trace = FALSE))
  gamlss(y ~ ., sigma.formula = ~ ., family = NO(mu.link = "log"), data = df,
         mu.start = pmax(fitted(lin, "mu"), 1e-3),
         control = gamlss.control(n.cyc = 200, trace = FALSE))
}

# Third rung: penalised B-splines, but only on the variables that are truly
# active, passed in by the caller. The selection problem is thereby solved for
# it and additivity is the only limitation left. Smoothing every one of the p
# covariates instead is deliberately not offered: any additive model is bounded
# below by the interaction component of m, which no amount of smoothing can
# reach, and that bound is computed analytically rather than simulated.
gamlss_train_pb <- function(df, mu_vars, sigma_vars) {
  fo <- as.formula(paste("y ~", paste(sprintf("pb(%s)", mu_vars), collapse = " + ")))
  fs <- as.formula(paste("~",   paste(sprintf("pb(%s)", sigma_vars), collapse = " + ")))
  gamlss(fo, sigma.formula = fs, family = NO, data = df)
}
