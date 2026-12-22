# mj_driver.R with the cohort size as an optional 8th argument (default 3, identical to mj_driver.R).
# Driver for the published design of Mozgunov and Jaki (2019, Biometrical Journal 61:1477-1492), code from
# github.com/dose-finding/cont-phase-I-II (main-code.R, downloaded 2026-12-21; not included here).
# The downloaded file is read by path and evaluated unchanged except its library("mvtnorm") line: mvtnorm is not needed, since the
# code uses only rmvnorm(cohort, mean = c(0,0), sigma = 2 x 2 correlation matrix), supplied below with the same distribution.
# Usage: Rscript --vanilla mj_driver_c.R <main-code.R> repro            (their dual-agent scenario 7, settings of their GitHub script)
#        Rscript --vanilla mj_driver_c.R <main-code.R> run <in.csv> <out.csv> <phi> <ntrials> <master seed>
args <- commandArgs(trailingOnly = TRUE)
src <- readLines(args[1], warn = FALSE)
stopifnot(sum(grepl('^library\\("mvtnorm"\\)', src)) == 1)
src <- src[!grepl('^library\\("mvtnorm"\\)', src)]
rmvnorm <- function(n, mean, sigma) { z <- matrix(rnorm(n * length(mean)), nrow = n) %*% chol(sigma); sweep(z, 2, mean, "+") }
eval(parse(text = src))
incomparable <- function(lev) {          # pairs of regimens whose toxicity order is not implied by the dose levels (their exceptions.list)
  out <- list(); m <- nrow(lev)
  for (i in 1:(m - 1)) for (j in (i + 1):m) {
    a <- lev[i, ] <= lev[j, ]; b <- lev[i, ] >= lev[j, ]
    if (!all(a) && !all(b)) out[[length(out) + 1]] <- c(i, j)
  }
  out
}
if (args[2] == "repro") {
  true.tox <- c(0.01, 0.10, 0.40, 0.50, 0.05, 0.15, 0.45, 0.55); true.eff <- c(0.5, 0.0, -1.5, -2.5, -1.5, -2.0, -3.5, -4.5)
  prior.tox <- c(0.10, 0.14, 0.18, 0.22, 0.14, 0.18, 0.22, 0.26); prior.eff <- c(-1.00, -1.025, -1.05, -1.075, -1.025, -1.05, -1.075, -1.1)
  ex <- list(c(2, 5), c(3, 5), c(4, 5), c(3, 6), c(4, 6), c(4, 7))
  lev <- cbind(c(0, 1, 2, 3, 0, 1, 2, 3), c(0, 0, 0, 0, 1, 1, 1, 1)); ex2 <- incomparable(lev)
  cat("exceptions built from the levels equal theirs:", setequal(sapply(ex, paste, collapse = "-"), sapply(ex2, paste, collapse = "-")), "\n")
  call1 <- function(nsims) wdesign(P.tox = true.tox, P.eff = true.eff, target.tox = 0.01, target.eff = 0.99, n = 72, cohort = 3, nsims = nsims,
                                   beta.tox = 1, beta.eff = 1, beta.prior = rep(3, 8), alpha.prior = rep(2, 8), Pr.tox = prior.tox, Pr.eff = prior.eff,
                                   allocation = "two.best", delayed.efficacy = F, missing.efficacy = F, exceptions.list = ex, safety.constraint = T,
                                   rate.tox = 0.02, prob.tox.final = 0.60, tox.theshold = 0.30, prob.tox.theshold = 0.95, futulity = T, eff.theshold = 0.2,
                                   prob.eff.theshold = 0.2, rate.eff = 0.03, prob.eff.final = 0.70, correlation = 0.2)
  set.seed(100); t0 <- Sys.time(); e <- call1(10000)
  cat("their script, one call of 10,000 trials (", round(as.numeric(Sys.time() - t0, units = "secs")), "s)\n")
  cat("  selections dB1:", round(e$recommendations[1:4] * 100, 1), " dB2:", round(e$recommendations[5:8] * 100, 1), "\n")
  cat("  termination", round(e$termination * 100, 1), " toxicity", round(e$mean.number.of.tox / e$mean.number.of.patients * 100, 1),
      " efficacy", round(e$mean.number.of.eff / e$mean.number.of.patients, 2), "\n")
  set.seed(100); R <- t(replicate(10000, { o <- call1(1); c(o$recommendations, o$termination) }))
  cat("one trial per call, 10,000 calls: dB2 selections", round(colMeans(R)[5:8] * 100, 1), " termination", round(mean(R[, 9]) * 100, 1), "\n")
  cat("published (their Table 3, WE): dB2 24.8 73.1 0.6 0.0; termination 0.4; toxicity 14.1; efficacy -1.6\n")
} else if (args[2] == "run") {
  coh <- if (length(args) >= 8) as.integer(args[8]) else 3L; d <- read.csv(args[3]); phi <- as.numeric(args[5]); nt <- as.integer(args[6]); m <- nrow(d)
  ex <- incomparable(as.matrix(d[, c("a", "b")]))
  set.seed(as.integer(args[7])); seeds <- sample.int(.Machine$integer.max, nt)   # replicate seeds drawn at random (no fixed seed lattice)
  rows <- vector("list", nt)
  for (r in 1:nt) {
    set.seed(seeds[r])
    o <- wdesign(P.tox = d$tox, P.eff = d$x, target.tox = 0.01, target.eff = 0.99, n = 60, cohort = coh, nsims = 1, beta.tox = 1, beta.eff = 1,
                 beta.prior = rep(3, m), alpha.prior = rep(2, m), Pr.tox = d$prior_tox, Pr.eff = d$prior_x, allocation = "two.best",
                 delayed.efficacy = F, missing.efficacy = F, exceptions.list = ex, safety.constraint = T, rate.tox = 0.02, prob.tox.final = 0.60,
                 tox.theshold = phi, prob.tox.theshold = 0.95, futulity = T, eff.theshold = 0.2, prob.eff.theshold = 0.2, rate.eff = 0.03,
                 prob.eff.final = 0.70, correlation = 0)
    sel <- if (o$termination == 1 || sum(o$recommendations) == 0) -1 else which(o$recommendations == 1) - 1
    rows[[r]] <- data.frame(replicate = r - 1, seed = seeds[r], selected = sel, n = paste(round(o$experimentation * 60), collapse = " "),
                            dlt = o$mean.number.of.tox)
  }
  write.csv(do.call(rbind, rows), args[4], row.names = FALSE)
}
