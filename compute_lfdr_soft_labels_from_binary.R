#!/usr/bin/env Rscript
# Read a row-major float32 Wald submatrix, estimate lfdr independently along
# its perturbation rows and readout columns, then write row-major float32 Y.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5L) {
  stop("Usage: Rscript compute_lfdr_soft_labels_from_binary.R INPUT.bin N_ROW N_COL OUTPUT.bin N_CORES")
}
if (!requireNamespace("qvalue", quietly = TRUE)) {
  stop("R package qvalue is required; install BiocManager::install('qvalue').")
}
input <- args[[1L]]
n_row <- as.integer(args[[2L]])
n_col <- as.integer(args[[3L]])
output <- args[[4L]]
n_cores <- max(1L, min(as.integer(args[[5L]]), parallel::detectCores(logical = TRUE)))

values <- readBin(input, what = "numeric", n = n_row * n_col, size = 4L, endian = "little")
if (length(values) != n_row * n_col) stop("Binary input size does not match supplied dimensions.")
Z <- matrix(values, nrow = n_row, ncol = n_col, byrow = TRUE)
if (any(!is.finite(Z))) stop("Wald submatrix contains non-finite values.")
P <- 2 * (1 - pnorm(abs(Z)))

estimate_lfdr <- function(p, axis, idx) {
  primary <- tryCatch(qvalue::lfdr(p), error = function(e) e)
  if (!inherits(primary, "error")) return(list(values = primary, fallback_pi0_one = FALSE))
  # Small held-out partitions can make qvalue::pi0est undefined for a wholly
  # null/degenerate readout.  pi0=1 is the conservative limit: it introduces
  # no alternative prior and therefore cannot inflate Y for that axis.
  fallback <- tryCatch(qvalue::lfdr(p, pi0 = 1), error = function(e) e)
  if (inherits(fallback, "error")) {
    stop(sprintf("lfdr failed for %s %d (default: %s; pi0=1: %s)", axis, idx,
                 conditionMessage(primary), conditionMessage(fallback)))
  }
  list(values = fallback, fallback_pi0_one = TRUE)
}
row_results <- parallel::mclapply(
  seq_len(n_row), function(i) estimate_lfdr(P[i, ], "row", i), mc.cores = n_cores
)
col_results <- parallel::mclapply(
  seq_len(n_col), function(j) estimate_lfdr(P[, j], "column", j), mc.cores = n_cores
)
row_lfdr <- do.call(rbind, lapply(row_results, `[[`, "values"))
col_lfdr <- do.call(cbind, lapply(col_results, `[[`, "values"))
Y <- 1 - pmax(row_lfdr, col_lfdr)
if (any(!is.finite(Y)) || any(Y < 0) || any(Y > 1)) stop("Soft labels outside [0,1].")
# ``writeBin`` performs the requested float32 conversion via ``size=4``;
# ``as.single`` is not accepted by older R 4.1 writeBin implementations.
writeBin(as.vector(t(Y)), output, size = 4L, endian = "little")
cat(sprintf("rows=%d cols=%d mean=%.8f min=%.8f max=%.8f row_pi0_one_fallbacks=%d col_pi0_one_fallbacks=%d\n",
            n_row, n_col, mean(Y), min(Y), max(Y),
            sum(vapply(row_results, `[[`, logical(1), "fallback_pi0_one")),
            sum(vapply(col_results, `[[`, logical(1), "fallback_pi0_one"))))
