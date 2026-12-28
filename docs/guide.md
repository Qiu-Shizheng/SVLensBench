# SVLensBench user guide

[Overview and real examples](../README.md)

## Matched input

Save one UTF-8, tab-separated table per task, caller, truth policy, split and fit. The first row names all columns. Supply one row for each unique `sample` and `record` pair, one `truth` column and a separate prediction column for each method named in `--methods`. Use consistent identifiers and predefine the eligible universe. Include uncalled genotypes. Keep missing truth outside the scored panel and report exclusions. Absence of a VCF record does not establish a reference genotype.

For binary ranking tasks enter 0 or 1 as truth and a finite numeric score for each method. Higher scores favor 1. The `review` task expects 1 for catalogue agreement, so the *lowest* scores are sent to review. For expression, coding CNV and repeat classification, state which class is positive and compare like endpoints. For instance, score deletions and duplications in separate panels. AUROC awards half credit for tied positive–negative pairs. Average precision sums precision weighted by recall increments at distinct score thresholds.

Fusion partner exchange uses an optional column named `quartet`. Each sample–quartet group must have two reported pairs labelled 1 and two alternatives labelled 0. Supply logits. Compare the sum for the reported pairs to the sum for the crossed pairs. A contrast with absolute value at most 0.00000001 receives half credit. The user constructs the matched quartets and keeps the relevant partner groups disjoint between training and evaluation.

For genotyping use 0/0, 0/1 and 1/1. The evaluator collapses phase and reversals of the two alleles. Use a dot for an uncalled genotype. The `presence` task accepts 0, 1 and a dot for a missing prediction. For `insertion`, define all classes with `--labels` or use the observed truth classes. A no-call contributes a miss for its true class. False ALT at reference counts explicit 0/1 and 1/1 assignments among all labelled 0/0 observations. Reference failure also includes no-calls. Unknown rates appear as JSON null, including three-class macro F1 when a truth class is absent.

## Review records and loci

Add `chrom` and `left0` columns. Use normalized zero-based left breakpoints after trimming the shared allele ends. Use one reference build and contig naming scheme. Freeze a graph on the full eligible panel within sample and chromosome. Connect adjacent positions separated by at most `--gap` bases, default 500, across insertion and deletion types. Connected chains can span more than the gap. This operational locus definition can group nearby distinct events.

* `--unit record` selects the first K ranked records. Multiple selections within one locus consume multiple slots.
* `--unit locus` keeps the first ranked proposal per cluster, then selects K representatives. Each ranking can nominate different representatives for the same cluster.
* Set K with `--slots`, or use the floor of the eligible unit count times `--fraction` per sample. The default fraction is 0.05. Use at least one slot per sample.
* Break ties by the first 10 bytes of the SHA-256 digest of the UTF-8 text `blindtie/` followed by the record ID. `boundary_expected_discordance_per100` allocates boundary slots fractionally among tied units after fixing representatives. The deterministic list supplies evidence and overlap counts.

The `review` output partitions records into shared, left-only and right-only sets. It also partitions loci by membership and reports each method's chosen records at shared and unique loci. This distinction matters when two lists contain different representations of a single locus.

Optional `assembly` values are C for a reference conflict with the proposal, S for support of the alternate, and U for unresolved. Optional `ont` values are REF for reference-only votes, ALT for alternate support, U for indeterminate votes and NA for no placement. `joint_conflict_loci_per100` credits one locus per selected list when at least one selected proposal there has C and REF on the same row. All review slots stay in the denominator. Supply separately derived evidence and document its ascertainment. The evaluator measures observable conflict evidence. A verified correction requires independent adjudication.

## Averaging and uncertainty

The JSON report contains per-sample estimates and an unweighted mean across samples. A missing sample-level metric propagates to the mean. For each method pair, `left_minus_right` is computed within sample before averaging. A nonzero `--draws` requests percentile intervals by resampling samples with replacement, using the same seed across contrasts. A single sample returns no interval. Treat columns for different splits, fits or sequencing depths as repeated measurements when they share material. Use resampling only when the sample units are independent. For pooled interval classification, give all out-of-fold rows one common sample key and globally unique record IDs. Do separate chromosome or block resampling externally if needed.

## Fit and apply a model

Use an NPZ archive with Unicode arrays `sample` and `record` of shape (n,). Use a finite numerical matrix `embedding` of shape (n, d), `reads` of shape (n, 35), or both. Read summaries apply to review, genotype and presence. Exclude truth and method outputs from features. Keep the same column order for application. Use numeric and Unicode arrays only. Loading disallows pickle.

For genotype sequence features, let R and A be the frozen reference and alternate embeddings. Concatenate R, A and A minus R. For fusion use the two ordered partner embeddings. Other tasks accept a fixed representation per record. Feature extraction, read selection and the original encoders stay upstream. Save the checkpoint revision, feature definitions and molecule filters alongside each experiment. A sequence-only genotype prediction is a site prior unless it includes sample-specific information.

For fitting also provide Unicode arrays `truth`, `split` and `group`. Use canonical labels. Every class must occur in both train and validation. Set `split` to train or validation and keep every `group` in a single partition. Define groups before fitting, using connected loci, partner genes or other leakage units appropriate to the task. Reserve a separate test archive. The software cannot detect biological overlap hidden behind different IDs.

The head standardizes each column on training examples only. Each feature view passes through a 32-unit GELU projection. The concatenated projections feed a second 32-unit GELU layer and class logits. Fitting uses inverse-class-frequency cross entropy, AdamW, batches of up to 128 and validation selection over 20 epochs by default. Application outputs the positive logit minus the negative logit for ranking tasks and the highest-logit class for categorical tasks. The TSV contains only sample, record and prediction. Join by both keys, check one-to-one coverage, then rename each prediction column. Retain unavailable genotype calls explicitly as dots in the evaluation panel.

The quality experiment requires columns 1, 11 and 21 of the zero-indexed read matrix to encode the mean, standard deviation and maximum of the per-read average base quality. Check your extractor before using these options.

```sh
python -m svlensbench predict demo/head.npz demo/features/apply.npz --replace-quality
python -m svlensbench fit genotype demo/features/fit.npz demo/masked.npz --remove-quality
python -m svlensbench predict demo/masked.npz demo/features/apply.npz
```

The first command sets the standardized quality columns to zero at application with unchanged model weights. The second trains a new model with those columns permanently masked, preserving network width. Retraining can change the weights and selected epoch. The toy data demonstrate file handling and contain synthetic numbers only.
