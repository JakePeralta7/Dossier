/**
 * Re-export shim: the job-kind registry moved to core/jobKinds so api/*
 * no longer runtime-imports from features/. This path is preserved so
 * existing features/* importers keep resolving byte-identically.
 */
export * from "../../core/jobKinds";
