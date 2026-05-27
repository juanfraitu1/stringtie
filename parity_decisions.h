#ifndef STRINGTIE_PARITY_DECISIONS_H
#define STRINGTIE_PARITY_DECISIONS_H

// Cross-tool parity decision logger (StringTie side).
//
// Env vars (parallel to rustle):
//   STRINGTIE_PARITY_LOG=/path/to/file.jsonl       enable + destination
//   STRINGTIE_PARITY_FILTER_CHROM=NC_073243.2      restrict to one chrom
//   STRINGTIE_PARITY_FILTER_RANGE=LO-HI            restrict to coord range (overlap test)
//   STRINGTIE_PARITY_FILTER_STEPS=junction_accept  comma-separated whitelist
//
// JSONL schema (one event per line, matches rustle's):
//   {"step":"junction_accept","tool":"stringtie","chrom":"X","start":N,"end":N,"strand":"+","payload":{...}}

#ifdef __cplusplus
extern "C" {
#endif

void pd_init_from_env(void);
int  pd_enabled(void);
void pd_emit(const char* step,
             const char* chrom,
             unsigned long start,
             unsigned long end,
             char strand,
             const char* payload_json);
void pd_flush(void);

#ifdef __cplusplus
}
#endif

#endif
